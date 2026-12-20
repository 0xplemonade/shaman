#!/usr/bin/env python3
"""
add_gac_kyz_to_t1b.py — Drop-In `UNLOCKED-E17 CH18-V5` GAC `K_yz` Post-Constrainer for Bridged Q4BP CNFs.

Appends Lamb's exact 14-clause GAC `act_ch18[b]` (`s16[b] != s17[b]`, 0 extra aux vars/bit) +
Sinz cardinality bound `K_yz <= k_yz_max` directly onto any bridged Wave-14 Q4BP CNF while
preserving all Wave-12 QS annotations (`c q_s0`, `c q_s1`, `c q_delta`), cross-4-round bridges,
Step-9 compactification, and unlocked Step-21 `E17` masks.

Optionally appends the exact 2-clause generalized zero-penalty Step-21 sign law
`s17[20] != s17[19]` (`--step21-32signs-guard`) for 32-sign Supershell targets.

Credits:
  - Lamb (14-clause GAC `act_ch18` encoding & Generalized CH18-V5 Supershell)
  - Cyberaxe (`@Jbenisek`, DoF / tail transfer insights)
  - Dariia Porechna (`@dariolina`, valid Yukon `ef0e26f8-c821-488c-9326-8eaf0b223028`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from add_s17_ge_2k_v2 import CnfExtender


def append_gac_kyz(
    in_cnf: Path,
    in_meta: Path,
    out_cnf: Path,
    out_meta: Path,
    k_yz_max: int,
    step21_32signs_guard: bool = False,
) -> Dict:
    meta = json.loads(in_meta.read_text())
    vm = meta["vars"]
    EL17, ER17 = vm["EL"]["17"], vm["ER"]["17"]
    EL16, ER16 = vm["EL"]["16"], vm["ER"]["16"]

    lines = in_cnf.read_text().splitlines()
    hdr_idx = next(i for i, l in enumerate(lines) if l.startswith("p cnf "))
    nv0, nc0 = map(int, lines[hdr_idx].split()[2:4])

    ext = CnfExtender(nv0)
    act_vars = []
    for b in range(32):
        if b in (6, 17, 20, 25, 26):
            continue
        act = ext.var()
        act_vars.append(act)
        a, bb, d_l, d_r = EL17[b], ER17[b], EL16[b], ER16[b]
        # Exact 14-clause GAC encoding of act <=> ((ER17[b]-EL17[b]) != (ER16[b]-EL16[b]))
        ext.add([-bb, -d_l,  a,   act]); ext.add([-bb, -d_l,  d_r, act])
        ext.add([ bb,  d_l, -a,   act]); ext.add([ bb,  d_l, -d_r, act])
        ext.add([-a,  -d_r,  bb,  act]); ext.add([-a,  -d_r,  d_l, act])
        ext.add([ a,   d_r, -bb,  act]); ext.add([ a,   d_r, -d_l, act])
        ext.add([ a,   bb,   d_l,  d_r, -act]); ext.add([-a,  -bb,  -d_l, -d_r, -act])
        ext.add([ a,   bb,  -d_l, -d_r, -act]); ext.add([-a,  -bb,   d_l,  d_r, -act])
        ext.add([ a,  -bb,   d_l, -d_r, -act]); ext.add([-a,   bb,  -d_l,  d_r, -act])

    if step21_32signs_guard:
        # Exact 2-clause zero-penalty Step-21 law: s17[20] != s17[19] (forbids same-sign active bits 19 & 20)
        # Active-sign encoding: bit active with sign +1 <=> (EL=0, ER=1); -1 <=> (EL=1, ER=0).
        # Forcing EL17[20] != EL17[19] when both active:
        ext.add([EL17[19], -ER17[19], EL17[20], -ER17[20]])
        ext.add([-EL17[19], ER17[19], -EL17[20], ER17[20]])

    n = len(act_vars)
    if k_yz_max < n:
        s = [[ext.var() for _ in range(k_yz_max)] for _ in range(n)]
        ext.add([-act_vars[0], s[0][0]])
        for j in range(1, k_yz_max):
            ext.add([-s[0][j]])
        for i in range(1, n):
            ext.add([-act_vars[i], s[i][0]])
            ext.add([-s[i - 1][0], s[i][0]])
            for j in range(1, k_yz_max):
                ext.add([-act_vars[i], -s[i - 1][j - 1], s[i][j]])
                ext.add([-s[i - 1][j], s[i][j]])
            ext.add([-act_vars[i], -s[i - 1][k_yz_max - 1]])

    nv_new, nc_new = ext.nvars, nc0 + len(ext.clauses)
    out_lines = list(lines)
    out_lines[hdr_idx] = f"p cnf {nv_new} {nc_new}"
    for cl in ext.clauses:
        out_lines.append(" ".join(str(x) for x in cl) + " 0")
    out_cnf.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    meta_new = dict(meta)
    meta_new["target"] = out_cnf.stem
    meta_new["gac_kyz"] = {
        "k_yz_max": k_yz_max,
        "act_vars": act_vars,
        "step21_32signs_guard": step21_32signs_guard,
    }
    meta_new["nvars"] = nv_new
    meta_new["nclauses"] = nc_new
    out_meta.write_text(json.dumps(meta_new, indent=2) + "\n", encoding="utf-8")
    return {
        "out_cnf": str(out_cnf),
        "k_yz_max": k_yz_max,
        "added_vars": nv_new - nv0,
        "added_clauses": len(ext.clauses),
        "nvars": nv_new,
        "nclauses": nc_new,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Append 14-clause GAC K_yz <= k to a bridged Q4BP CNF.")
    ap.add_argument("--in-cnf", type=Path, required=True)
    ap.add_argument("--in-meta", type=Path, required=True)
    ap.add_argument("--out-cnf", type=Path, required=True)
    ap.add_argument("--out-meta", type=Path, required=True)
    ap.add_argument("--k-yz-max", type=int, required=True)
    ap.add_argument("--step21-32signs-guard", action="store_true", help="Also enforce s17[20] != s17[19] when both active")
    args = ap.parse_args()
    res = append_gac_kyz(
        args.in_cnf, args.in_meta, args.out_cnf, args.out_meta, args.k_yz_max,
        step21_32signs_guard=args.step21_32signs_guard,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
