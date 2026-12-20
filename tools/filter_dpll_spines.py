#!/usr/bin/env python3
"""
filter_dpll_spines.py — Fast (< 4 ms/spine) Early Filter & Stage-3 Tail-Anchor Emitter for GPU DPLL Spines.

Filters surviving 4-bitplane GPU DPLL leaf/spine text files (`A r : ...`, `E r : ...`, `W r : ...`)
for SHA-256 b=31 targets using exact LSB-to-MSB dynamic programming:
  1. Step-9 exact 2,048-cone feasibility (`128 dE9 × 16 dA9_off` vs `sign_only(E9, A9)` with `r2m <= 11`).
  2. Step-19 exact 32-value `dA15` cone check (`D19 + S0(H)` vs `sign_only(A15)`).
  3. Exact `K_yz` lower/upper bounds from `(E17, E16)` 4BP masks & `|S17*|` generator potential.
  4. Safe `sign_only()` mask widening (`0x9 if m in (1, 8, 9) else m`) — preserves `'?'` (`0xF`) and
     all partial masks instead of corrupting open bits to `'-'` (`0x9`)!
  5. Optional Stage-3 tail-anchor CNF emitter (`--emit-cnf`) pinning `sign_only` masks onto a base
     Q4BP CNF with `c q_word` headers.

Credits:
  - Cyberaxe (`@Jbenisek`, early-filter + finisher architecture)
  - Lamb (`K_yz` & `|S17*|` generator criteria)
  - Dariia Porechna (`@dariolina`, valid Yukon `ef0e26f8-c821-488c-9326-8eaf0b223028`)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

M32 = 0xFFFFFFFF
H = 1 << 31
Z0 = 0x06020000
Y0 = 0x00100040
YZ0 = Y0 | Z0

CHAR2MASK: Dict[str, int] = {
    "#": 0, "0": 1, "n": 2, "3": 3, "u": 4, "5": 5, "x": 6, "7": 7,
    "1": 8, "-": 9, "=": 9, "A": 10, "a": 10, "B": 11, "b": 11,
    "C": 12, "c": 12, "D": 13, "d": 13, "E": 14, "e": 14, "?": 15,
}

# Precomputed Step-9 (128 dE9 x 16 dA9_off) and Step-19 (32 dA15) cones for b=31
STEP9_DE9: List[Tuple[int, int]] = []
for _mw in range(8):
    _dw9 = (
        (-(1 << 13) if (_mw & 1) else (1 << 13))
        + (-(1 << 24) if (_mw & 2) else (1 << 24))
        + (-(1 << 28) if (_mw & 4) else (1 << 28))
    ) & M32
    for _ms in range(8):
        _ds1 = (
            (-(1 << 6) if (_ms & 1) else (1 << 6))
            + (-(1 << 20) if (_ms & 2) else (1 << 20))
            + (-(1 << 25) if (_ms & 4) else (1 << 25))
        ) & M32
        for _c31 in (0, H):
            STEP9_DE9.append((_dw9, (_dw9 + _ds1 + _c31) & M32))

STEP9_DA9_OFF: List[int] = []
for _ms0 in range(8):
    _ds0 = (
        (-(1 << 9) if (_ms0 & 1) else (1 << 9))
        + (-(1 << 18) if (_ms0 & 2) else (1 << 18))
        + (-(1 << 29) if (_ms0 & 4) else (1 << 29))
    ) & M32
    for _m31 in (0, H):
        STEP9_DA9_OFF.append((_ds0 + _m31) & M32)

STEP19_DA15: List[int] = sorted({
    (_d19 + (
        (-(1 << 9) if (_ms0 & 1) else (1 << 9))
        + (-(1 << 18) if (_ms0 & 2) else (1 << 18))
        + (-(1 << 29) if (_ms0 & 4) else (1 << 29))
    )) & M32
    for _d19 in (0xFFF00040, 0x00100040, 0xFFEFFFC0, 0x000FFFC0)
    for _ms0 in range(8)
})


def rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & M32


def S1(x: int) -> int:
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)


GENS_19: Tuple[int, ...] = tuple(
    b for b in range(31)
    if (
        ((rotr(1 << b, 7) ^ rotr(1 << b, 18) ^ ((1 << b) >> 3)) & 0x11002000) == 0
        and ((rotr(1 << b, 17) ^ rotr(1 << b, 19) ^ ((1 << b) >> 10)) & 0x00205000) == 0
    )
)


def safe_sign_only_mask(m: int) -> int:
    """Convert concrete equal-bit masks {0 (1), 1 (8), - (9)} -> '-' (9) without corrupting open/partial masks."""
    return 0x9 if m in (1, 8, 9) else m


def sign_only(wd: Dict[int, List[int]], steps: Iterable[int]) -> Dict[int, List[int]]:
    """Apply safe_sign_only_mask to selected word rounds (never collapses '?'=0xF to '-'=0x9)."""
    return {r: [safe_sign_only_mask(m) for m in wd[r]] for r in steps if r in wd}


def parse_spine_text(text: str) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], Dict[int, List[int]], int]:
    A: Dict[int, List[int]] = {}
    E: Dict[int, List[int]] = {}
    W: Dict[int, List[int]] = {}
    open_ae = 0
    for ln in text.splitlines():
        m = re.match(r"^\s*([AEW])\s+(\d+)\s*:\s*(\S+)", ln)
        if not m:
            continue
        reg, r, pat = m.group(1), int(m.group(2)), m.group(3)
        if len(pat) != 32:
            continue
        ms = [CHAR2MASK.get(pat[31 - b], 15) for b in range(32)]
        if reg == "A":
            A[r] = ms
            if 8 <= r <= 18:
                open_ae += sum(1 for x in ms if x not in (1, 2, 4, 8, 9))
        elif reg == "E":
            E[r] = ms
            if 8 <= r <= 18:
                open_ae += sum(1 for x in ms if x not in (1, 2, 4, 8, 9))
        elif reg == "W":
            W[r] = ms
    return A, E, W, open_ae


def mask_delta_minhw(mask: Sequence[int], delta: int) -> int:
    """Exact LSB-to-MSB DP: min hw(L ^ R) for (L, R) matching 4BP mask[0..31] with R - L == delta (99 = infeasible)."""
    dp0, dp1 = 0, 99
    for b in range(32):
        ndp0, ndp1 = 99, 99
        m = mask[b]
        db = (delta >> b) & 1
        if dp0 < 99:
            for lb in (0, 1):
                s = lb + db
                rb = s & 1
                if (m >> (lb | (rb << 1))) & 1:
                    nw = dp0 + (lb ^ rb)
                    if s >> 1:
                        if nw < ndp1:
                            ndp1 = nw
                    else:
                        if nw < ndp0:
                            ndp0 = nw
        if dp1 < 99:
            for lb in (0, 1):
                s = lb + db + 1
                rb = s & 1
                if (m >> (lb | (rb << 1))) & 1:
                    nw = dp1 + (lb ^ rb)
                    if s >> 1:
                        if nw < ndp1:
                            ndp1 = nw
                    else:
                        if nw < ndp0:
                            ndp0 = nw
        dp0, dp1 = ndp0, ndp1
        if dp0 >= 99 and dp1 >= 99:
            return 99
    return min(dp0, dp1)


def early_filter_spine(path: Path, r2m_max: int = 11) -> Dict:
    """Run < 4 ms exact early filter on a single 4BP GPU DPLL spine file."""
    A, E, _W, open_ae = parse_spine_text(path.read_text(encoding="utf-8", errors="replace"))
    for req_a in (9, 15, 16):
        if req_a not in A:
            raise ValueError(f"Spine {path} missing A {req_a}")
    for req_e in (9, 15, 16, 17):
        if req_e not in E:
            raise ValueError(f"Spine {path} missing E {req_e}")

    def hw_bounds(ms: Sequence[int]) -> Tuple[int, int, int, int]:
        f_mask = sum((1 << b) for b in range(32) if (ms[b] & 0x9) == 0)
        p_mask = sum((1 << b) for b in range(32) if (ms[b] & 0x6) != 0)
        return f_mask.bit_count(), p_mask.bit_count(), f_mask, p_mask

    e17_min, e17_max, e17_fm, e17_pm = hw_bounds(E[17])
    e16_min, e16_max, _, _ = hw_bounds(E[16])
    e15_min, e15_max, _, _ = hw_bounds(E[15])
    e9_min, e9_max, _, _ = hw_bounds(E[9])

    kyz_min = kyz_max = 0
    for b in range(32):
        if (YZ0 >> b) & 1:
            continue
        m17, m16 = E[17][b], E[16][b]
        s17 = {s for s, bitm in ((-1, 2), (0, 9), (1, 4)) if m17 & bitm}
        s16 = {s for s, bitm in ((-1, 2), (0, 9), (1, 4)) if m16 & bitm}
        if not (s17 & s16):
            kyz_min += 1
        if len(s17 | s16) > 1 or (s17 != s16):
            kyz_max += 1

    e9_so = [safe_sign_only_mask(m) for m in E[9]]
    a9_so = [safe_sign_only_mask(m) for m in A[9]]
    s9_e9_feas = 0
    s9_pair_feas = 0
    s9_min_r2m = 99
    for _dw9, de9 in STEP9_DE9:
        hw_e = mask_delta_minhw(e9_so, de9)
        if hw_e <= r2m_max:
            s9_e9_feas += 1
            for off in STEP9_DA9_OFF:
                da9 = (de9 + off) & M32
                if mask_delta_minhw(a9_so, da9) < 99:
                    s9_pair_feas += 1
                    if hw_e < s9_min_r2m:
                        s9_min_r2m = hw_e

    a15_so = [safe_sign_only_mask(m) for m in A[15]]
    s19_a15_feas = sum(1 for da15 in STEP19_DA15 if mask_delta_minhw(a15_so, da15) < 99)

    s1_e17 = S1(e17_fm)
    S_e17 = e17_min + s1_e17.bit_count()
    s17_c2_c5_pass = sum(
        1 for b in GENS_19
        if ((e17_pm >> b) & 1) == 0 and (S1(1 << b) & s1_e17) == 0
    )

    open_st2 = sum(
        sum(1 for m in wd[r] if m not in (1, 2, 4, 8, 9))
        for wd, rng in ((A, range(12, 17)), (E, range(13, 18)))
        for r in rng if r in wd
    )

    passes_exact = (s9_pair_feas > 0) and (s19_a15_feas > 0) and (5 <= e17_min <= 8)
    score = (
        (100.0 if passes_exact else -1000.0)
        + 12.0 * s17_c2_c5_pass
        - 4.0 * kyz_min
        - 1.5 * S_e17
        + 2.0 * math.log2(max(1, s9_pair_feas))
        + 1.0 * math.log2(max(1, s19_a15_feas))
        - 0.2 * open_st2
    )
    return {
        "file": path.name,
        "open_ae": open_ae,
        "open_st2": open_st2,
        "hw_e17": [e17_min, e17_max],
        "xE17_forced": f"0x{e17_fm:08x}",
        "S_e17": S_e17,
        "hw_e16": [e16_min, e16_max],
        "hw_e15": [e15_min, e15_max],
        "hw_e9": [e9_min, e9_max],
        "K_yz_bounds": [kyz_min, kyz_max],
        "s9_e9_feas": s9_e9_feas,
        "s9_pair_feas": s9_pair_feas,
        "s9_min_r2m": s9_min_r2m,
        "s19_a15_feas": s19_a15_feas,
        "s17_c2_c5_gens": s17_c2_c5_pass,
        "passes_early_filter": passes_exact,
        "priority_score": round(score, 3),
    }


def mask_to_clauses(L_lit: int, R_lit: int, mask: int) -> List[List[int]]:
    """Encode forbidden (L, R) states for a 4-bitplane mask as exact CNF clauses."""
    out = []
    for k in range(4):
        if not ((mask >> k) & 1):
            lb, rb = k & 1, (k >> 1) & 1
            out.append([-L_lit if lb else L_lit, -R_lit if rb else R_lit])
    return out


def emit_tail_anchor_cnf(
    base_cnf: Path,
    spine_path: Path,
    out_cnf: Path,
    a_steps: Sequence[int] = (15, 16),
    e_steps: Sequence[int] = (15, 16, 17),
) -> Dict:
    """Pin `sign_only(A[a_steps], E[e_steps])` from `spine_path` onto a base Q4BP CNF with `c q_word` headers."""
    A, E, _W, _ = parse_spine_text(spine_path.read_text(encoding="utf-8", errors="replace"))
    A_sub = sign_only(A, a_steps)
    E_sub = sign_only(E, e_steps)

    lines = base_cnf.read_text(encoding="utf-8").splitlines()
    hdr_idx = -1
    nv = nc = 0
    qw: Dict[str, Tuple[List[int], List[int]]] = {}
    for idx, ln in enumerate(lines):
        if ln.startswith("p cnf "):
            toks = ln.split()
            nv, nc = int(toks[2]), int(toks[3])
            hdr_idx = idx
        elif ln.startswith("c q_word "):
            toks = ln.split()
            nm = toks[2]
            parts = " ".join(toks[3:]).split("|")
            if len(parts) >= 2:
                qw[nm] = ([int(x) for x in parts[0].split()], [int(x) for x in parts[1].split()])
    if hdr_idx < 0:
        raise ValueError(f"Missing `p cnf` header in {base_cnf}")

    extra: List[List[int]] = []
    for pfx, wd in (("A", A_sub), ("E", E_sub)):
        for r, ms in wd.items():
            nm = f"{pfx}{r}"
            if nm not in qw:
                continue
            Lv, Rv = qw[nm]
            for b in range(32):
                m = ms[b]
                if m == 15:
                    continue
                extra.extend(mask_to_clauses(Lv[b], Rv[b], m))

    out_lines = list(lines)
    out_lines[hdr_idx] = f"p cnf {nv} {nc + len(extra)}"
    for cl in extra:
        out_lines.append(" ".join(str(x) for x in cl) + " 0")
    out_cnf.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {"out_cnf": str(out_cnf), "added_clauses": len(extra), "nvars": nv, "nclauses": nc + len(extra)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Fast early-filter and Stage-3 tail-anchor emitter for GPU DPLL spines.")
    ap.add_argument("spines", nargs="+", type=Path, help="Spine file(s) or directory of *.txt spines")
    ap.add_argument("--top", type=int, default=20, help="Print top N spines by priority score")
    ap.add_argument("--base-cnf", type=Path, default=None, help="Optional base Q4BP CNF for --emit-cnf")
    ap.add_argument("--emit-cnf", type=Path, default=None, help="Emit tail-anchor CNF for top-ranked spine")
    args = ap.parse_args()

    files: List[Path] = []
    for p in args.spines:
        if p.is_dir():
            files.extend(sorted(p.glob("*.txt")))
        else:
            files.append(p)

    results = [early_filter_spine(f) for f in files]
    results.sort(key=lambda r: r["priority_score"], reverse=True)
    out: Dict = {
        "n_spines": len(results),
        "n_pass": sum(1 for r in results if r["passes_early_filter"]),
        "top": results[: args.top],
    }
    if args.base_cnf and args.emit_cnf and results:
        best_file = next(f for f in files if f.name == results[0]["file"])
        out["emitted"] = emit_tail_anchor_cnf(args.base_cnf, best_file, args.emit_cnf)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
