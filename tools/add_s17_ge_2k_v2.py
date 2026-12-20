#!/usr/bin/env python3
"""
add_s17_ge_2k_v2.py — Strictly Denser 0-FP `|S17*| >= 2^k` Post-Constrainer for SHA-256 b=31 Q4BP CNFs.

Upgrades the 23-generator `add_s17_ge_2k` construction with TWO algebraically verified, 0-FP unlocks:
  (U1) Unlocks tap-pairs `(6, 8)` and `(16, 20)` -> 25 pairwise bit-disjoint `ker(s0m) ∩ ker(s1m)`
       generators (vs. 23). Bit 6 & bit 20 flips in W17/A17/E17 preserve `dA17=0`, `dMaj18`,
       `dCh18`, `dS1(E17)`, `dW19=0`, and `dW32=0` when C1..C5 hold on the pair.
  (U2) Relaxes `C1_A17` (`W17L[b] == A17L[b]`) on single-bit generators `b < 30`:
       allows benign 1-bit carry in A17 (`W17L[b] != A17L[b] AND A17L[b+1] == W17L[b] AND C3(b+1)`),
       so toggling `W17L[b]` flips `{b, b+1}` of A17 cleanly with zero carry into `b+2`,
       paired with an exact 1-clause mutual-exclusion guard `[-g_b_carry, -g_{touching b+1}]`
       keeping all active generators 100% independent in A17 (guaranteed `|S17*| >= 2^k`, 0 FP).

Credits:
  - Lamb (exact 23-generator `ker(s0m) ∩ ker(s1m)` basis + 0-aux 8-clause C4 encoding)
  - Dariia Porechna (`@dariolina`, valid Yukon `ef0e26f8-c821-488c-9326-8eaf0b223028`, b=31 Double-Claw lineage)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

M32 = 0xFFFFFFFF

SINGLE_BITS: Tuple[int, ...] = (
    0, 2, 4, 5, 7, 9, 11, 12, 13, 15, 17, 18, 19, 21, 23, 25, 26, 28, 30,
)
TAP_PAIRS_V1: Tuple[Tuple[int, int], ...] = ((10, 27), (3, 14), (22, 29), (1, 24))
TAP_PAIRS_U1: Tuple[Tuple[int, int], ...] = ((6, 8), (16, 20))
GENS_23: Tuple[Tuple[int, ...], ...] = tuple((b,) for b in SINGLE_BITS) + TAP_PAIRS_V1
GENS_25: Tuple[Tuple[int, ...], ...] = GENS_23 + TAP_PAIRS_U1


def rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & M32


def S1(x: int) -> int:
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)


def s0(x: int) -> int:
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)


def s1(x: int) -> int:
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)


def verify_generator_basis(gens: Sequence[Tuple[int, ...]] = GENS_25) -> None:
    """Verify every generator is pairwise bit-disjoint, excludes bit 31, and lies in ker(s0m) ∩ ker(s1m)."""
    seen = set()
    H = 0x80000000
    eq_masks = (
        (1 << 16) | (1 << 20) | (1 << 31),  # s0[13]
        (1 << 10) | (1 << 27) | (1 << 31),  # s0[24]
        (1 << 3)  | (1 << 14) | (1 << 31),  # s0[28]
        (1 << 22) | (1 << 29) | (1 << 31),  # s1[12]
        (1 << 1)  | (1 << 24) | (1 << 31),  # s1[14]
        (1 << 6)  | (1 << 8)  | (1 << 31),  # s1[21]
    )
    for supp in gens:
        mask = 0
        for b in supp:
            assert 0 <= b < 31, f"Forbidden bit {b} in generator {supp}"
            assert b not in seen, f"Duplicate bit {b}"
            seen.add(b)
            mask |= (1 << b)
        for em in eq_masks:
            assert bin(mask & em).count("1") % 2 == 0, f"Generator {supp} failed eq 0x{em:08x}"
        for base in (0x00000000, 0x12345678 & ~mask, 0xA5A5A5A5 & ~mask):
            d0_a = (s0(base ^ H) - s0(base)) & M32
            d0_b = (s0((base ^ mask) ^ H) - s0(base ^ mask)) & M32
            d1_a = (s1(base ^ H) - s1(base)) & M32
            d1_b = (s1((base ^ mask) ^ H) - s1(base ^ mask)) & M32
            assert d0_a == d0_b and d1_a == d1_b, f"Generator {supp} broke d(s0/s1)"


class CnfExtender:
    def __init__(self, nvars: int):
        self.nvars = nvars
        self.clauses: List[List[int]] = []

    def var(self) -> int:
        self.nvars += 1
        return self.nvars

    def add(self, cl: Sequence[int]) -> None:
        s = set()
        out = []
        for l in cl:
            assert l != 0
            if -l in s:
                return
            if l not in s:
                s.add(l)
                out.append(l)
        self.clauses.append(out)

    def add_xor2_var(self, a: int, b: int) -> int:
        if a == b:
            v = self.var()
            self.add([-v])
            return v
        if a == -b:
            v = self.var()
            self.add([v])
            return v
        v = self.var()
        self.add([-a, -b, -v])
        self.add([-a,  b,  v])
        self.add([ a, -b,  v])
        self.add([ a,  b, -v])
        return v

    def add_imp_eq(self, g: int, x: int, y: int) -> None:
        if x == y:
            return
        if x == -y:
            self.add([-g])
            return
        self.add([-g, -x,  y])
        self.add([-g,  x, -y])

    def add_imp_xor_zero(self, g: int, lits: List[int]) -> None:
        parity_flip = 0
        rem: Dict[int, int] = {}
        for l in lits:
            v = abs(l)
            if l < 0:
                parity_flip ^= 1
            if v in rem:
                del rem[v]
            else:
                rem[v] = v
        vs = list(rem.values())
        n = len(vs)
        if n == 0:
            if parity_flip == 1:
                self.add([-g])
            return
        assert n <= 4, f"Unexpected XOR arity {n}"
        for mask in range(1 << n):
            if (bin(mask).count("1") & 1) != parity_flip:
                cl = [-g]
                for i, v in enumerate(vs):
                    cl.append(-v if ((mask >> i) & 1) else v)
                self.add(cl)

    def add_at_least_k(self, lits: List[int], k: int) -> None:
        """Enforce sum(lits) >= k via exact 2-clause-per-cell Sinz sequential DP (0 FP)."""
        n = len(lits)
        assert 1 <= k <= n
        if k == 1:
            self.add(list(lits))
            return
        s = [[None] + [self.var() for _ in range(k)] for _ in range(n)]
        self.add([-s[0][1], lits[0]])
        for j in range(2, k + 1):
            self.add([-s[0][j]])
        for i in range(1, n):
            self.add([-s[i][1], s[i - 1][1], lits[i]])
            for j in range(2, k + 1):
                self.add([-s[i][j], s[i - 1][j], lits[i]])
                self.add([-s[i][j], s[i - 1][j], s[i - 1][j - 1]])
        self.add([s[n - 1][k]])


def append_s17_ge_2k_v2(
    in_cnf: Path,
    in_meta: Path,
    out_cnf: Path,
    out_meta: Path,
    k_min: int,
    unlock_6_20: bool = True,
    relax_a17_carry1: bool = True,
) -> Dict:
    gens = GENS_25 if unlock_6_20 else GENS_23
    verify_generator_basis(gens)
    meta = json.loads(in_meta.read_text())
    vm = meta["vars"]
    WL17, AL17 = vm["WL"]["17"], vm["AL"]["17"]
    EL17, ER17 = vm["EL"]["17"], vm["ER"]["17"]
    AL16, AR16 = vm["AL"]["16"], vm["AR"]["16"]
    AL15, AR15 = vm["AL"]["15"], vm["AR"]["15"]
    EL16, ER16 = vm["EL"]["16"], vm["ER"]["16"]
    EL15, ER15 = vm["EL"]["15"], vm["ER"]["15"]

    lines = in_cnf.read_text().splitlines()
    hdr_idx = next(i for i, l in enumerate(lines) if l.startswith("p cnf "))
    nv0, nc0 = map(int, lines[hdr_idx].split()[2:4])

    ext = CnfExtender(nv0)
    xE17_var: Dict[int, int] = {}

    def get_xE17(t: int) -> int:
        if t not in xE17_var:
            if EL17[t] == ER17[t]:
                xE17_var[t] = 0
            elif EL17[t] == -ER17[t]:
                xE17_var[t] = -1
            else:
                xE17_var[t] = ext.add_xor2_var(EL17[t], ER17[t])
        return xE17_var[t]

    g_vars: List[int] = []
    bit_to_gen_idx: Dict[int, int] = {}
    carry_vars: Dict[int, Tuple[int, int]] = {}

    for gi, supp in enumerate(gens):
        g = ext.var()
        g_vars.append(g)
        vmask = 0
        for b in supp:
            bit_to_gen_idx[b] = gi
            vmask |= (1 << b)
            # (C1_E17) & (C2)
            ext.add_imp_eq(g, WL17[b], EL17[b])
            ext.add_imp_eq(g, EL17[b], ER17[b])
            # (C3) dMaj18 invariance at b
            ext.add_imp_xor_zero(g, [AL16[b], AR16[b], AL15[b], AR15[b]])
            # (C4) 0-aux 8-clause dCh18 invariance at b
            a, bb, c, d = EL16[b], ER16[b], EL15[b], ER15[b]
            ext.add([-g, -a, -d,  bb]); ext.add([-g, -a, -d,  c])
            ext.add([-g,  a,  d, -bb]); ext.add([-g,  a,  d, -c])
            ext.add([-g, -bb, -c, a]);  ext.add([-g, -bb, -c, d])
            ext.add([-g,  bb,  c, -a]); ext.add([-g,  bb,  c, -d])

        # (C1_A17): strict OR benign 1-bit carry relaxation (U2) for single-bit gens b < 30
        if relax_a17_carry1 and len(supp) == 1 and supp[0] < 30:
            b = supp[0]
            g_strict = ext.var()
            g_carry = ext.var()
            ext.add([-g, g_strict, g_carry])
            ext.add([-g_strict, g]); ext.add([-g_carry, g])
            ext.add([-g_strict, -g_carry])
            ext.add_imp_eq(g_strict, WL17[b], AL17[b])
            ext.add_imp_eq(g_carry, WL17[b], -AL17[b])
            ext.add_imp_eq(g_carry, WL17[b], AL17[b + 1])
            ext.add_imp_xor_zero(g_carry, [AL16[b + 1], AR16[b + 1], AL15[b + 1], AR15[b + 1]])
            carry_vars[gi] = (b, g_carry)
        else:
            for b in supp:
                ext.add_imp_eq(g, WL17[b], AL17[b])

        # (C5) S1(xE17)[k] == 0 for k in supp(S1(v)) \ {31}
        s1_v = S1(vmask)
        supp_set = set(supp)
        for k in range(31):
            if (s1_v >> k) & 1:
                taps = [((k + sh) & 31) for sh in (6, 11, 25) if ((k + sh) & 31) not in supp_set]
                lits_c5, const_par = [], 0
                for t in taps:
                    xv = get_xE17(t)
                    if xv == 0:
                        continue
                    elif xv == -1:
                        const_par ^= 1
                    else:
                        lits_c5.append(xv)
                if const_par == 1:
                    if not lits_c5:
                        ext.add([-g])
                    else:
                        lits_c5[0] = -lits_c5[0]
                        ext.add_imp_xor_zero(g, lits_c5)
                else:
                    ext.add_imp_xor_zero(g, lits_c5)

    # Exact 1-clause conflict guard: if gen gi uses carry into b+1, no generator touching b+1 may fire
    for gi, (b, g_carry) in carry_vars.items():
        gj = bit_to_gen_idx.get(b + 1)
        if gj is not None and gj != gi:
            ext.add([-g_carry, -g_vars[gj]])

    ext.add_at_least_k(g_vars, k_min)

    nv_new, nc_new = ext.nvars, nc0 + len(ext.clauses)
    out_lines = list(lines)
    out_lines[hdr_idx] = f"p cnf {nv_new} {nc_new}"
    for cl in ext.clauses:
        out_lines.append(" ".join(str(x) for x in cl) + " 0")
    out_cnf.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    meta_new = dict(meta)
    meta_new["target"] = out_cnf.stem
    meta_new["s17_ge_2k_v2"] = {
        "k_min": k_min,
        "min_s17_fibers": 1 << k_min,
        "n_generators": len(gens),
        "unlock_6_20": unlock_6_20,
        "relax_a17_carry1": relax_a17_carry1,
        "g_vars": g_vars,
    }
    meta_new["nvars"] = nv_new
    meta_new["nclauses"] = nc_new
    out_meta.write_text(json.dumps(meta_new, indent=2) + "\n", encoding="utf-8")
    return {
        "out_cnf": str(out_cnf),
        "k_min": k_min,
        "n_generators": len(gens),
        "added_vars": nv_new - nv0,
        "added_clauses": len(ext.clauses),
        "nvars": nv_new,
        "nclauses": nc_new,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Append 0-FP |S17*| >= 2^k (v2: 25g + U2 A17 carry1) to a Q4BP CNF.")
    ap.add_argument("--in-cnf", type=Path, required=True)
    ap.add_argument("--in-meta", type=Path, required=True)
    ap.add_argument("--out-cnf", type=Path, required=True)
    ap.add_argument("--out-meta", type=Path, required=True)
    ap.add_argument("--k-min", type=int, required=True)
    ap.add_argument("--no-unlock-6-20", action="store_true", help="Restrict to v1 23-generator basis")
    ap.add_argument("--no-relax-a17", action="store_true", help="Disable U2 benign 1-bit A17 carry relaxation")
    args = ap.parse_args()
    res = append_s17_ge_2k_v2(
        args.in_cnf, args.in_meta, args.out_cnf, args.out_meta, args.k_min,
        unlock_6_20=not args.no_unlock_6_20,
        relax_a17_carry1=not args.no_relax_a17,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
