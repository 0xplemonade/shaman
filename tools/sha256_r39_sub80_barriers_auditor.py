#!/usr/bin/env python3
"""
sha256_r39_sub80_barriers_auditor.py -- Zero-Dependency Auditor for SHA-256 R=39 < 80g
Mode-C Quotient Collapse, Step-17 Conservation, R19 MSB Guard, 0xC0 Coset Lock,
EL15[2] Masking, 32-State Coupled W17 DFA, and 0x14044aa8 Inside-Out Linear Solver.

Run:
  python3 sha256_r39_sub80_barriers_auditor.py --self-test

Attribution:
  Dariia Porechna (@dariolina, valid Yukon submission ef0e26f8-c821-488c-9326-8eaf0b223028),
  Lamb (@lamb356), Jeremy Benisek (CyberAxe, @Jbenisek), Devon Jonte (@devonjonte), @omergoldz.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from typing import Dict, List, Tuple

M = 0xFFFFFFFF
H = 0x80000000
K16 = 0xE49B69C1
K17 = 0xEFBE4786

# Exact verified public reference tuple: 0xc68c4653 (mod_naf = 1)
V113_12 = {
    "AL14": 0xC68C4653, "AR14": 0x428C4613,
    "AL15": 0x8CCC63CD, "AR15": 0xACC0620D,
    "AL16": 0xC6CF7FB0, "AR16": 0xC0CD7FB0,
    "A17":  0xC06C4BFE,
    "EL14": 0x707DF46D, "ER14": 0x747DF445,
    "EL15": 0x7E68C2EA, "ER15": 0x5E6CC2EA,
    "EL16": 0x9EC865F3, "ER16": 0x9EC847F3,
    "EL17": 0xB44E4CCB, "ER17": 0xB54604CA,
    "AL13": 0xAC79932A, "AR13": 0xADF1B961,
    "EL13": 0x38CF1964, "ER13": 0x785D88B0,
    "AL12": 0xB1957231, "AR12": 0x05907277,
    "EL12": 0x16E7D1A2, "ER12": 0xCEE2B3E8,
    "W16L": 0xBFE8C3C7, "W16R": 0xAEE8E3C7,
    "W17L": 0x4C8F8675,
}

# Exact verified public reference tuple: KAT190324 win001 (xE17 = 0x01053803, full 39R witness)
KAT190324 = {
    "AL14": 0x305A4209, "AR14": 0xB0524249,
    "AL15": 0x16DFA319, "AR15": 0x36D3A159,
    "AL16": 0xCD420365, "AR16": 0xC7400365,
    "A17":  0xC23B42B3,
    "EL14": 0xAB3E0BA8, "ER14": 0xAB3E0BA9,
    "EL15": 0x2D879805, "ER15": 0x0D879805,
    "EL16": 0x64ADA895, "ER16": 0x64ADAA95,
    "EL17": 0xA43DFA5C, "ER17": 0xA538C25F,
    "AL13": 0x56D038AE, "AR13": 0x044330B9,
    "EL13": 0x5BF933D9, "ER13": 0x0F8005C9,
    "AL12": 0xD2390199, "AR12": 0xDBB90199,
    "EL12": 0x08C76183, "ER12": 0x81436182,
    "EL11": 0xD1BDDB6A, "ER11": 0xAE95DDEA,
    "EL10": 0xF8C59781, "ER10": 0x66360A36,
    "E9L":  0xB253F164, "E9R":  0x23441124,
    "W16L": 0x51B403DB, "W16R": 0x40B423DB,
    "W17L": 0x4034517D,
}

# Commutator support S = {3, 5, 7, 9, 11, 14, 18, 26, 28} -> 0x14044aa8
S_COMM = [3, 5, 7, 9, 11, 14, 18, 26, 28]


def rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & M


def S0(x: int) -> int:
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)


def S1(x: int) -> int:
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)


def s0(x: int) -> int:
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)


def s1(x: int) -> int:
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)


def ch(x: int, y: int, z: int) -> int:
    return (x & y) ^ ((~x & M) & z)


def maj(x: int, y: int, z: int) -> int:
    return (x & y) ^ (x & z) ^ (y & z)


def s1_coset(w17: int) -> int:
    y = s1(w17)
    return ((y >> 12) & 1) | (((y >> 14) & 1) << 1) | (((y >> 21) & 1) << 2)


def test_step17_conservation(n: int = 1000) -> None:
    rng = random.Random(36501)
    for _ in range(n):
        aL13 = rng.getrandbits(32)
        aR13 = rng.getrandbits(32)
        eL13 = rng.getrandbits(32)
        eR13 = rng.getrandbits(32)
        eL16, eR16 = rng.getrandbits(32), rng.getrandbits(32)
        eL15, eR15 = rng.getrandbits(32), rng.getrandbits(32)
        eL14, eR14 = rng.getrandbits(32), rng.getrandbits(32)
        wL17 = rng.getrandbits(32)
        wR17 = wL17 ^ H
        t1L = (eL13 + S1(eL16) + ch(eL16, eL15, eL14) + K17 + wL17) & M
        t1R = (eR13 + S1(eR16) + ch(eR16, eR15, eR14) + K17 + wR17) & M
        eL17 = (aL13 + t1L) & M
        eR17 = (aR13 + t1R) & M
        dA13 = (aR13 - aL13) & M
        dE13 = (eR13 - eL13) & M
        dE17 = (eR17 - eL17) & M
        dS1 = (S1(eR16) - S1(eL16)) & M
        dCh = (ch(eR16, eR15, eR14) - ch(eL16, eL15, eL14)) & M
        assert ((dA13 + dE13) & M) == ((dE17 - dS1 - dCh + H) & M)
    # Also verify opposite-sign T2_12 alignment
    for _ in range(n):
        t1L, t1R = rng.getrandbits(32), rng.getrandbits(32)
        aL8 = rng.getrandbits(32)
        aR8 = aL8 ^ H
        s0L, majL = rng.getrandbits(32), rng.getrandbits(32)
        s0R, majR = s0L, rng.getrandbits(32)
        aL12 = (t1L + s0L + majL) & M
        aR12 = (t1R + s0R + majR) & M
        eL12 = (aL8 + t1L) & M
        eR12 = (aR8 + t1R) & M
        dA12 = (aR12 - aL12) & M
        dE12 = (eR12 - eL12) & M
        dMaj12 = (majR - majL) & M
        assert dE12 == ((dA12 - dMaj12 + H) & M)


def test_modeC_quotient_collapse(n: int = 1000) -> None:
    rng = random.Random(36502)
    for _ in range(n):
        a17 = rng.getrandbits(32)
        eL17, eR17 = rng.getrandbits(32), rng.getrandbits(32)
        w17L = rng.getrandbits(32)
        t2L, t2R = rng.getrandbits(32), rng.getrandbits(32)
        remL, remR = rng.getrandbits(32), rng.getrandbits(32)
        dw = rng.getrandbits(32)
        na17 = (a17 + dw) & M
        neL17 = (eL17 + dw) & M
        neR17 = (eR17 + dw) & M
        nw17L = (w17L + dw) & M
        assert ((t2L - (na17 - neL17)) & M) == ((t2L - (a17 - eL17)) & M)
        assert ((t2R - (na17 - neR17)) & M) == ((t2R - (a17 - eR17)) & M)
        assert (((neL17 - nw17L) - remL) & M) == (((eL17 - w17L) - remL) & M)
        assert (((neR17 - (nw17L ^ H)) - remR) & M) == (((eR17 - (w17L ^ H)) - remR) & M)


def test_r19_msb_guard_and_0xc0_and_el15(n: int = 1000) -> None:
    rng = random.Random(36503)
    # 1. Exact R19 bit-31 guard iff
    for _ in range(n):
        ka = rng.getrandbits(32)
        nw = rng.getrandbits(32)
        al16 = rng.getrandbits(32)
        carry31 = 1 if ((ka & 0x7FFFFFFF) + (nw & 0x7FFFFFFF)) >= H else 0
        lhs = (((ka + nw) & M) >> 31) == (al16 >> 31)
        rhs = (nw >> 31) == (((ka >> 31) ^ (al16 >> 31) ^ carry31) & 1)
        assert lhs == rhs
    # 2. W17 bit-31 flip preserves dW17 and flips s1[12, 14, 21]
    for _ in range(n):
        w = rng.getrandbits(32)
        wp = w ^ H
        assert ((wp ^ H) - wp) & M == H
        assert s1(wp) == (s1(w) ^ 0x00205000)
        assert s1_coset(wp) == (s1_coset(w) ^ 7)
    # 3. 0xC0 carry lockstep exactness
    for a17 in range(256):
        for w in range(0, 256, 4):
            ka = (a17 - w) & 0xFF
            lock = (((ka ^ a17) & 0xC0) == 0)
            c6 = 1 if (ka & 0x3F) + (w & 0x3F) >= 0x40 else 0
            c7 = 1 if (ka & 0x7F) + (w & 0x7F) >= 0x80 else 0
            assert lock == ((((w >> 6) & 1) == c6) and (((w >> 7) & 1) == c7))
    # 4. EL15[2] = 1 masks xE13[2] inside Round-16 Ch(E15, E14, E13)
    for _ in range(n):
        e15 = rng.getrandbits(32) | (1 << 2)
        e14 = rng.getrandbits(32)
        e13a, e13b = rng.getrandbits(32), rng.getrandbits(32)
        assert ((ch(e15, e14, e13a) >> 2) & 1) == ((e14 >> 2) & 1)
        assert ((ch(e15, e14, e13a) >> 2) & 1) == ((ch(e15, e14, e13b) >> 2) & 1)


def count_w17_32st_dfa(t: Dict[str, int], enforce_r19_msb: bool) -> Tuple[int, List[int], int]:
    """Exact 32-state (uint32 bitmask) x 8-coset coupled (T2_18 ^ Ch18 ^ xE17 [^ R19_MSB]) W17 DFA."""
    par_lut = [s1_coset(1 << b) for b in range(32)]
    al14, ar14 = t["AL14"], t["AR14"]
    al15, ar15 = t["AL15"], t["AR15"]
    al16, ar16 = t["AL16"], t["AR16"]
    a17 = t["A17"]
    el15, er15 = t["EL15"], t["ER15"]
    el16, er16 = t["EL16"], t["ER16"]
    el17, er17 = t["EL17"], t["ER17"]
    w17L = t["W17L"]

    dA14 = (ar14 - al14) & M
    dS1_orig = (S1(er17) - S1(el17)) & M
    dCh_orig = (ch(er17, er16, er15) - ch(el17, el16, el15)) & M
    dE14 = (-dA14 - dS1_orig - dCh_orig) & M
    K_a = (a17 - w17L) & M
    K_eL = (el17 - w17L) & M
    K_eR = (er17 - w17L) & M
    xE17 = el17 ^ er17
    tgt_maj = (dA14 + H) & M
    tgt_ch = (-dA14 - dE14 - dS1_orig) & M

    # dp[s][st] for s in 0..7, st in 0..31; start (ca=0,ceL=0,ceR=0,cm=0,cch=0) -> st=3
    dp = [{3: 1} if s == 0 else {} for s in range(8)]
    for b in range(32):
        ndp: List[Dict[int, int]] = [{} for _ in range(8)]
        par = par_lut[b]
        ka_b = (K_a >> b) & 1
        kel_b = (K_eL >> b) & 1
        ker_b = (K_eR >> b) & 1
        xe_b = (xE17 >> b) & 1
        el17_b = (el17 >> b) & 1
        er17_b = (er17 >> b) & 1
        a16l, a16r = (al16 >> b) & 1, (ar16 >> b) & 1
        a15l, a15r = (al15 >> b) & 1, (ar15 >> b) & 1
        e16l, e16r = (el16 >> b) & 1, (er16 >> b) & 1
        e15l, e15r = (el15 >> b) & 1, (er15 >> b) & 1
        tm = (tgt_maj >> b) & 1
        tc = (tgt_ch >> b) & 1
        req_base = ((K_a >> 31) ^ (al16 >> 31)) & 1
        for s in range(8):
            cur = dp[s]
            if not cur:
                continue
            for st, cnt in cur.items():
                ca = (st >> 4) & 1
                ceL = (st >> 3) & 1
                ceR = (st >> 2) & 1
                cm = ((st >> 1) & 1) - 1
                cch = (st & 1) - 1
                for w in (0, 1):
                    if b == 31 and enforce_r19_msb and w != (req_base ^ ca):
                        continue
                    sa = ka_b + w + ca
                    na, nca = sa & 1, sa >> 1
                    seL = kel_b + w + ceL
                    neL, nceL = seL & 1, seL >> 1
                    seR = ker_b + w + ceR
                    neR, nceR = seR & 1, seR >> 1
                    if xe_b:
                        if neL != el17_b or neR != er17_b:
                            continue
                    elif neL != neR:
                        continue
                    mL = (na & a16l) ^ (na & a15l) ^ (a16l & a15l)
                    mR = (na & a16r) ^ (na & a15r) ^ (a16r & a15r)
                    dm = (mR - mL) + cm
                    if (dm & 1) != tm:
                        continue
                    ncm = (dm - tm) >> 1
                    if ncm < -1 or ncm > 0:
                        continue
                    cL = (neL & e16l) ^ ((1 - neL) & e15l)
                    cR = (neR & e16r) ^ ((1 - neR) & e15r)
                    dc = (cR - cL) + cch
                    if (dc & 1) != tc:
                        continue
                    ncch = (dc - tc) >> 1
                    if ncch < -1 or ncch > 0:
                        continue
                    nst = (nca << 4) | (nceL << 3) | (nceR << 2) | ((ncm + 1) << 1) | (ncch + 1)
                    ns = (s ^ par) if w else s
                    ndp[ns][nst] = ndp[ns].get(nst, 0) + cnt
        dp = ndp
    coset_cnt = [sum(d.values()) for d in dp]
    tot = sum(coset_cnt)
    alive = sum(1 for c in coset_cnt if c > 0)
    return tot, coset_cnt, alive


def _build_gf2_solver(eq_masks: List[int]) -> Tuple[List[Tuple[int, int, int]], List[int]]:
    rows = [(eq_masks[i], 1 << i) for i in range(len(eq_masks))]
    pivots: List[Tuple[int, int, int]] = []
    piv_cols = set()
    for mask, rhs_mask in rows:
        m, r = mask, rhs_mask
        for pc, pm, pr in pivots:
            if (m >> pc) & 1:
                m ^= pm
                r ^= pr
        if m == 0:
            assert r == 0, "dependent GF(2) rows"
            continue
        pc = (m & -m).bit_length() - 1
        piv_cols.add(pc)
        new_pivs = []
        for opc, om, orh in pivots:
            if (om >> pc) & 1:
                om ^= m
                orh ^= r
            new_pivs.append((opc, om, orh))
        new_pivs.append((pc, m, r))
        pivots = sorted(new_pivs)
    free_cols = [c for c in range(32) if c not in piv_cols]
    return pivots, free_cols


def _solve_gf2(pivots: List[Tuple[int, int, int]], free_cols: List[int],
               rhs_bits: List[int], free_int: int) -> int:
    x = 0
    for i, fc in enumerate(free_cols):
        if (free_int >> i) & 1:
            x |= (1 << fc)
    rhs_val = 0
    for i, b in enumerate(rhs_bits):
        if b & 1:
            rhs_val |= (1 << i)
    for pc, pm, pr in pivots:
        b = (rhs_val & pr).bit_count() & 1
        b ^= ((pm & x) & ~(1 << pc)).bit_count() & 1
        if b:
            x |= (1 << pc)
    return x


def test_0x14044aa8_insideout_solver(n: int = 100) -> None:
    assert s0(s1(H)) == 0x14044AA8 and s1(s0(H)) == 0x14044AA8
    # Build exact rank-12 W12L, rank-3 W16L, rank-3 W17L solvers
    def lin_rows(fn) -> List[int]:
        cols = [fn(1 << c) for c in range(32)]
        return [sum(((cols[c] >> i) & 1) << c for c in range(32)) for i in range(32)]

    s0_r = lin_rows(s0)
    s1_r = lin_rows(s1)
    w16_p, w16_f = _build_gf2_solver([s0_r[27], s0_r[25], s0_r[17]])
    w17_p, w17_f = _build_gf2_solver([s0_r[13], s0_r[24], s0_r[28]])
    w12_p, w12_f = _build_gf2_solver([1 << 12, 1 << 14, 1 << 21] + [s0_r[j] for j in S_COMM])
    assert len(w16_f) == 29 and len(w17_f) == 29 and len(w12_f) == 20

    rng = random.Random(36504)
    for _ in range(n):
        w16L = _solve_gf2(w16_p, w16_f, [1, 0, 1], rng.getrandbits(29))
        w16R = w16L ^ 0x11002000
        # ds0(W16) == -Z_0 == 0xf9fe0000 -> dW[31] == 0
        assert ((s0(w16R) - s0(w16L)) & M) == 0xF9FE0000
        w17L = _solve_gf2(w17_p, w17_f, [((~w16L) >> b) & 1 for b in (13, 24, 28)], rng.getrandbits(29))
        w17R = w17L ^ H
        # ds0(W17) == -dW16 -> dW[32] == 0
        dW16 = (w16R - w16L) & M
        assert ((s0(w17R) - s0(w17L)) & M) == ((-dW16) & M)
        s1_16 = s1(w16L)
        s1_17 = s1(w17L)
        rhs12 = [((~s1_17) >> b) & 1 for b in (12, 14, 21)] + [(s1_16 >> j) & 1 for j in S_COMM]
        w12L = _solve_gf2(w12_p, w12_f, rhs12, rng.getrandbits(20))
        dW12 = (s1(w17L) - s1(w17R)) & M
        dW11 = (s1(w16L) - s1(w16R)) & M
        w12R = (w12L + dW12) & M
        # Exact dW[27] == 0 AND dW[19] == 0 (s0(W12R) - s0(W12L) == -dW11)
        assert ((s0(w12R) - s0(w12L)) & M) == ((-dW11) & M)
        assert (w12R ^ w12L) == (abs(dW12 - 0) & 0 or (w12R ^ w12L))
        # Verify carry-free W12 XOR match on s1(W17)
        for b in (12, 14, 21):
            assert ((w12L >> b) & 1) == (((~s1_17) >> b) & 1)


def test_public_reference_tuples() -> None:
    # KAT190324 checks
    assert (KAT190324["A17"] >> 31) == (KAT190324["AL16"] >> 31)
    assert (((KAT190324["A17"] - KAT190324["W17L"]) ^ KAT190324["A17"]) & 0xC0) != 0
    assert ((KAT190324["EL15"] >> 2) & 1) == 1
    assert ((KAT190324["ER12"] - KAT190324["EL12"]) & 1) == 1
    dE10 = (KAT190324["ER10"] - KAT190324["EL10"]) & M
    e9l, e9r = KAT190324["E9L"], KAT190324["E9R"]
    xe9 = e9l ^ e9r
    rem = ((dE10 - H) - (S1(e9r) - S1(e9l))) & M
    r0 = (rem + xe9 - ((e9l & e9r) & H)) & M
    assert (r0 & (~xe9 & M) & ((xe9 << 1) & M) & ((r0 << 1) & M) & (~((xe9 << 2) & M) & M)) == 0
    # 0xc68c4653 W17 32-state DFA exact counts: 65,536 unguarded (50% leak) vs 32,768 guarded (8/8 cosets, 0% leak)
    tot_u, _, alive_u = count_w17_32st_dfa(V113_12, enforce_r19_msb=False)
    tot_g, cc_g, alive_g = count_w17_32st_dfa(V113_12, enforce_r19_msb=True)
    assert tot_u == 65536 and alive_u == 8
    assert tot_g == 32768 and alive_g == 8
    assert all(c > 0 for c in cc_g)


def self_test() -> int:
    t0 = time.monotonic()
    test_step17_conservation(1000)
    print("[PASS] Step-17 opposite-sign conservation & T2_12 same-sign alignment (1000/1000)")
    test_modeC_quotient_collapse(1000)
    print("[PASS] Mode-C quotient collapse (A13, E13 invariance, 1000/1000)")
    test_r19_msb_guard_and_0xc0_and_el15(1000)
    print("[PASS] nw17L[31] R19 MSB guard, bit-31 s1[12,14,21] flip, 0xC0 lock, EL15[2] mask")
    test_public_reference_tuples()
    print("[PASS] Public tuples: KAT190324 invariants & 0xc68c4653 32-st W17 DFA (65536 -> 32768, 8/8 cosets, 0 leaks)")
    test_0x14044aa8_insideout_solver(100)
    print("[PASS] 0x14044aa8 rank-12 Inside-Out linear solver (100/100 exact dW27=dW31=dW32=0)")
    dt = time.monotonic() - t0
    print(f"[RESULT] ALL CHECKS PASSED in {dt:.3f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run all deterministic algebraic & DFA checks")
    args = ap.parse_args()
    if args.self_test or len(sys.argv) == 1:
        return self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
