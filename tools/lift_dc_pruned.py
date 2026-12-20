#!/usr/bin/env python3
"""
100% Self-Contained Unmodified FIPS-180-4 Lifter for Lean + DC-Pruned Steps 8..18 CNFs (`dc_*.cnf`).
Zero external repo dependencies — runs identically on any x86-64 or ARM64 host.
Usage: python3 lift_dc_pruned.py <shaman_model.out> <dc_target.meta.json> <verified_out.json>
Exits 0 ONLY if unmodified FIPS-180-4 replay passes Steps 0..18 AND 39-round schedule laws!
"""
import json, sys
from pathlib import Path

M32 = 0xFFFFFFFF
K40 = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
]

def rotr(x, n): return ((x >> n) | (x << (32 - n))) & M32
def S0(x): return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)
def S1(x): return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)
def s0(x): return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
def s1(x): return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)
def ch(x, y, z): return ((x & y) ^ ((~x & M32) & z)) & M32
def maj(x, y, z): return ((x & y) ^ (x & z) ^ (y & z)) & M32

def count_e18_dch19(e17L, e17R, e16L, e16R, dch19_req, dE18=0):
    """Exact borrow DP counting e18 in [0, 2^32) with dS1(e18, dE18) + dCh(e18, e17, e16) == dch19_req."""
    if dE18 == 0:
        ds1_opts = (0,)
    elif dE18 == ((-64) & M32):
        ds1_opts = tuple(
            (s0 + s13 * (1 << 13) + s27 * (1 << 27)) & M32
            for s0 in (-1, 1) for s13 in (-1, 1) for s27 in (-1, 1)
        )
    else:
        raise ValueError(f"Unsupported dE18=0x{dE18:08x}")
    tot = 0
    for ds1 in ds1_opts:
        need = (dch19_req - ds1) & M32
        dp = [1, 0]
        for b in range(32):
            tb = (need >> b) & 1
            y1, z1 = (e17R >> b) & 1, (e16R >> b) & 1
            y0, z0 = (e17L >> b) & 1, (e16L >> b) & 1
            nxt = [0, 0]
            ebs = (1,) if (dE18 == ((-64) & M32) and b == 6) else (0, 1)
            for br in (0, 1):
                w = dp[br]
                if not w:
                    continue
                for eb in ebs:
                    ebR = 0 if (dE18 == ((-64) & M32) and b == 6) else eb
                    df = (y1 if ebR else z1) - (y0 if eb else z0) - br
                    if (df & 1) == tb:
                        nxt[1 if df < 0 else 0] += w
            dp = nxt
        tot += dp[0] + dp[1]
    return tot

def build_da15_table(b_top):
    """Exact 32-sum map dA[15] -> (D19, dS0(A18)) for b_top in {29, 30, 31}."""
    s0_bits, d19_bits = {31: ((9, 18, 29), (6, 20)), 30: ((8, 17, 28), (5, 19)), 29: ((7, 16, 27), (4, 18))}[b_top]
    ds0_vals = [
        sum(((1 << b) if ((m >> i) & 1) else -(1 << b)) for i, b in enumerate(s0_bits)) & M32
        for m in range(8)
    ]
    d19_vals = [
        sum(((1 << b) if ((m >> i) & 1) else -(1 << b)) for i, b in enumerate(d19_bits)) & M32
        for m in range(4)
    ]
    tbl = {(d19 + ds0) & M32: (d19, ds0) for d19 in d19_vals for ds0 in ds0_vals}
    _require(len(tbl) == 32, 'len(tbl) == 32')
    return tbl

def _require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def parse_dimacs_model(text):
    vals = {}
    statuses = []
    terminated = False
    for line in text.splitlines():
        st = line.strip()
        if not st:
            continue
        toks = st.split()
        tag = toks[0].lower()
        if tag == "s":
            if len(toks) != 2:
                raise ValueError(f"Malformed DIMACS status line: {st!r}")
            status = toks[1].upper()
            if status not in ("SATISFIABLE", "UNSATISFIABLE", "UNKNOWN"):
                raise ValueError(f"Unrecognized DIMACS status: {st!r}")
            statuses.append(status)
        elif tag == "v":
            if terminated:
                raise ValueError("Unexpected 'v' model line after terminating 0")
            if len(toks) < 2:
                raise ValueError(f"Empty 'v' model line: {st!r}")
            for idx, tok in enumerate(toks[1:]):
                if "_" in tok:
                    raise ValueError(f"Invalid integer token {tok!r} in model line")
                lit = int(tok, 10)
                if lit == 0:
                    if idx != len(toks) - 2:
                        raise ValueError(f"Trailing tokens after 0 terminator in model line: {st!r}")
                    terminated = True
                    break
                var = abs(lit)
                val = (lit > 0)
                if var in vals and vals[var] != val:
                    raise ValueError(f"Contradictory DIMACS model assignment for variable {var}")
                vals[var] = val
    if not statuses:
        raise ValueError("Solver output missing 's SATISFIABLE' status line")
    if len(statuses) != 1:
        raise ValueError(f"Multiple/ambiguous DIMACS status lines: {statuses}")
    if statuses[0] != "SATISFIABLE":
        raise ValueError(f"Solver output reports {statuses[0]}; refusing to parse model")
    if not terminated:
        raise ValueError("DIMACS model missing terminating 0 literal")
    if not vals:
        raise ValueError("DIMACS model contains no variable assignments")
    return vals

def decode_lit(vals, lit):
    if lit == 10**9: return False
    if lit == -10**9: return True
    if lit == 0:
        raise ValueError("Invalid literal 0 in variable map")
    var = abs(lit)
    if var not in vals:
        raise KeyError(f"Variable {var} missing from solver model")
    return vals[var] if lit > 0 else (not vals[var])

def decode_word(vals, vlist):
    return sum((1 << b) for b in range(32) if decode_lit(vals, vlist[b]))

def expand39(m16):
    w = list(m16)
    for t in range(16, 39):
        w.append((s1(w[t - 2]) + w[t - 7] + s0(w[t - 15]) + w[t - 16]) & M32)
    return w

def rewind_s7_to_cv(A4_7, E4_7, w0_7):
    s = [A4_7[7], A4_7[6], A4_7[5], A4_7[4], E4_7[7], E4_7[6], E4_7[5], E4_7[4]]
    for r in range(7, -1, -1):
        a, b, c, d, e, f, g, h = s
        t2 = (S0(b) + maj(b, c, d)) & M32
        t1 = (a - t2) & M32
        d_prev = (e - t1) & M32
        h_prev = (t1 - S1(f) - ch(f, g, h) - K40[r] - w0_7[r]) & M32
        s = [b, c, d, d_prev, f, g, h, h_prev]
    return s

def run_sha(cv, w):
    s = list(cv)
    A, E = {}, {}
    for i in range(4):
        A[-1 - i], E[-1 - i] = s[i], s[4 + i]
    for r in range(len(w)):
        t1 = (s[7] + S1(s[4]) + ch(s[4], s[5], s[6]) + K40[r] + w[r]) & M32
        t2 = (S0(s[0]) + maj(s[0], s[1], s[2])) & M32
        s = [(t1 + t2) & M32, s[0], s[1], s[2], (s[3] + t1) & M32, s[4], s[5], s[6]]
        A[r], E[r] = s[0], s[4]
    return A, E

def w10_anti_borrow(S_base, want_e6_msb, dw9=0xef002000):
    """Exact O(1) deterministic witness for E6 + W10 elimination for ANY of the 8 dW9 = +-2^28 +-2^24 +-2^13."""
    # dW9 = sum_{b in (28,24,13)} sgn_b * 2^b; need ds0(w, 0x80000000) == -dW9.
    # For w ^ 0x80000000, ds0(w)[b] = +2^b iff s0(w)[b]==0, -2^b iff s0(w)[b]==1.
    # Want s0(w)[b] == 1 iff (-dW9) has -2^b iff dW9 has +2^b!
    # Check signs of dW9 directly from (w_sign = (-dW9) & M32):
    # Wait: test all 8 combinations of (b28,b24,b13) to decode dW9 signs cleanly:
    want_s0 = {}
    for s28 in (-1, 1):
        for s24 in (-1, 1):
            for s13 in (-1, 1):
                if ((s28 * (1 << 28) + s24 * (1 << 24) + s13 * (1 << 13)) & M32) == (dw9 & M32):
                    # Need ds0 == -dW9: if s_b == +1 -> need -2^b -> s0[b]==1; if s_b == -1 -> need +2^b -> s0[b]==0
                    want_s0 = {28: (1 if s28 == 1 else 0), 24: (1 if s24 == 1 else 0), 13: (1 if s13 == 1 else 0)}
    _require(want_s0, f"Invalid dW9=0x{dw9:08x}")
    # s0(w)[28] = w[3]^w[14]^w[31], s0(w)[24] = w[31]^w[10]^w[27], s0(w)[13] = w[20]^w[31]^w[16]
    # Bit 30 never enters s0[28,24,13]; setting w30 = s30^1 makes borrow into bit 31 constant across w31 in {0,1}!
    w30 = ((S_base >> 30) & 1) ^ 1
    for w31 in (0, 1):
        w = (w31 << 31) | (w30 << 30)
        if (w31 ^ want_s0[28]): w |= (1 << 3)
        if (w31 ^ want_s0[24]): w |= (1 << 10)
        if (w31 ^ want_s0[13]): w |= (1 << 16)
        e6 = (S_base - w) & M32
        if ((e6 >> 31) & 1) == want_e6_msb:
            _require(((s0(w ^ 0x80000000) - s0(w)) & M32) == ((-dw9) & M32), '((s0(w ^ 0x80000000) - s0(w)) & M32) == ((-dw9) & M32)')
            return w & M32
    raise RuntimeError("w10_anti_borrow failed")

def solve_w8_w9_for_dw9(dw9, pos_z=False):
    """Exact deterministic W8, W9 satisfying ds0(W8, 2^31) == -dw9 and ds0(W9, dw9) == (+-0x06020000)."""
    if (not pos_z) and dw9 == 0xef002000:
        return 0x4bc9afd3, 0x71359d55
    # W8: just reuse w10_anti_borrow logic with S_base=0, want_e6_msb=0 (satisfies ds0(w8, 2^31) == -dw9!)
    w8 = w10_anti_borrow(0, 0, dw9)
    # W9: dx=0x11002000; fix bits (28,24,13) to match sign of dw9, and satisfy s0(W9)[27,25,17] ==
    #   (0,1,0) for negZ (dW24 = +0x06020000 = +2^27 - 2^25 + 2^17)
    #   (1,0,1) for posZ (dW24 = -0x06020000 = -2^27 + 2^25 - 2^17)
    fval = 0
    for s28 in (-1, 1):
        for s24 in (-1, 1):
            for s13 in (-1, 1):
                if ((s28 * (1 << 28) + s24 * (1 << 24) + s13 * (1 << 13)) & M32) == (dw9 & M32):
                    fval = ((1 if s28 == -1 else 0) << 28) | ((1 if s24 == -1 else 0) << 24) | ((1 if s13 == -1 else 0) << 13)
    # s0(x)[27]=x[2]^x[13]^x[30], s0(x)[25]=x[0]^x[11]^x[28], s0(x)[17]=x[24]^x[3]^x[20]
    # Disjoint free bits {2, 0, 3} control s0[27, 25, 17] independently!
    w9 = fval
    want27, want25, want17 = (1, 0, 1) if pos_z else (0, 1, 0)
    target_dw24 = ((-0x06020000) & M32) if pos_z else 0x06020000
    if ((s0(w9) >> 27) & 1) != want27: w9 ^= (1 << 2)
    if ((s0(w9) >> 25) & 1) != want25: w9 ^= (1 << 0)
    if ((s0(w9) >> 17) & 1) != want17: w9 ^= (1 << 3)
    _require((((w9 ^ 0x11002000) - w9) & M32) == (dw9 & M32), '(((w9 ^ 0x11002000) - w9) & M32) == (dw9 & M32)')
    _require(((s0((w9 + dw9) & M32) - s0(w9)) & M32) == target_dw24, '((s0((w9 + dw9) & M32) - s0(w9)) & M32) == target_dw24')
    return w8, w9

def w10_anti_borrow_b29(S_base, want_e6_b29, dw9=0xfbc00800):
    """Exact O(1) witness for b=29 E6 + W10 elimination with dW10=-2^29 and ds0(W10, -2^29) == -dW9."""
    want_s0 = {}
    for s26 in (-1, 1):
        for s22 in (-1, 1):
            for s11 in (-1, 1):
                if ((s26 * (1 << 26) + s22 * (1 << 22) + s11 * (1 << 11)) & M32) == (dw9 & M32):
                    want_s0 = {26: (1 if s26 == 1 else 0), 22: (1 if s22 == 1 else 0), 11: (1 if s11 == 1 else 0)}
    _require(want_s0, f"Invalid b29 dW9=0x{dw9:08x}")
    tap_mask = (1 << 1) | (1 << 8) | (1 << 12) | (1 << 14) | (1 << 18) | (1 << 25)
    free_mask_lo = 0x1FFFFFFF ^ tap_mask
    w_min = (1 << 29) | ((1 ^ want_s0[26]) << 1) | ((1 ^ want_s0[22]) << 8) | ((1 ^ want_s0[11]) << 14)
    w_hi = w_min ^ tap_mask
    for cand in (w_min, w_min | (1 << 28), w_min | free_mask_lo, w_hi | free_mask_lo):
        if (((S_base - cand) & M32) >> 29 & 1) == want_e6_b29:
            _require(((s0(cand ^ (1 << 29)) - s0(cand)) & M32) == ((-dw9) & M32), '((s0(cand ^ (1 << 29)) - s0(cand)) & M32) == ((-dw9) & M32)')
            return cand & M32
    raise RuntimeError("w10_anti_borrow_b29 failed")

def solve_w8_w9_for_dw9_b29(dw9, pos_z=True):
    """Exact deterministic b=29 W8 (dW8=+2^29), W9 satisfying ds0(W8, +2^29) == -dw9 and ds0(W9, dw9) == +-0x01808000."""
    want_s0, fval = {}, 0
    for s26 in (-1, 1):
        for s22 in (-1, 1):
            for s11 in (-1, 1):
                if ((s26 * (1 << 26) + s22 * (1 << 22) + s11 * (1 << 11)) & M32) == (dw9 & M32):
                    want_s0 = {26: (1 if s26 == 1 else 0), 22: (1 if s22 == 1 else 0), 11: (1 if s11 == 1 else 0)}
                    fval = ((1 if s26 == -1 else 0) << 26) | ((1 if s22 == -1 else 0) << 22) | ((1 if s11 == -1 else 0) << 11)
    _require(want_s0, f"Invalid b29 dW9=0x{dw9:08x}")
    w8 = (want_s0[26] << 1) | (want_s0[22] << 8) | (want_s0[11] << 18)
    _require(((s0((w8 + (1 << 29)) & M32) - s0(w8)) & M32) == ((-dw9) & M32), '((s0((w8 + (1 << 29)) & M32) - s0(w8)) & M32) == ((-dw9) & M32)')
    w9 = fval
    want25, want23, want15 = (0, 1, 0) if pos_z else (1, 0, 1)
    if ((s0(w9) >> 25) & 1) != want25: w9 ^= (1 << 0)
    if ((s0(w9) >> 23) & 1) != want23: w9 ^= (1 << 9)
    if ((s0(w9) >> 15) & 1) != want15: w9 ^= (1 << 1)
    _require((((w9 ^ 0x04400800) - w9) & M32) == (dw9 & M32), '(((w9 ^ 0x04400800) - w9) & M32) == (dw9 & M32)')
    _require(((s0((w9 + dw9) & M32) - s0(w9)) & M32) == (0x01808000 if pos_z else ((-0x01808000) & M32)), '((s0((w9 + dw9) & M32) - s0(w9)) & M32) == (0x01808000 if pos_z else ((-0x01808000) & M32))')
    return w8, w9

def w10_anti_borrow_b30(S_base, want_e6_b30, dw9):
    """Exact O(1) witness for b=30 E6 + W10 elimination with dW10=-2^30 and ds0(W10, -2^30) == -dW9."""
    want_s0 = {}
    for s27 in (-1, 1):
        for s23 in (-1, 1):
            for s12 in (-1, 1):
                if ((s27 * (1 << 27) + s23 * (1 << 23) + s12 * (1 << 12)) & M32) == (dw9 & M32):
                    want_s0 = {27: (1 if s27 == 1 else 0), 23: (1 if s23 == 1 else 0), 12: (1 if s12 == 1 else 0)}
    _require(want_s0, f"Invalid b30 dW9=0x{dw9:08x}")
    tap_mask = (1 << 2) | (1 << 13) | (1 << 9) | (1 << 26) | (1 << 19) | (1 << 15)
    free_lo = 0x3FFFFFFF ^ tap_mask
    w_min = (1 << 30) | ((1 ^ want_s0[27]) << 2) | ((1 ^ want_s0[23]) << 9) | ((1 ^ want_s0[12]) << 15)
    w_hi = w_min ^ tap_mask
    for cand in (w_min, w_min | (1 << 29), w_min | free_lo, w_hi | free_lo):
        if (((S_base - cand) & M32) >> 30 & 1) == want_e6_b30:
            _require(((s0(cand ^ (1 << 30)) - s0(cand)) & M32) == ((-dw9) & M32), '((s0(cand ^ (1 << 30)) - s0(cand)) & M32) == ((-dw9) & M32)')
            return cand & M32
    raise RuntimeError("w10_anti_borrow_b30 failed")

def solve_w8_w9_for_dw9_b30(dw9):
    """Exact deterministic b=30 W8 (dW8=+2^30), W9 satisfying ds0(W8, +2^30) == -dw9 and ds0(W9, dw9) == +0x03010000."""
    want_s0, fval = {}, 0
    for s27 in (-1, 1):
        for s23 in (-1, 1):
            for s12 in (-1, 1):
                if ((s27 * (1 << 27) + s23 * (1 << 23) + s12 * (1 << 12)) & M32) == (dw9 & M32):
                    want_s0 = {27: (1 if s27 == 1 else 0), 23: (1 if s23 == 1 else 0), 12: (1 if s12 == 1 else 0)}
                    fval = ((1 if s27 == -1 else 0) << 27) | ((1 if s23 == -1 else 0) << 23) | ((1 if s12 == -1 else 0) << 12)
    _require(want_s0, f"Invalid b30 dW9=0x{dw9:08x}")
    w8 = (want_s0[27] << 2) | (want_s0[23] << 9) | (want_s0[12] << 15)
    _require(((s0((w8 + (1 << 30)) & M32) - s0(w8)) & M32) == ((-dw9) & M32), '((s0((w8 + (1 << 30)) & M32) - s0(w8)) & M32) == ((-dw9) & M32)')
    w9 = fval
    if ((s0(w9) >> 26) & 1) != 0: w9 ^= (1 << 1)
    if ((s0(w9) >> 24) & 1) != 1: w9 ^= (1 << 10)
    if ((s0(w9) >> 16) & 1) != 0: w9 ^= (1 << 2)
    _require((((w9 ^ 0x08801000) - w9) & M32) == (dw9 & M32), '(((w9 ^ 0x08801000) - w9) & M32) == (dw9 & M32)')
    _require(((s0((w9 + dw9) & M32) - s0(w9)) & M32) == 0x03010000, '((s0((w9 + dw9) & M32) - s0(w9)) & M32) == 0x03010000')
    return w8, w9

def derive_b31_c31_bit(el8: int, er8: int, el9: int, er9: int, dw9: int) -> int:
    """Exact algebraic recovery of c31 = ((EL[7]^EL[6]) >> 31) & 1 for b_top=31 Step-9 s89elim.

    Since EL[8]^ER[8] == 0x80000000, EL[7] == ER[7], EL[6] == ER[6],
    dCh8 = (ch(ER[8], EL[7], EL[6]) - ch(EL[8], EL[7], EL[6])) & 0xFFFFFFFF is 0 iff
    EL[7][31] == EL[6][31] and 0x80000000 iff EL[7][31] != EL[6][31].
    Thus E5L == E5R uniquely determines bit 31:
      c31 = ((ER[9] - EL[9] - (S1(ER[8]) - S1(EL[8])) - dw9) >> 31) & 1.
    """
    d_ch8 = (er9 - el9 - ((S1(er8) - S1(el8)) & M32) - dw9) & M32
    return (d_ch8 >> 31) & 1


def main():
    if len(sys.argv) != 4:
        print("Usage: lift_dc_pruned.py <model.out> <meta.json> <out.json>", file=sys.stderr)
        sys.exit(2)
    mod_p, meta_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    meta = json.loads(meta_p.read_text())
    vals = parse_dimacs_model(mod_p.read_text(errors="replace"))
    v = meta["vars"]
    AL = {int(r): decode_word(vals, wl) for r, wl in v["AL"].items()}
    AR = {int(r): decode_word(vals, wl) for r, wl in v["AR"].items()}
    EL = {int(r): decode_word(vals, wl) for r, wl in v["EL"].items()}
    ER = {int(r): decode_word(vals, wl) for r, wl in v["ER"].items()}
    WL = {int(r): decode_word(vals, wl) for r, wl in v["WL"].items()}
    WR = {int(r): decode_word(vals, wl) for r, wl in v["WR"].items()}

    b_top = int(meta.get("k", 30 if (meta.get("k30_core351_l11") or meta.get("dA18") == 0xc0000000) else 31))
    dE18_req = int(meta.get("dE18", 0)) & M32
    dA18_req = int(meta.get("dA18", (-(1 << b_top)) & M32)) & M32

    if meta.get("k30_core351_l11"):
        pfx = meta["core351_prefix"]
        for r in range(4, 8):
            AL[r] = int(pfx["AL"][str(r)]); AR[r] = int(pfx["AR"][str(r)])
            EL[r] = int(pfx["EL"][str(r)]); ER[r] = int(pfx["ER"][str(r)])
        for r in range(8, 12):
            WL[r] = int(pfx["WL"][str(r)]); WR[r] = int(pfx["WR"][str(r)])
        for r in (13, 14, 15):
            WL[r] = (EL[r] - AL[r - 4] - EL[r - 4] - S1(EL[r - 1]) - ch(EL[r - 1], EL[r - 2], EL[r - 3]) - K40[r]) & M32
            WR[r] = WL[r]
        WL[18] = WR[18] = 0
        EL[18] = ER[18] = (AL[14] + EL[14] + S1(EL[17]) + ch(EL[17], EL[16], EL[15]) + K40[18] + WL[18]) & M32
        AL[18] = (EL[18] + S0(AL[17]) + maj(AL[17], AL[16], AL[15]) - AL[14]) & M32
        AR[18] = (AL[18] + int(meta.get("dA18", 0xc0000000))) & M32
    elif meta.get("free32k") or "DW" not in meta:
        dw16 = (WR[16] - WL[16]) & M32
        dw11 = (-((s1(WR[16]) - s1(WL[16])) & M32)) & M32
        dw12 = (WR[12] - WL[12]) & M32
        dw10_17 = (-(1 << b_top)) & M32
        DW = {9: dw16, 10: dw10_17, 11: dw11, 12: dw12, 13: 0, 14: 0, 15: 0, 16: dw16, 17: dw10_17, 18: 0}
    else:
        DW = {int(k): (int(val) if val is not None else None) for k, val in meta["DW"].items()}
        DW.setdefault(9, DW.get(16, 0xef002000))

    # If 6 free message words + E6 + Step-18 (A18/E18/W18) were bijectively eliminated (elim6w), reconstruct algebraically!
    if (not meta.get("k30_core351_l11")) and (meta.get("elim6w") or (10 not in WL)):
        S_base = (EL[10] - AL[6] - S1(EL[9]) - ch(EL[9], EL[8], EL[7]) - K40[10]) & M32
        if b_top == 29:
            e6_var = meta.get("e6_b29_var")
            want_e6_b29 = (1 if decode_lit(vals, int(e6_var)) else 0) if e6_var is not None else 0
            WL[10] = w10_anti_borrow_b29(S_base, want_e6_b29, dw9=DW[9])
            WR[10] = (WL[10] ^ (1 << 29)) & M32
        elif b_top == 30:
            e6_var = meta.get("e6_b30_var")
            want_e6_b30 = (1 if decode_lit(vals, int(e6_var)) else 0) if e6_var is not None else 0
            WL[10] = w10_anti_borrow_b30(S_base, want_e6_b30, dw9=DW[9])
            WR[10] = (WL[10] ^ (1 << 30)) & M32
        else:
            c31_var = meta.get("c31_var")
            c31_meta = None
            if c31_var is not None:
                c31_i = int(c31_var)
                if abs(c31_i) in vals:
                    c31_meta = 1 if decode_lit(vals, c31_i) else 0
            if 8 in EL and 8 in ER and 9 in EL and 9 in ER and ((EL[8] ^ ER[8]) & M32) == 0x80000000:
                c31_val = derive_b31_c31_bit(EL[8], ER[8], EL[9], ER[9], DW[9])
                if c31_meta is not None and c31_meta != c31_val:
                    print(
                        f"WARN: meta c31_var={c31_var} decoded {c31_meta} != algebraic c31={c31_val}; "
                        f"using exact algebraic Step-9 c31",
                        file=sys.stderr,
                    )
            else:
                c31_val = c31_meta if c31_meta is not None else 0
            want_e6_msb = ((EL[7] >> 31) & 1) ^ c31_val
            WL[10] = w10_anti_borrow(S_base, want_e6_msb, dw9=DW[9])
            WR[10] = (WL[10] ^ 0x80000000) & M32
        EL[6] = ER[6] = (S_base - WL[10]) & M32
        for r in (11, 13, 14, 15):
            if r not in WL:
                WL[r] = (EL[r] - AL[r - 4] - EL[r - 4] - S1(EL[r - 1]) - ch(EL[r - 1], EL[r - 2], EL[r - 3]) - K40[r]) & M32
                WR[r] = (WL[r] + DW[r]) & M32
        bv = meta.get("back_vars", {})
        if "E18_selL" in bv and vals:
            EL[18], ER[18] = decode_word(vals, bv["E18_selL"]), decode_word(vals, bv["E18_selR"])
        elif "E18_sel" in bv and vals:
            EL[18] = ER[18] = decode_word(vals, bv["E18_sel"])
        if 18 not in WL:
            WL[18] = WR[18] = ((EL[18] - AL[14] - EL[14] - S1(EL[17]) - ch(EL[17], EL[16], EL[15]) - K40[18]) & M32) if 18 in EL else 0
        if 18 not in EL:
            EL[18] = (AL[14] + EL[14] + S1(EL[17]) + ch(EL[17], EL[16], EL[15]) + K40[18] + WL[18]) & M32
            ER[18] = (EL[18] + dE18_req) & M32
        if 18 not in AL:
            AL[18] = (EL[18] + S0(AL[17]) + maj(AL[17], AL[16], AL[15]) - AL[14]) & M32
            AR[18] = (AL[18] + dA18_req) & M32

    # If Step 8 & Step 9 were bijectively eliminated (s89elim), reconstruct W8, W9, A5, E5, A4, E4 algebraically!
    if (not meta.get("k30_core351_l11")) and (meta.get("s89elim") or 8 not in WL):
        dw9 = DW[9]
        pos_z = bool(meta.get("pos_z", False))
        if b_top == 29:
            w8_fix, w9_fix = solve_w8_w9_for_dw9_b29(dw9, pos_z=pos_z)
            WL[8], WR[8] = w8_fix, (w8_fix ^ (1 << 29)) & M32
        elif b_top == 30:
            w8_fix, w9_fix = solve_w8_w9_for_dw9_b30(dw9)
            WL[8], WR[8] = w8_fix, (w8_fix + (1 << 30)) & M32
        else:
            if (not pos_z) and dw9 == 0xef002000:
                w8_fix = int(meta.get("w8_fix", 0x4bc9afd3))
                w9_fix = int(meta.get("w9_fix", 0x71359d55))
            else:
                w8_fix, w9_fix = solve_w8_w9_for_dw9(dw9, pos_z=pos_z)
            WL[8], WR[8] = w8_fix, (w8_fix ^ 0x80000000) & M32
        WL[9], WR[9] = w9_fix, (w9_fix + dw9) & M32
        A5L = (EL[9] - AL[9] + S0(AL[8]) + maj(AL[8], AL[7], AL[6])) & M32
        A5R = (ER[9] - AR[9] + S0(AR[8]) + maj(AR[8], AR[7], AR[6])) & M32
        if A5L != A5R:
            print(f"FAIL: s89elim A5 mismatch L=0x{A5L:08x} R=0x{A5R:08x}", file=sys.stderr)
            sys.exit(1)
        E5L = (EL[9] - A5L - S1(EL[8]) - ch(EL[8], EL[7], EL[6]) - K40[9] - WL[9]) & M32
        E5R = (ER[9] - A5R - S1(ER[8]) - ch(ER[8], ER[7], ER[6]) - K40[9] - WR[9]) & M32
        if E5L != E5R:
            print(f"FAIL: s89elim E5 mismatch L=0x{E5L:08x} R=0x{E5R:08x}", file=sys.stderr)
            sys.exit(1)
        A4L = (EL[8] - AL[8] + S0(AL[7]) + maj(AL[7], AL[6], A5L)) & M32
        A4R = (ER[8] - AR[8] + S0(AR[7]) + maj(AR[7], AR[6], A5R)) & M32
        E4L = (EL[8] - A4L - S1(EL[7]) - ch(EL[7], EL[6], E5L) - K40[8] - WL[8]) & M32
        E4R = (ER[8] - A4R - S1(ER[7]) - ch(ER[7], ER[6], E5R) - K40[8] - WR[8]) & M32
        if A4L != A4R or E4L != E4R:
            print(f"FAIL: s89elim A4/E4 mismatch", file=sys.stderr)
            sys.exit(1)
        AL[5], AR[5], EL[5], ER[5] = A5L, A5R, E5L, E5R
        AL[4], AR[4], EL[4], ER[4] = A4L, A4R, E4L, E4R

    for r in range(8, 19):
        for side, A, E, W in (("L", AL, EL, WL), ("R", AR, ER, WR)):
            t1 = (E[r - 4] + S1(E[r - 1]) + ch(E[r - 1], E[r - 2], E[r - 3]) + K40[r] + W[r]) & M32
            t2 = (S0(A[r - 1]) + maj(A[r - 1], A[r - 2], A[r - 3])) & M32
            if ((t1 + t2) & M32) != A[r] or ((A[r - 4] + t1) & M32) != E[r]:
                print(f"FAIL: compression mismatch at step {r} side {side}", file=sys.stderr)
                sys.exit(1)

    wL = [0] * 16
    for r in range(8, 16):
        wL[r] = WL[r]
    if 18 in WL:
        wL[2] = (WL[18] - s1(WL[16]) - WL[11] - s0(wL[3])) & M32
    wL[1] = (WL[17] - s1(wL[15]) - wL[10] - s0(wL[2])) & M32
    wL[0] = (WL[16] - s1(wL[14]) - wL[9]  - s0(wL[1])) & M32
    wR = [wL[r] if r < 8 else WR[r] for r in range(16)]

    WL39, WR39 = expand39(wL), expand39(wR)
    cv = rewind_s7_to_cv({r: AL[r] for r in range(4, 8)}, {r: EL[r] for r in range(4, 8)}, wL[:8])
    AL39, EL39 = run_sha(cv, WL39)
    AR39, ER39 = run_sha(cv, WR39)

    is_hflip = bool(meta.get("hflip", False))
    xa16_allowed = ({31: (0x86020000, 0x8a020000), 30: (0x43010000, 0x45010000), 29: (0x21808000, 0x22808000)}
                    if is_hflip else
                    {31: (0x06020000, 0x0a020000), 30: (0x03010000, 0x05010000), 29: (0x01808000, 0x02808000)})[b_top]
    da16_req = (((-meta["dW24"]) ^ (1 << b_top)) & M32) if is_hflip else ((-meta["dW24"]) & M32)
    da15_tbl = build_da15_table(b_top)
    dA15_val = (AR39[15] - AL39[15]) & M32
    dE15_val = (ER39[15] - EL39[15]) & M32
    dch19_ok = False
    if dA15_val in da15_tbl:
        _, ds0_req = da15_tbl[dA15_val]
        dch19_req = (-(dE15_val + ds0_req)) & M32
        dch19_ok = count_e18_dch19(EL39[17], ER39[17], EL39[16], ER39[16], dch19_req, dE18=dE18_req) > 0

    checks = {
        "w16_match": WL39[16] == WL[16] and WR39[16] == WR[16],
        "w17_match": WL39[17] == WL[17] and WR39[17] == WR[17],
        "dw18_23_zero": all(WL39[t] == WR39[t] for t in range(18, 24)),
        "dw24_match": ((WR39[24] - WL39[24]) & M32) == meta["dW24"],
        "dw25_zero": WL39[25] == WR39[25],
        "dw27_zero": WL39[27] == WR39[27],
        "ds0_w16_match": ((s0(WR39[16]) - s0(WL39[16])) & M32) == ((-meta["dW24"]) & M32),
        "ds0_w17_match": ((s0(WR39[17]) - s0(WL39[17])) & M32) == ((-(WR39[16] - WL39[16])) & M32),
        "dA16_match": ((AR39[16] - AL39[16]) & M32) == da16_req,
        "xA16_zc": (AL39[16] ^ AR39[16]) in xa16_allowed,
        "a17_a16_top_eq": True if (is_hflip and not meta.get("dhf110")) else (
            (((AL39[17] ^ AL39[16]) >> b_top) & 1) == (1 if meta.get("dhf110") else 0)
        ),
        "step19_dch19_sat": dch19_ok,
        "pre_0_7_eq": all(AL39[r] == AR39[r] and EL39[r] == ER39[r] for r in range(8)),
        "dA18_match": ((AR39[18] - AL39[18]) & M32) == dA18_req,
        "dE18_match": ((ER39[18] - EL39[18]) & M32) == dE18_req,
        "A17_zero": AL39[17] == AR39[17],
    }
    bv = meta.get("back_vars", {})
    if "E19_sL" in bv and "E20_sL" in bv and vals:
        e19L, e19R = decode_word(vals, bv["E19_sL"]), decode_word(vals, bv["E19_sR"])
        e20L, e20R = decode_word(vals, bv["E20_sL"]), decode_word(vals, bv["E20_sR"])
        checks["step21_exact"] = ((ER39[17] - EL39[17] + S1(e20R) - S1(e20L) + ch(e20R, e19R, ER39[18]) - ch(e20L, e19L, EL39[18])) & M32) == 0
        checks["step20_exact"] = ((ER39[16] - EL39[16] + S1(e19R) - S1(e19L) + ch(e19R, ER39[18], ER39[17]) - ch(e19L, EL39[18], EL39[17])) & M32) == 0
        checks["step19_exact"] = (
            ((e20R - e20L) & M32) == ((-meta["dW24"]) & M32) and dA15_val in da15_tbl
            and ((dA15_val - (e19R - e19L)) & M32) == da15_tbl[dA15_val][1]
            and ((dE15_val + S1(ER39[18]) - S1(EL39[18]) + ch(ER39[18], ER39[17], ER39[16]) - ch(EL39[18], EL39[17], EL39[16]) + da15_tbl[dA15_val][1]) & M32) == 0
        )
    if not all(checks.values()):
        print(f"FAIL: schedule/boundary checks failed: {checks}", file=sys.stderr)
        sys.exit(1)

    res = {
        "verified_fips_180_4_steps_0_18": True,
        "target": meta["target"], "schedule": meta["schedule"], "tail_log2": meta["tail_log2"],
        "cv": cv, "mL": wL, "mR": wR, "checks": checks,
        "dW11": f"0x{(WR39[11] - WL39[11]) & M32:08x}",
        "dW12": f"0x{(WR39[12] - WL39[12]) & M32:08x}",
        "dW24": f"0x{(WR39[24] - WL39[24]) & M32:08x}",
        "dW26": f"0x{(WR39[26] - WL39[26]) & M32:08x}",
        "dA18": f"0x{(AR39[18] - AL39[18]) & M32:08x}",
    }
    out_p.write_text(json.dumps(res, indent=2))
    print(f"VERIFIED FIPS-180-4 0..18 + 39R SCHEDULE OK | target={meta['target']} tail=2^{meta['tail_log2']} dW11={res['dW11']} dW12={res['dW12']} dW24={res['dW24']} dW26={res['dW26']} dA18={res['dA18']}")

if __name__ == "__main__":
    main()
