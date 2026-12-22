#!/usr/bin/env python3
"""Universal unmodified FIPS-180-4 40-round verifier (Modes A, B, C + Legacy R=12).

Hardened release (zero bare asserts, multi-d6 twin support, arbitrary K=128/256/512+):
  - Zero bare `assert` statements (AST assert count == 0): 100% of guards raise explicit
    `VerificationError` so `python3 -O` (`__debug__ == False`) enforces every check identically.
  - Fail-closed checks:
      * F2: non-multifiber Mode A strictly enforces all_20_zero and xE5 guard.
      * F6: sibling fips_verify_r40.py verified by SHA-256 prefix & FIPS constants.
      * F7: fails closed if fiber g_honest / s25_cnt missing, None, corrupt, or non-finite.
  - Exact billing & invariant checks:
      * Independently decodes W[0..15], dW[0..15], W[14], d14, W[16], d6, d11, d15, sel27/oh27
        (arbitrary K=128/256/512+ widths, plus optional hub_oh) directly from the SAT model.
      * Verifies full unmodified 14-round (r=4..17) compression, F_4 (dW[4]=dA4=dE4=0x80000000,
        dW[12] in F4_VALID_D12_SET), xE5 guard (0x02100040), full dS18 == [dk,0,0,delta,0,0,0,-delta],
        NAF mask, exact t=18,19,26,27,28,29,30,31 closure, full 40-round schedule expansion
        (dW[16]=+dk, dW[25]=-dk, all other 20/20 dW[16..39]=0), and full 40-round collision
        compress40(cv1, WL16) == compress40(cv1, WR16).
      * Computes EXACT realized F_6(d6_got, d14), S_15_t30(d15_got, d14), and S_25(-dk, t_k)
        via zero-dependency GF(2) carry-path DP.
      * Computes EXACT realized g_honest(d14, d6_got, fiber) = C_LEGACY - log2(F_6) - log2(S_25),
        cross-checks sidecar nominal g_honest (against nominal_d6 when multi-d6) & s25_cnt,
        and reports g_honest_v3_ov40 (+0.062088 b).
      * Accepts valid unmodified-FIPS 20/20 witnesses with realized g_honest <= 127.0:
          - g_honest <= 126.5         -> TIER1_SUB126P5
          - 126.5 < g_honest <= 127.0 -> TIER2_SUB127_WORLD_RECORD
          - g_honest > 127.0          -> REJECT (fail-closed)
          - F_6 == 0 / S_15 == 0 / S_25 == 0 -> REJECT (fail-closed)
  - Multi-d6 support (generic d6_b0/d6_b1 twin pairs like 0x3fe5d000/0xbfe5d000
    or 0x3fe63000/0xbfe63000):
      * Strictly enforces ((w16L >> 16) & 1) == ((d6_got >> 31) & 1),
        d15_got == (-d6_got) & 0xFFFFFFFF, t=31 (ds0(w16L, dk) + d15_got == 0),
        exact (d6_got, d15_got) twin membership & hub/fiber coupling, and
        affine_8d_w16_parity_eqs / affine_equations parity checks.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

M32 = 0xFFFFFFFF
EXPECTED_FLEET_FV_PREFIX = "2e030387b426"
XE5_GUARD_CONST = 0x02100040
T29_XOR_B31 = 0x94857EE6
MASK_2X14 = 0x290AFDCC
ALL3072_PAIRS = (
    (1, 2), (6, 7), (9, 10), (9, 11), (9, 12), (13, 14), (5, 6), (9, 13), (16, 18)
)

# Exact g_honest billing constants for 40-round fiber evaluation
C_LEGACY = 156.0 + math.log2(44900.0 / 60998.0) + math.log2(math.log(1.0 / 0.61))
OV40_BITS = math.log2(46874.5 / 44900.0)
LIVE_NUM1_G = 127.495656320046
TIER1_MAX_DEFAULT = 126.5
G_HONEST_MAX_DEFAULT = 127.0

# Built-in unmodified FIPS-180-4 constants
_FIPS_IV = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]
_FIPS_K = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
]


class VerificationError(Exception):
    """Fail-closed verification error (never stripped by `python3 -O`)."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _rotr(x: int, n: int) -> int:
    x &= M32
    return ((x >> n) | (x << (32 - n))) & M32


def _s0(x: int) -> int:
    return _rotr(x, 7) ^ _rotr(x, 18) ^ ((x & M32) >> 3)


def _s1(x: int) -> int:
    return _rotr(x, 17) ^ _rotr(x, 19) ^ ((x & M32) >> 10)


def _S0(x: int) -> int:
    return _rotr(x, 2) ^ _rotr(x, 13) ^ _rotr(x, 22)


def _S1(x: int) -> int:
    return _rotr(x, 6) ^ _rotr(x, 11) ^ _rotr(x, 25)


def _Ch(e: int, f: int, g: int) -> int:
    return ((e & f) ^ ((~e & M32) & g)) & M32


def _Maj(a: int, b: int, c: int) -> int:
    return ((a & b) ^ (a & c) ^ (b & c)) & M32


def _expand40(w16: List[int]) -> List[int]:
    w = [x & M32 for x in w16]
    _require(len(w) == 16, f"expand40 expected 16 words, got {len(w)}")
    for t in range(16, 40):
        w.append((_s1(w[t - 2]) + w[t - 7] + _s0(w[t - 15]) + w[t - 16]) & M32)
    return w


def _compress40(cv: List[int], w16: List[int]) -> List[int]:
    w = _expand40(w16)
    a, b, c, d, e, f, g, h = [x & M32 for x in cv]
    for t in range(40):
        t1 = (h + _S1(e) + _Ch(e, f, g) + _FIPS_K[t] + w[t]) & M32
        t2 = (_S0(a) + _Maj(a, b, c)) & M32
        h, g, f, e = g, f, e, (d + t1) & M32
        d, c, b, a = c, b, a, (t1 + t2) & M32
    return [(cv[i] + v) & M32 for i, v in enumerate((a, b, c, d, e, f, g, h))]


def _step_fwd(st: List[int], w: int, t: int) -> List[int]:
    a, b, c, d, e, f, g, h = st
    t1 = (h + _S1(e) + _Ch(e, f, g) + _FIPS_K[t] + w) & M32
    t2 = (_S0(a) + _Maj(a, b, c)) & M32
    return [(t1 + t2) & M32, a, b, c, (d + t1) & M32, e, f, g]


def _rewind_4(s4: List[int], w0_3: List[int]) -> List[int]:
    st = [x & M32 for x in s4]
    for t in (3, 2, 1, 0):
        a1, a0, am1, am2, e1, e0, em1, em2 = st
        t2 = (_S0(a0) + _Maj(a0, am1, am2)) & M32
        t1 = (a1 - t2) & M32
        am3 = (e1 - t1) & M32
        em3 = (t1 - _S1(e0) - _Ch(e0, em1, em2) - _FIPS_K[t] - w0_3[t]) & M32
        st = [a0, am1, am2, am3, e0, em1, em2, em3]
    return st


def _rewind_w0_3(w4_16: List[int], w17: int, w25: int, w3: int = 0) -> List[int]:
    _require(len(w4_16) == 13, f"rewind_w0_3 expected 13 words, got {len(w4_16)}")
    w = [0] * 16
    for i in range(12):
        w[4 + i] = w4_16[i] & M32
    w16 = w4_16[12] & M32
    w[3] = w3 & M32
    w19 = (w[3] + _s0(w[4]) + w[12] + _s1(w17)) & M32
    w21 = (w[5] + _s0(w[6]) + w[14] + _s1(w19)) & M32
    w23 = (w[7] + _s0(w[8]) + w16 + _s1(w21)) & M32
    w18 = (w25 - w[9] - _s0(w[10]) - _s1(w23)) & M32
    w[2] = (w18 - _s0(w[3]) - w[11] - _s1(w16)) & M32
    w[1] = (w17 - _s0(w[2]) - w[10] - _s1(w[15])) & M32
    w[0] = (w16 - _s0(w[1]) - w[9] - _s1(w[14])) & M32
    return w[:4]


# Exact 8 F_4 output dW[12] values from dW[4] = 0x80000000:
# s0(0x80000000) = 0x11002000; ds0(w, 0x80000000) = y - 2*(s0(w)&y); dW12 = -ds0.
_F4_Y = _s0(0x80000000)
F4_VALID_D12_SET: frozenset[int] = frozenset(
    (-((_F4_Y - 2 * (((b0 << 28) | (b1 << 24) | (b2 << 13)))) & M32)) & M32
    for b0 in (0, 1)
    for b1 in (0, 1)
    for b2 in (0, 1)
)


# ---------------------------------------------------------------------------
# Zero-dependency exact GF(2) carry-path counter for #{w : ds_k(w, d) == c}
# ---------------------------------------------------------------------------
class _Sigma:
    def __init__(self, a: int, b: int, c: int):
        self.a, self.b, self.c = a, b, c
        self.taps = []
        for i in range(32):
            m = (1 << ((i + a) & 31)) ^ (1 << ((i + b) & 31))
            if i + c < 32:
                m ^= 1 << (i + c)
            self.taps.append(m)

    def __call__(self, x: int) -> int:
        return _rotr(x, self.a) ^ _rotr(x, self.b) ^ ((x & M32) >> self.c)


_SIGS32 = {0: _Sigma(7, 18, 3), 1: _Sigma(17, 19, 10)}
_HALF31 = (1 << 31) - 1


def exact_ds_count(d: int, conds: Sequence[Tuple[int, int]]) -> int:
    """Exact count of w in [0, 2^32) satisfying ds_k(w, d) == c (mod 2^32) for all (k, c)."""
    d &= M32
    stack = [(0, 0, 0, 0, 0)]
    total = 0
    while stack:
        i, c, x, fm, fv = stack.pop()
        if i == 32:
            eqs: List[Tuple[int, int]] = []
            ok = True
            for k, target in conds:
                sg = _SIGS32[k]
                y = sg(x)
                r = (y - (target & M32)) & M32
                if r & 1:
                    ok = False
                    break
                q = r >> 1
                if q & ~y & _HALF31:
                    ok = False
                    break
                yy = y & _HALF31
                while yy:
                    lsb = yy & -yy
                    bi = lsb.bit_length() - 1
                    eqs.append((sg.taps[bi], (q >> bi) & 1))
                    yy ^= lsb
            if not ok:
                continue
            piv: Dict[int, Tuple[int, int]] = {}
            consistent = True
            for m, rhs in eqs:
                rhs ^= (m & fv).bit_count() & 1
                m &= ~fm
                while m:
                    lead = m.bit_length() - 1
                    pm_pr = piv.get(lead)
                    if pm_pr is not None:
                        m ^= pm_pr[0]
                        rhs ^= pm_pr[1]
                    else:
                        piv[lead] = (m, rhs)
                        break
                else:
                    if rhs:
                        consistent = False
                        break
            if consistent:
                free = 32 - fm.bit_count()
                total += 1 << (free - len(piv))
            continue
        di = (d >> i) & 1
        if c == di:
            stack.append((i + 1, c, x, fm, fv))
        elif i == 31:
            stack.append((i + 1, c, x | (1 << 31), fm, fv))
        else:
            nx = x | (1 << i)
            nfm = fm | (1 << i)
            stack.append((i + 1, 0, nx, nfm, fv))
            stack.append((i + 1, 1, nx, nfm, fv | (1 << i)))
    return total


def in_all3072_d14(d14: int) -> bool:
    """Exact membership in the ALL_3072 GF(2) coset family."""
    m = (T29_XOR_B31 - (d14 & M32)) & M32
    if m & ~MASK_2X14:
        return False
    u = m >> 1
    p0, p1, p2, p3, p4, p5, p6, p7, p8 = [((u >> a) & 1) ^ ((u >> b) & 1) for a, b in ALL3072_PAIRS]
    return bool(
        ((not p2) or (not p0))
        and ((not p2) or (not p3) or p4)
        and ((not p2) or p3 or (not p4))
        and ((not p2) or p5)
        and ((not p2) or p6)
        and ((not p2) or (not p3) or p7)
        and ((not p2) or p3 or (not p7))
        and (p2 or p1)
        and (p2 or (not p3))
        and (p2 or (not p4) or (not p0))
        and (p2 or (not p4) or p5)
        and (p2 or p4 or p7)
        and (p2 or p4 or p8)
    )


def in_best21_128_d14(d14: int, d14_meta: Optional[dict] = None) -> bool:
    """Exact membership in the BEST21_128 GF(2) affine subspace."""
    m = (T29_XOR_B31 - (d14 & M32)) & M32
    if m & ~MASK_2X14:
        return False
    u = m >> 1
    fixed_bits = (d14_meta or {}).get("fixed_u14_bits") or {"11": 0, "12": 0, "13": 0, "14": 1}
    xor_pairs = (d14_meta or {}).get("xor_u14_pairs") or [[1, 2, 0], [5, 6, 1], [9, 10, 1], [16, 18, 1], [26, 28, 0]]
    for bit_s, val in fixed_bits.items():
        if ((u >> int(bit_s)) & 1) != (int(val) & 1):
            return False
    for a, b, rhs in xor_pairs:
        if (((u >> int(a)) & 1) ^ ((u >> int(b)) & 1)) != (int(rhs) & 1):
            return False
    return True


def compute_g_honest_exact(f6_cnt: int, s25_cnt: int) -> Tuple[float, float]:
    """Return (g_honest_legacy, g_honest_v3_ov40) from exact realized (F_6, S_25)."""
    if not isinstance(f6_cnt, int) or isinstance(f6_cnt, bool) or f6_cnt <= 0:
        raise ValueError(f"Invalid F_6(d14) count: {f6_cnt!r} (must be positive int)")
    if not isinstance(s25_cnt, int) or isinstance(s25_cnt, bool) or s25_cnt <= 0:
        raise ValueError(f"Invalid S_25 count: {s25_cnt!r} (must be positive int)")
    g_leg = C_LEGACY - math.log2(float(f6_cnt)) - math.log2(float(s25_cnt))
    if not math.isfinite(g_leg):
        raise ValueError(f"Non-finite g_honest computed from f6={f6_cnt}, s25={s25_cnt}")
    return g_leg, g_leg + OV40_BITS


def _allowed_multid6_pairs(side: dict, fb: Optional[dict] = None) -> Optional[Set[Tuple[int, int]]]:
    """Build exact allowed (d6, d15) twin pairs when sidecar enables multi-d6 / d6_set."""
    d6_set_raw = side.get("d6_set")
    d15_set_raw = side.get("d15_set")
    has_multid6 = bool(side.get("multid6")) or (d6_set_raw is not None) or (d15_set_raw is not None)
    if not has_multid6 and not (isinstance(fb, dict) and ("d6" in fb or "d15" in fb)):
        return None
    pairs: Set[Tuple[int, int]] = set()
    if d6_set_raw is not None:
        _require(isinstance(d6_set_raw, list) and len(d6_set_raw) >= 1, "sidecar d6_set empty/invalid")
        d6_vals = [_parse_hex_or_int(x) for x in d6_set_raw]
        if d15_set_raw is not None:
            _require(isinstance(d15_set_raw, list) and len(d15_set_raw) == len(d6_vals), "sidecar d6_set/d15_set size mismatch")
            d15_vals = [_parse_hex_or_int(x) for x in d15_set_raw]
            for d6v, d15v in zip(d6_vals, d15_vals):
                _require(((d6v + d15v) & M32) == 0, f"sidecar d6_set/d15_set pair fails d6+d15==0: 0x{d6v:08x}, 0x{d15v:08x}")
                pairs.add((d6v, d15v))
        else:
            for d6v in d6_vals:
                pairs.add((d6v, (-d6v) & M32))
    elif d15_set_raw is not None:
        _require(isinstance(d15_set_raw, list) and len(d15_set_raw) >= 1, "sidecar d15_set empty/invalid")
        for d15v in d15_set_raw:
            d15i = _parse_hex_or_int(d15v)
            pairs.add(((-d15i) & M32, d15i))
    elif bool(side.get("multid6")):
        base_raw = side.get("nominal_d6")
        if base_raw is None and isinstance(fb, dict):
            base_raw = fb.get("d6")
        if base_raw is None:
            base_raw = (side.get("fixed_dW") or {}).get("6") or side.get("d6")
        _require(base_raw is not None, "multid6 sidecar missing d6_set and nominal_d6")
        base_d6 = _parse_hex_or_int(base_raw)
        for cand in (base_d6, (base_d6 ^ 0x80000000) & M32):
            pairs.add((cand, (-cand) & M32))
    elif isinstance(fb, dict) and fb.get("d6") is not None:
        d6i = _parse_hex_or_int(fb["d6"])
        d15i = _parse_hex_or_int(fb["d15"]) if fb.get("d15") is not None else ((-d6i) & M32)
        _require(((d6i + d15i) & M32) == 0, f"fiber d6+d15 != 0: 0x{d6i:08x}, 0x{d15i:08x}")
        pairs.add((d6i, d15i))
    return pairs


def evaluate_g_honest_and_tier(
    *,
    d6: int,
    d15: int,
    d14: int,
    dk: int,
    t_k: int,
    fb: dict,
    side: dict,
    w16L: Optional[int] = None,
    g_honest_max: float = G_HONEST_MAX_DEFAULT,
    tier1_max: float = TIER1_MAX_DEFAULT,
) -> dict:
    """Recompute exact realized F_6(d6, d14), S_15(t30), S_25(t_k), g_honest, and tier verdict.

    NEVER trusts nominal-d14/nominal-d6 sidecar g_honest blindly (supports multi-d6).
    """
    if not isinstance(fb, dict):
        raise ValueError("selected fiber missing or invalid")
    if "g_honest" not in fb or fb["g_honest"] is None or isinstance(fb["g_honest"], bool):
        raise ValueError("selected fiber missing required g_honest key")
    try:
        side_g = float(fb["g_honest"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"selected fiber corrupt g_honest={fb['g_honest']!r}") from exc
    if not math.isfinite(side_g) or side_g <= 0.0:
        raise ValueError(f"selected fiber non-finite/non-positive g_honest={side_g!r}")

    if "s25_cnt" not in fb or fb["s25_cnt"] is None or isinstance(fb["s25_cnt"], bool):
        raise ValueError("selected fiber missing required s25_cnt key")
    try:
        side_s25 = int(fb["s25_cnt"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"selected fiber corrupt s25_cnt={fb['s25_cnt']!r}") from exc
    if side_s25 <= 0:
        raise ValueError(f"selected fiber non-positive s25_cnt={side_s25}")

    d6 &= M32
    d15 &= M32
    d14 &= M32
    dk &= M32
    _require(d15 == ((-d6) & M32), f"d15=0x{d15:08x} != (-d6)=0x{(-d6) & M32:08x} (REJECT)")

    # Enforce multi-d6 / symbolic-d6 constraints when active
    allowed_d6_d15 = _allowed_multid6_pairs(side, fb)
    if allowed_d6_d15 is not None:
        _require(
            (d6, d15) in allowed_d6_d15,
            f"(d6=0x{d6:08x}, d15=0x{d15:08x}) not in allowed multi-d6 pairs {sorted((hex(a), hex(b)) for a, b in allowed_d6_d15)} (REJECT)",
        )
    if fb.get("d6") is not None:
        fb_d6 = _parse_hex_or_int(fb["d6"])
        _require(d6 == fb_d6, f"d6=0x{d6:08x} != selected fiber d6=0x{fb_d6:08x} (REJECT)")
    if fb.get("d15") is not None:
        fb_d15 = _parse_hex_or_int(fb["d15"])
        _require(d15 == fb_d15, f"d15=0x{d15:08x} != selected fiber d15=0x{fb_d15:08x} (REJECT)")
    if w16L is not None:
        w16L &= M32
        _require(
            ((w16L >> 16) & 1) == ((d6 >> 31) & 1),
            f"W[16][16]={(w16L >> 16) & 1} != d6[31]={(d6 >> 31) & 1} for W[16]^L=0x{w16L:08x}, d6=0x{d6:08x} (REJECT)",
        )
        ds0_16 = (_s0((w16L + dk) & M32) - _s0(w16L)) & M32
        _require(
            ((ds0_16 + d15) & M32) == 0,
            f"t=31 failed: ds0(w16L=0x{w16L:08x}, dk=0x{dk:08x}) + d15=0x{d15:08x} != 0 (REJECT)",
        )
        if fb.get("w16_b16") is not None:
            _require(
                ((w16L >> 16) & 1) == (int(fb["w16_b16"]) & 1),
                f"W[16][16]={(w16L >> 16) & 1} != fiber w16_b16={int(fb['w16_b16']) & 1} (REJECT)",
            )

    nd14 = (-d14) & M32
    f6_real = exact_ds_count(d6, [(0, nd14)])
    _require(f6_real > 0, f"F_6(d6=0x{d6:08x}, d14=0x{d14:08x}) == 0 (REJECT)")

    s15_t30_real = exact_ds_count(d15, [(0, nd14)])
    _require(s15_t30_real > 0, f"S_15_t30(d15=0x{d15:08x}, d14=0x{d14:08x}) == 0 (REJECT)")

    s25_real = exact_ds_count((-dk) & M32, [(1, t_k & M32)])
    _require(s25_real > 0, f"S_25(-dk, t_k=0x{t_k:08x}) == 0 (REJECT)")
    _require(
        s25_real == side_s25,
        f"sidecar s25_cnt mismatch: sidecar={side_s25} != exact={s25_real} for t_k=0x{t_k:08x}",
    )

    # Check d14_mode constraints
    d14_mode = side.get("d14_mode")
    if d14_mode == "all3072":
        _require(in_all3072_d14(d14), f"dW[14]=0x{d14:08x} outside ALL_3072 coset family (REJECT)")
        _require(f6_real >= 16384, f"ALL_3072 dW[14]=0x{d14:08x} has F_6={f6_real} < 16384 (REJECT)")
    elif d14_mode == "best21_128":
        _require(in_best21_128_d14(d14, side.get("d14_meta")), f"dW[14]=0x{d14:08x} outside BEST21_128 affine subspace (REJECT)")
        _require(f6_real >= 21344, f"BEST21_128 dW[14]=0x{d14:08x} has F_6={f6_real} < 21344 (REJECT)")
    elif d14_mode not in (None, "", "pinned"):
        raise ValueError(f"Unsupported sidecar d14_mode={d14_mode!r} (fail-closed)")
    else:
        exp_d14_raw = (side.get("fixed_dW") or {}).get("14") or side.get("nominal_d14")
        if exp_d14_raw is not None:
            exp_d14 = _parse_hex_or_int(exp_d14_raw)
            _require(d14 == exp_d14, f"pinned dW[14]=0x{d14:08x} != expected 0x{exp_d14:08x} (REJECT)")

    # Cross-check sidecar nominal g_honest against exact formula (catches corrupt sidecar g!).
    # Note: multi-d6 sidecars compute nominal fiber g_honest using side["nominal_d6"],
    # while realized g_honest ALWAYS uses the actual realized (d6_got, d14_got)!
    d6_for_nom = _parse_hex_or_int(side["nominal_d6"]) if side.get("nominal_d6") is not None else d6
    f6_nom_exp: Optional[int] = None
    if side.get("f6_cnt_nominal") is not None:
        f6_nom_exp = int(side["f6_cnt_nominal"])
    elif side.get("f6_nominal") is not None:
        f6_nom_exp = int(side["f6_nominal"])
    elif isinstance(side.get("d14_f6_s15_stats"), dict) and side["d14_f6_s15_stats"].get("nominal_f6") is not None:
        f6_nom_exp = int(side["d14_f6_s15_stats"]["nominal_f6"])
    elif side.get("nominal_d14") is not None:
        nom_d14 = _parse_hex_or_int(side["nominal_d14"])
        f6_nom_exp = exact_ds_count(d6_for_nom, [(0, (-nom_d14) & M32)])
    elif not side.get("free_d14"):
        f6_nom_exp = f6_real

    if f6_nom_exp is not None:
        if f6_nom_exp <= 0:
            raise ValueError(f"corrupt sidecar nominal F_6={f6_nom_exp}")
        g_nom_exact, _ = compute_g_honest_exact(f6_nom_exp, s25_real)
        _require(
            abs(side_g - g_nom_exact) <= 1e-3,
            f"sidecar nominal g_honest={side_g:.6f} disagrees with exact formula {g_nom_exact:.6f} "
            f"(f6_nom={f6_nom_exp}, s25={s25_real}, d6_nom=0x{d6_for_nom:08x})",
        )

    g_real, g_ov40 = compute_g_honest_exact(f6_real, s25_real)
    _require(
        g_real <= g_honest_max,
        f"realized g_honest={g_real:.6f} exceeds limit {g_honest_max:.6f} "
        f"(F_6={f6_real}, S_25={s25_real}, d6=0x{d6:08x}, d14=0x{d14:08x}, sidecar_g={side_g:.6f}) (REJECT)",
    )

    verdict_tier = "TIER1_SUB126P5" if g_real <= tier1_max else "TIER2_SUB127_WORLD_RECORD"
    return {
        "f6_realized": f6_real,
        "f6_nominal": f6_nom_exp,
        "s15_t30_realized": s15_t30_real,
        "s25_realized": s25_real,
        "d6_realized": f"0x{d6:08x}",
        "d15_realized": f"0x{d15:08x}",
        "d6_b31": (d6 >> 31) & 1,
        "g_honest": round(g_real, 6),
        "g_honest_realized": round(g_real, 6),
        "g_honest_v3_ov40": round(g_ov40, 6),
        "sidecar_g_honest_nominal": round(side_g, 6),
        "delta_g_realized_vs_nominal": round(g_real - side_g, 6),
        "margin_vs_live_num1_127p4957": round(LIVE_NUM1_G - g_real, 6),
        "margin_vs_live_num1_v3_ov40": round(LIVE_NUM1_G - g_ov40, 6),
        "verdict_tier": verdict_tier,
        "d14_mode": d14_mode or "pinned",
        "g_honest_max": g_honest_max,
        "tier1_max": tier1_max,
    }


def verify_schedule_closure_exact(
    fullL: List[int],
    fullR: List[int],
    dk: int,
    *,
    tk_exp: Optional[int] = None,
    tgt_exp: Optional[int] = None,
    d11_exp: Optional[int] = None,
    d12_exp: Optional[int] = None,
) -> dict:
    """Verify exact 20/20 schedule closure including t=18,19,26,27,28,29,30,31, F_4, and d6[31]==W[16][16]."""
    _require(len(fullL) == 40 and len(fullR) == 40, f"expected 40-word schedules, got {len(fullL)}/{len(fullR)}")
    _require(_expand40(fullL[:16]) == fullL and _expand40(fullR[:16]) == fullR, "FIPS expand40 mismatch")

    dW = [(fullR[t] - fullL[t]) & M32 for t in range(40)]
    nz = [t for t in range(16, 40) if t not in (16, 25) and fullL[t] != fullR[t]]
    d16_ok = dW[16] == (dk & M32)
    d25_ok = dW[25] == ((-dk) & M32)
    f4_w4_ok = dW[4] == 0x80000000
    f4_d12_ok = dW[12] in F4_VALID_D12_SET
    d13_ok = dW[13] == 0x80000000
    d15_d6_ok = dW[15] == ((-dW[6]) & M32)
    w16_b16_d6_b31_ok = ((fullL[16] >> 16) & 1) == ((dW[6] >> 31) & 1)

    t18_ok = (((_s1(fullR[16]) - _s1(fullL[16])) + dW[11]) & M32) == 0
    t19_ok = (((_s1(fullR[17]) - _s1(fullL[17])) + dW[12] + (_s0(fullR[4]) - _s0(fullL[4])) + dW[3]) & M32) == 0
    t26_ok = (((_s0(fullR[11]) - _s0(fullL[11])) + dW[10]) & M32) == 0
    tk_got = (_s1(fullR[25]) - _s1(fullL[25])) & M32
    tgt_got = (_s0(fullR[12]) - _s0(fullL[12])) & M32
    t27_ok = ((tk_got + dW[11] + tgt_got) & M32) == 0
    t28_ok = (((_s1(fullR[26]) - _s1(fullL[26])) + dW[21] + (_s0(fullR[13]) - _s0(fullL[13])) + dW[12]) & M32) == 0
    t29_eq_ok = (((_s1(fullR[27]) - _s1(fullL[27])) + dW[22] + (_s0(fullR[14]) - _s0(fullL[14])) + dW[13]) & M32) == 0
    t29_ds0_ok = ((_s0(fullR[14]) - _s0(fullL[14])) & M32) == 0x80000000
    t29_xor_ok = (fullL[14] ^ fullR[14]) == T29_XOR_B31
    t29_ok = t29_eq_ok and t29_ds0_ok and t29_xor_ok
    t30_ok = (((_s1(fullR[28]) - _s1(fullL[28])) + dW[23] + (_s0(fullR[15]) - _s0(fullL[15])) + dW[14]) & M32) == 0
    t31_ok = (((_s0(fullR[16]) - _s0(fullL[16])) + dW[15]) & M32) == 0

    d11_match = True if d11_exp is None else (dW[11] == (d11_exp & M32))
    d12_match = True if d12_exp is None else (dW[12] == (d12_exp & M32))
    tk_match = True if tk_exp is None else (tk_got == (tk_exp & M32))
    tgt_match = True if tgt_exp is None else (tgt_got == (tgt_exp & M32))
    t27_sum_ok = True if (tk_exp is None or tgt_exp is None) else ((((tk_exp & M32) + dW[11] + (tgt_exp & M32)) & M32) == 0)

    all_ok = (
        len(nz) == 0 and d16_ok and d25_ok and f4_w4_ok and f4_d12_ok and d13_ok
        and d15_d6_ok and w16_b16_d6_b31_ok
        and t18_ok and t19_ok and t26_ok and t27_ok and t28_ok and t29_ok and t30_ok and t31_ok
        and d11_match and d12_match and tk_match and tgt_match and t27_sum_ok
    )
    return {
        "nz_eqs_after_16": nz,
        "d16_ok": d16_ok,
        "d25_ok": d25_ok,
        "f4_w4_ok": f4_w4_ok,
        "f4_d12_ok": f4_d12_ok,
        "d13_ok": d13_ok,
        "d15_d6_ok": d15_d6_ok,
        "w16_b16_d6_b31_ok": w16_b16_d6_b31_ok,
        "t18_ok": t18_ok,
        "t19_ok": t19_ok,
        "t26_ok": t26_ok,
        "t27_ok": t27_ok,
        "t28_ok": t28_ok,
        "t29_ok": t29_ok,
        "t30_ok": t30_ok,
        "t31_ok": t31_ok,
        "d11_match": d11_match,
        "d12_match": d12_match,
        "tk_match": tk_match,
        "tgt_match": tgt_match,
        "t27_sum_ok": t27_sum_ok,
        "tk_got": tk_got,
        "tgt_got": tgt_got,
        "all_20_zero": all_ok,
    }


class _BuiltinFV:
    IV = _FIPS_IV
    K = _FIPS_K
    XE5_GUARD = XE5_GUARD_CONST
    s0 = staticmethod(_s0)
    s1 = staticmethod(_s1)
    S0 = staticmethod(_S0)
    S1 = staticmethod(_S1)
    Ch = staticmethod(_Ch)
    Maj = staticmethod(_Maj)
    expand40 = staticmethod(_expand40)
    compress40 = staticmethod(_compress40)
    step_fwd = staticmethod(_step_fwd)
    rewind_4 = staticmethod(_rewind_4)
    rewind_w0_3 = staticmethod(_rewind_w0_3)

    @staticmethod
    def parse_model_text(txt: str) -> Dict[int, int]:
        return parse_model_text(txt)

    @staticmethod
    def _decode_any_word(mdl: Dict[int, int], spec) -> int:
        return _decode_any_word(mdl, spec)

    @staticmethod
    def _wp_to_w(wp: int, t: int) -> int:
        return (wp - _FIPS_K[t] + _FIPS_K[t - 4]) & M32


def _parse_hex_or_int(val) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Expected hex/int, got {val!r}")
    if isinstance(val, int):
        return val & M32
    return int(str(val), 0) & M32


def parse_model_text(txt: str) -> Dict[int, int]:
    mdl: Dict[int, int] = {}
    for ln in txt.splitlines():
        if ln.startswith("v "):
            for tok in ln.split()[1:]:
                z = int(tok)
                if z:
                    mdl[abs(z)] = 1 if z > 0 else 0
    return mdl


def _decode_any_word(mdl: Dict[int, int], spec) -> int:
    if isinstance(spec, int):
        return sum((1 << j) for j in range(32) if mdl.get(spec + j, 0))
    val = 0
    for j, lit in enumerate(spec):
        if lit == -5:
            b = 1
        elif lit == -1:
            b = 0
        elif lit > 0:
            b = mdl.get(lit, 0)
        else:
            b = 1 - mdl.get(-lit, 0)
        if b:
            val |= (1 << j)
    return val


def load_fleet_fv(fleet_fv_path: Optional[Path] = None):
    """Load unmodified sibling fips_verify_r40.py by relative path, else built-in."""
    cand = Path(fleet_fv_path) if fleet_fv_path is not None else (Path(__file__).resolve().parent / "fips_verify_r40.py")
    if cand.exists():
        raw = cand.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        _require(
            sha.startswith(EXPECTED_FLEET_FV_PREFIX),
            f"fips_verify_r40.py SHA-256 prefix mismatch: {sha[:16]} != {EXPECTED_FLEET_FV_PREFIX}",
        )
        spec = importlib.util.spec_from_file_location("_shaman_fips_fv", str(cand))
        _require(spec is not None and spec.loader is not None, f"Failed to create module spec for {cand}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _require(
            mod.K == _FIPS_K and mod.IV == _FIPS_IV and mod.XE5_GUARD == XE5_GUARD_CONST,
            f"fips_verify_r40.py constants mismatch (sha={sha})",
        )
        return mod, sha, str(cand)
    if fleet_fv_path is not None:
        raise FileNotFoundError(f"Explicit fleet_fv_path not found: {cand}")
    return _BuiltinFV, "builtin_fips_180_4", "builtin"


def validate_sidecar_schema(side: dict) -> None:
    """Fail-closed validation of essential sidecar structure before dispatch."""
    if not isinstance(side, dict):
        raise ValueError("sidecar root must be a JSON object")
    for req in ("rounds", "names", "dk", "xA4", "mm"):
        if req not in side or side[req] is None:
            raise ValueError(f"sidecar missing required key: {req!r}")
    if not isinstance(side["names"], dict):
        raise ValueError("sidecar 'names' must be an object")
    rounds = int(side["rounds"])
    if rounds not in (12, 14):
        raise ValueError(f"sidecar unsupported rounds={rounds}")
    if rounds == 14:
        for req_n in ("DEL_sym_f",):
            if req_n not in side["names"]:
                raise ValueError(f"sidecar names missing {req_n!r}")
        for k in range(18):
            for tag in (f"A_{k}_f", f"E_{k}_f", f"A_{k}_g", f"E_{k}_g"):
                if tag not in side["names"]:
                    raise ValueError(f"sidecar names missing {tag!r}")
        for tp in range(14):
            for tag in (f"W_{tp}_f", f"W_{tp}_g"):
                if tag not in side["names"]:
                    raise ValueError(f"sidecar names missing {tag!r}")
    if side.get("multifiber_t27"):
        for req_mf in ("sel27_vars", "oh27_vars", "fibers_t27"):
            if not side.get(req_mf):
                raise ValueError(f"multifiber_t27 sidecar missing/empty {req_mf!r}")


def detect_sidecar_mode(side: dict) -> str:
    """Auto-detect CNF/sidecar mode cleanly with zero false fallthrough."""
    if int(side.get("rounds", 12)) != 14:
        return "legacy_r12"
    fibs = side.get("fibers_t27") or []
    mode_s = str(side.get("mode", "")).lower()
    is_multihub = (
        bool(side.get("affine5d_32hub"))
        or bool(side.get("affine7d_128hub"))
        or bool(side.get("affine_equations"))
        or bool(side.get("affine_8d_w16_parity_eqs"))
        or bool(side.get("multid6"))
        or bool(side.get("hubs_32"))
        or bool(side.get("hubs"))
        or int(side.get("n_hubs", 1) or 1) > 1
        or ("affine" in mode_s)
        or ("multid6" in mode_s)
        or ("w16L_const" not in side)
        or any(isinstance(fb, dict) and ("w16L" in fb) for fb in fibs)
    )
    if is_multihub:
        return "mode_c_affine_multihub"
    is_free_d = (
        bool(side.get("free_d8_d9_d10"))
        or bool(side.get("free_d14"))
        or bool(side.get("unpinned_dW"))
        or ("free_d8_d9_d10" in mode_s)
        or ("free_d14" in mode_s)
    )
    if is_free_d:
        return "mode_b_free_d8_d9_d10"
    return "mode_a_pinned"


def decode_sel27_strict(side: dict, mdl: Dict[int, int]) -> Tuple[int, dict]:
    """Strict t=27 selector/one-hot (+ optional hub_oh) consistency & fiber bounds check.

    Supports arbitrary K=128 (7 bits), K=256 (8 bits), K=512 (9 bits), or any 2^m width.
    """
    sel = [int(v) for v in side["sel27_vars"]]
    oh = [int(v) for v in side["oh27_vars"]]
    _require(len(sel) >= 1, "sel27_vars empty")
    _require(len(oh) == (1 << len(sel)), f"sel27/oh27 size mismatch: 2^{len(sel)} != {len(oh)}")
    k_bits = sum((1 << j) for j, v in enumerate(sel) if mdl.get(v, 0))
    k_oh = [k for k, v in enumerate(oh) if mdl.get(v, 0)]
    _require(k_oh == [k_bits], f"sel27/oh27 inconsistent: bits={k_bits} onehot={k_oh}")
    fibs = side["fibers_t27"]
    _require(0 <= k_bits < len(fibs), f"sel27 index out of range: {k_bits} vs {len(fibs)}")
    fb = fibs[k_bits]
    _require(isinstance(fb, dict), f"fiber[{k_bits}] is not an object")
    if side.get("hub_oh_vars"):
        hub_oh = [int(v) for v in side["hub_oh_vars"]]
        h_oh = [h for h, v in enumerate(hub_oh) if mdl.get(v, 0)]
        _require("hub_idx" in fb and fb["hub_idx"] is not None, f"fiber[{k_bits}] missing hub_idx")
        _require(h_oh == [int(fb["hub_idx"])], f"hub_oh inconsistent: got={h_oh} exp={[int(fb['hub_idx'])]}")
    return k_bits, fb


def _build_allowed_hubs(side: dict) -> Set[Tuple[int, int]]:
    """Build exact allowed (w16L, d11) set from hubs_32, hubs, and/or fibers_t27."""
    allowed: Set[Tuple[int, int]] = set()
    for key in ("hubs_32", "hubs"):
        for h in side.get(key) or []:
            if isinstance(h, dict) and "w16L" in h and "d11" in h:
                allowed.add((_parse_hex_or_int(h["w16L"]), _parse_hex_or_int(h["d11"])))
    for fb in side.get("fibers_t27") or []:
        if isinstance(fb, dict) and "w16L" in fb and "d11" in fb:
            allowed.add((_parse_hex_or_int(fb["w16L"]), _parse_hex_or_int(fb["d11"])))
    return allowed


def _build_allowed_hub_d6_map(side: dict) -> Dict[Tuple[int, int], Set[Tuple[int, int]]]:
    """Map (w16L, d11) -> allowed (d6, d15) pairs when hubs or fibers specify d6/d15."""
    hmap: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
    for key in ("hubs_32", "hubs", "fibers_t27"):
        for entry in side.get(key) or []:
            if isinstance(entry, dict) and "w16L" in entry and "d11" in entry and "d6" in entry:
                w16v = _parse_hex_or_int(entry["w16L"])
                d11v = _parse_hex_or_int(entry["d11"])
                d6v = _parse_hex_or_int(entry["d6"])
                d15v = _parse_hex_or_int(entry["d15"]) if "d15" in entry else ((-d6v) & M32)
                hmap.setdefault((w16v, d11v), set()).add((d6v, d15v))
    return hmap


def _check_w16_parity_eqs(w16L_got: int, side: dict) -> None:
    """Enforce affine_equations (mask32) and affine_8d_w16_parity_eqs (mask_hex)."""
    for eq_key in ("affine_equations", "affine_8d_w16_parity_eqs"):
        for eq in side.get(eq_key) or []:
            m_raw = eq["mask32"] if "mask32" in eq else eq.get("mask_hex")
            mask32 = _parse_hex_or_int(m_raw)
            rhs = int(eq["rhs"]) & 1
            got_p = (w16L_got & mask32).bit_count() & 1
            _require(
                got_p == rhs,
                f"W[16]^L=0x{w16L_got:08x} violates {eq_key} mask=0x{mask32:08x} rhs={rhs} (got {got_p})",
            )


def _verify_r14_universal(
    side: dict,
    mdl: Dict[int, int],
    fv,
    fv_sha: str,
    verifier_mode: str,
    *,
    w25L_orig: Optional[int] = None,
    g_honest_max: float = G_HONEST_MAX_DEFAULT,
    tier1_max: float = TIER1_MAX_DEFAULT,
    require_full_20of20: bool = True,
) -> dict:
    _require(int(side["rounds"]) == 14, f"Expected rounds=14, got {side.get('rounds')}")
    _require(fv.K == _FIPS_K and fv.IV == _FIPS_IV, "Bad FIPS K/IV constants!")
    _require(fv.K[16] == 0xE49B69C1 and fv.K[12] == 0x72BE5D74, "Bad FIPS K[16]/K[12]!")

    names = side["names"]
    dk = _parse_hex_or_int(side["dk"])
    xA4 = _parse_hex_or_int(side["xA4"])
    mm = _parse_hex_or_int(side["mm"])
    is_mode_c = (verifier_mode == "mode_c_affine_multihub")
    is_free_d8910 = bool(side.get("free_d8_d9_d10")) or bool(side.get("unpinned_dW"))

    def dw(base: int) -> int:
        return sum((1 << j) for j in range(32) if mdl.get(base + j, 0))

    # 1. Decode S_4..S_18 states and W[4..17] (both rails) directly from SAT model
    AL = [dw(names[f"A_{k}_f"]) for k in range(18)]
    EL = [dw(names[f"E_{k}_f"]) for k in range(18)]
    AR = [dw(names[f"A_{k}_g"]) for k in range(18)]
    ER = [dw(names[f"E_{k}_g"]) for k in range(18)]
    s4L = [AL[3], AL[2], AL[1], AL[0], EL[3], EL[2], EL[1], EL[0]]
    s4R = [AR[3], AR[2], AR[1], AR[0], ER[3], ER[2], ER[1], ER[0]]
    _require(s4L == s4R, "S_4 entry diff != 0")

    s16L_exp = [AL[15], AL[14], AL[13], AL[12], EL[15], EL[14], EL[13], EL[12]]
    s16R_exp = [AR[15], AR[14], AR[13], AR[12], ER[15], ER[14], ER[13], ER[12]]
    s17L_exp = [AL[16], AL[15], AL[14], AL[13], EL[16], EL[15], EL[14], EL[13]]
    s17R_exp = [AR[16], AR[15], AR[14], AR[13], ER[16], ER[15], ER[14], ER[13]]
    s18L_exp = [AL[17], AL[16], AL[15], AL[14], EL[17], EL[16], EL[15], EL[14]]
    s18R_exp = [AR[17], AR[16], AR[15], AR[14], ER[17], ER[16], ER[15], ER[14]]

    wL4_17 = [fv._wp_to_w(dw(names[f"W_{tp}_f"]), tp + 4) for tp in range(14)]
    wR4_17 = [fv._wp_to_w(dw(names[f"W_{tp}_g"]), tp + 4) for tp in range(14)]

    # 2. Replay ALL 14 unmodified FIPS-180-4 compression rounds r=4..17 on both rails
    stL, stR = list(s4L), list(s4R)
    dA4_got = (AR[4] - AL[4]) & M32
    dE4_got = (ER[4] - EL[4]) & M32
    for t in range(4, 18):
        stL = fv.step_fwd(stL, wL4_17[t - 4], t)
        stR = fv.step_fwd(stR, wR4_17[t - 4], t)
        if t == 4:
            _require(stL[0] == AL[4] and stR[0] == AR[4] and stL[4] == EL[4] and stR[4] == ER[4], "FIPS S_5 mismatch")
            _require(
                dA4_got == 0x80000000 and dE4_got == 0x80000000,
                f"F_4 state diff failed: dA4=0x{dA4_got:08x} dE4=0x{dE4_got:08x} (expected 0x80000000)",
            )
        elif t == 15:
            _require(stL == s16L_exp and stR == s16R_exp, "FIPS S_16 mismatch")
        elif t == 16:
            _require(stL == s17L_exp and stR == s17R_exp, "FIPS S_17 mismatch")
        elif t == 17:
            _require(stL == s18L_exp and stR == s18R_exp, "FIPS S_18 mismatch")

    # 3. FULL S_18 exit difference check + NAF mask
    delta = fv._decode_any_word(mdl, names["DEL_sym_f"])
    dS18 = [(stR[i] - stL[i]) & M32 for i in range(8)]
    dS18_exp = [dk, 0, 0, delta, 0, 0, 0, (-delta) & M32]
    _require(
        dS18 == dS18_exp,
        f"dS_18 mismatch: {[hex(x) for x in dS18]} vs {[hex(x) for x in dS18_exp]}",
    )
    _require(((stL[1] ^ stL[2]) & xA4) == mm, "minmask (A_16 ^ A_15) & xA4 != mm")

    dA12 = (s16R_exp[3] - s16L_exp[3]) & M32
    dE12 = (s16R_exp[7] - s16L_exp[7]) & M32
    dA13 = (s16R_exp[2] - s16L_exp[2]) & M32
    dE13 = (s16R_exp[6] - s16L_exp[6]) & M32

    # 4. xE5 guard check
    s5L = fv.step_fwd(s4L, wL4_17[0], 4)
    s5R = fv.step_fwd(s4R, wR4_17[0], 4)
    s6L = fv.step_fwd(s5L, wL4_17[1], 5)
    s6R = fv.step_fwd(s5R, wR4_17[1], 5)
    xE5 = s6L[4] ^ s6R[4]
    enforce_xe5 = bool(side.get("xe5_guard", True))
    if enforce_xe5:
        _require(xE5 == fv.XE5_GUARD, f"xE_5 guard failed: {xE5:#x} != {fv.XE5_GUARD:#x}")

    # 5. Extract W[16], W[17], dW[4..17] directly from model
    w16L_got = wL4_17[12]
    w16R_got = wR4_17[12]
    d16_got = (w16R_got - w16L_got) & M32
    _require(d16_got == dk, f"dW[16]={d16_got:#x} != dk={dk:#x}")
    _require(wL4_17[13] == 0 and wR4_17[13] == 0, f"W[17] != 0: L={wL4_17[13]:#x} R={wR4_17[13]:#x}")

    dW_4_17 = {t: (wR4_17[t - 4] - wL4_17[t - 4]) & M32 for t in range(4, 18)}
    d11_got = dW_4_17[11]
    d14_got = dW_4_17[14]
    d6_got = dW_4_17[6]
    d15_got = dW_4_17[15]

    # Check fixed_dW AND top-level d4/d6/d13/d15
    unpinned_set = {int(t) for t in (side.get("unpinned_dW") or [])}
    if side.get("fixed_dW"):
        for k_str, v_hex in side["fixed_dW"].items():
            t_idx = int(k_str)
            _require(t_idx not in unpinned_set, f"sidecar conflict: t={t_idx} in both fixed_dW and unpinned_dW")
            dv_exp = _parse_hex_or_int(v_hex)
            _require(dW_4_17[t_idx] == dv_exp, f"fixed dW[{t_idx}]={dW_4_17[t_idx]:#x} != {dv_exp:#x}")
    for key, t_idx in (("d4", 4), ("d6", 6), ("d13", 13), ("d15", 15)):
        if side.get(key) is not None:
            dv_exp = _parse_hex_or_int(side[key])
            _require(dW_4_17[t_idx] == dv_exp, f"sidecar {key}=0x{dv_exp:08x} != model dW[{t_idx}]=0x{dW_4_17[t_idx]:08x}")

    # Strict multi-d6 / symbolic-d6 invariants: W[16][16] == d6[31], d15 == -d6, t=31!
    _require(
        d15_got == ((-d6_got) & M32),
        f"dW[15]=0x{d15_got:08x} != (-dW[6])=0x{(-d6_got) & M32:08x}",
    )
    _require(
        ((w16L_got >> 16) & 1) == ((d6_got >> 31) & 1),
        f"W[16][16]={(w16L_got >> 16) & 1} != d6[31]={(d6_got >> 31) & 1} (w16L=0x{w16L_got:08x}, d6=0x{d6_got:08x})",
    )
    _require(
        (((_s0(w16R_got) - _s0(w16L_got)) + d15_got) & M32) == 0,
        f"t=31 failed: ds0(w16L=0x{w16L_got:08x}, dk=0x{dk:08x}) + d15=0x{d15_got:08x} != 0",
    )

    # Verify W[16]^L / hub / affine subspace
    if not is_mode_c:
        w16L_const = _parse_hex_or_int(side["w16L_const"])
        _require(
            w16L_got == w16L_const and w16R_got == ((w16L_const + dk) & M32),
            f"W[16] mismatch: got L={w16L_got:#x} R={w16R_got:#x} exp L={w16L_const:#x}",
        )
    else:
        allowed_hubs = _build_allowed_hubs(side)
        _require(bool(allowed_hubs), "Mode C sidecar has empty hub table")
        _require(
            (w16L_got, d11_got) in allowed_hubs,
            f"Mode C (W[16]^L={w16L_got:#x}, dW[11]={d11_got:#x}) not in sidecar hub list ({len(allowed_hubs)} hubs)",
        )
        hub_d6_map = _build_allowed_hub_d6_map(side)
        if (w16L_got, d11_got) in hub_d6_map:
            _require(
                (d6_got, d15_got) in hub_d6_map[(w16L_got, d11_got)],
                f"Mode C hub (0x{w16L_got:08x}, 0x{d11_got:08x}) got wrong (d6=0x{d6_got:08x}, d15=0x{d15_got:08x})",
            )
        _check_w16_parity_eqs(w16L_got, side)

    # 6. Decode t=27 fiber (sel27/oh27 + optional hub_oh)
    k_sel: Optional[int] = None
    fb: Optional[dict] = None
    w25_sel: Optional[int] = None
    hub_idx: Optional[int] = None
    tk_exp: Optional[int] = None
    tgt_exp: Optional[int] = None
    all8_d12_free = (
        bool(side.get("all8_d12s_free"))
        or bool(side.get("all8_d12s"))
        or bool(side.get("free_d12"))
        or (side.get("exact_dw") is False and bool(side.get("multifiber_t27")))
    )
    d12_exp: Optional[int] = (
        None if all8_d12_free else (_parse_hex_or_int(side["d12"]) if side.get("d12") is not None else None)
    )

    if side.get("multifiber_t27"):
        k_sel, fb = decode_sel27_strict(side, mdl)
        w25_sel = _parse_hex_or_int(fb["w25_wit"])
        tk_exp = _parse_hex_or_int(fb["t_k"])
        tgt_exp = _parse_hex_or_int(fb["tgt_k"])
        if not all8_d12_free and fb.get("d12") is not None:
            d12_exp = _parse_hex_or_int(fb["d12"])
        if fb.get("d6") is not None:
            fb_d6 = _parse_hex_or_int(fb["d6"])
            _require(d6_got == fb_d6, f"dW[6]=0x{d6_got:08x} != selected fiber d6=0x{fb_d6:08x}")
        if fb.get("d15") is not None:
            fb_d15 = _parse_hex_or_int(fb["d15"])
            _require(d15_got == fb_d15, f"dW[15]=0x{d15_got:08x} != selected fiber d15=0x{fb_d15:08x}")
        if fb.get("w16_b16") is not None:
            _require(
                ((w16L_got >> 16) & 1) == (int(fb["w16_b16"]) & 1),
                f"W[16][16]={(w16L_got >> 16) & 1} != fiber w16_b16={int(fb['w16_b16']) & 1}",
            )
        if is_mode_c:
            fb_w16L = _parse_hex_or_int(fb["w16L"])
            fb_d11 = _parse_hex_or_int(fb["d11"])
            hub_idx = fb.get("hub_idx")
            _require(w16L_got == fb_w16L, f"W[16]^L={w16L_got:#x} != selected fiber hub w16L={fb_w16L:#x}")
            _require(d11_got == fb_d11, f"dW[11]={d11_got:#x} != selected fiber hub d11={fb_d11:#x}")
            _require(((tk_exp + fb_d11 + tgt_exp) & M32) == 0, "selected fiber t_k + d11 + tgt_k != 0")
        elif side.get("d11") is not None:
            d11_side = _parse_hex_or_int(side["d11"])
            _require(d11_got == d11_side, f"dW[11]={d11_got:#x} != side d11={d11_side:#x}")
            _require(((tk_exp + d11_side + tgt_exp) & M32) == 0, "selected fiber t_k + d11 + tgt_k != 0")
    elif w25L_orig is not None:
        w25_sel = w25L_orig & M32
    elif side.get("w25L_orig") is not None:
        w25_sel = _parse_hex_or_int(side["w25L_orig"])

    if w25L_orig is not None:
        w25_sel = w25L_orig & M32

    _require(w25_sel is not None, "Missing w25_sel (no multifiber_t27 and no w25L_orig)")

    # 7. Rewind W[0..3] & verify FULL 40-round schedule closure (t=16..39, incl. t=18,19,26..31 & F_4!)
    w03 = fv.rewind_w0_3(wL4_17[:13], 0, w25_sel)
    fullL = fv.expand40(w03 + wL4_17[:12])
    fullR = fv.expand40(w03 + wR4_17[:12])
    d11_for_sched = (
        d11_got
        if not side.get("multifiber_t27")
        else (
            _parse_hex_or_int(fb["d11"])
            if (fb and "d11" in fb)
            else (_parse_hex_or_int(side["d11"]) if side.get("d11") is not None else None)
        )
    )
    sched = verify_schedule_closure_exact(
        fullL, fullR, dk,
        tk_exp=tk_exp, tgt_exp=tgt_exp,
        d11_exp=d11_for_sched,
        d12_exp=d12_exp,
    )
    if require_full_20of20:
        _require(not sched["nz_eqs_after_16"], f"20/20 FAIL: nonzero dW at {sched['nz_eqs_after_16']}")
        for eq_flag in (
            "d16_ok", "d25_ok", "f4_w4_ok", "f4_d12_ok", "d13_ok", "d15_d6_ok", "w16_b16_d6_b31_ok",
            "t18_ok", "t19_ok", "t26_ok", "t27_ok", "t28_ok", "t29_ok", "t30_ok", "t31_ok",
            "d11_match", "d12_match", "tk_match", "tgt_match", "t27_sum_ok",
        ):
            _require(bool(sched[eq_flag]), f"20/20 FAIL: {eq_flag}=False")

    # 8. Exact realized F_6(d6_got, d14), S_15(t30), S_25(t_k), g_honest, and tier verdict
    g_info: Optional[dict] = None
    if side.get("multifiber_t27"):
        _require(fb is not None and tk_exp is not None, "multifiber_t27 fiber/tk missing")
        g_info = evaluate_g_honest_and_tier(
            d6=d6_got,
            d15=d15_got,
            d14=d14_got,
            dk=dk,
            t_k=tk_exp,
            fb=fb,
            side=side,
            w16L=w16L_got,
            g_honest_max=g_honest_max,
            tier1_max=tier1_max,
        )

    # 9. True cv1 = rewind_4(s4L, fullL[:4]) and unmodified 40-round compression!
    cv1 = fv.rewind_4(s4L, fullL[:4])
    outL = fv.compress40(cv1, fullL[:16])
    outR = fv.compress40(cv1, fullR[:16])
    full_collision_ok = (fullL[:16] != fullR[:16] and outL == outR)
    if require_full_20of20:
        _require(
            full_collision_ok,
            f"FULL 40R collision mismatch: dH_nonzero={[i for i in range(8) if outL[i] != outR[i]]}",
        )

    dW_0_15 = {str(t): f"0x{((fullR[t] - fullL[t]) & M32):08x}" for t in range(16)}
    return {
        "mode": "r14_s18_universal",
        "verifier_mode": verifier_mode,
        "sidecar_mode": side.get("mode"),
        "fleet_fv_sha256": fv_sha,
        "rounds": 14,
        "fips_s18_exact": True,
        "s4_eq": True,
        "dA4": f"0x{dA4_got:08x}",
        "dE4": f"0x{dE4_got:08x}",
        "f4_ok": bool(sched["f4_w4_ok"] and sched["f4_d12_ok"] and dA4_got == 0x80000000),
        "xE5": f"0x{xE5:08x}",
        "xE5_ok": (xE5 == fv.XE5_GUARD),
        "xE5_enforced": enforce_xe5,
        "dk": f"0x{dk:08x}",
        "delta": f"0x{delta:08x}",
        "dS18": [f"0x{x:08x}" for x in dS18],
        "dS18_exact_fips": True,
        "dA12": f"0x{dA12:08x}",
        "dE12": f"0x{dE12:08x}",
        "dA13": f"0x{dA13:08x}",
        "dE13": f"0x{dE13:08x}",
        "n_12_13_nonzero": sum(1 for x in (dA12, dE12, dA13, dE13) if x != 0),
        "w14L": f"0x{fullL[14]:08x}",
        "w16L": f"0x{w16L_got:08x}",
        "w16_b16": (w16L_got >> 16) & 1,
        "d6": f"0x{d6_got:08x}",
        "d8": f"0x{dW_4_17[8]:08x}",
        "d9": f"0x{dW_4_17[9]:08x}",
        "d10": f"0x{dW_4_17[10]:08x}",
        "d11": f"0x{d11_got:08x}",
        "d12": f"0x{dW_4_17[12]:08x}",
        "d14": f"0x{d14_got:08x}",
        "d15": f"0x{d15_got:08x}",
        "dW_0_15": dW_0_15,
        "dW_4_17": {str(t): f"0x{v:08x}" for t, v in dW_4_17.items()},
        "free_d8_d9_d10": is_free_d8910,
        "free_d14": bool(side.get("free_d14")),
        "multid6": bool(side.get("multid6")),
        "affine_multihub": is_mode_c,
        "hub_idx": hub_idx,
        "k_sel": k_sel,
        "w25_pinned": True,
        "w25_sel": f"0x{w25_sel:08x}",
        "t_k": f"0x{tk_exp:08x}" if tk_exp is not None else None,
        "tgt_k": f"0x{tgt_exp:08x}" if tgt_exp is not None else None,
        "nz_eqs_after_16": sched["nz_eqs_after_16"],
        "t18_ok": sched["t18_ok"],
        "t19_ok": sched["t19_ok"],
        "d25_ok": sched["d25_ok"],
        "t26_ok": sched["t26_ok"],
        "t27_ok": sched["t27_ok"],
        "t28_ok": sched["t28_ok"],
        "t29_ok": sched["t29_ok"],
        "t30_ok": sched["t30_ok"],
        "t31_ok": sched["t31_ok"],
        "w16_b16_d6_b31_ok": sched["w16_b16_d6_b31_ok"],
        "d12_ok": sched["d12_match"],
        "tgt_ok": sched["tgt_match"],
        "tk_ok": sched["tk_match"],
        "all_20_zero": sched["all_20_zero"],
        "local_20eq_ok_pinned_w25": sched["all_20_zero"],
        "full_collision_checked": True,
        "is_full_20of20_r40_collision": full_collision_ok,
        "full_40r_dH_nonzero": [i for i in range(8) if outL[i] != outR[i]],
        "cv1_repaired_w17_0": [f"0x{x:08x}" for x in cv1],
        "wL16_repaired_w17_0": [f"0x{x:08x}" for x in fullL[:16]],
        "wR16_repaired_w17_0": [f"0x{x:08x}" for x in fullR[:16]],
        "outL_w17_0": [f"0x{x:08x}" for x in outL],
        "outR_w17_0": [f"0x{x:08x}" for x in outR],
        **(g_info or {}),
    }


def verify_r40_sat_text(
    txt: str,
    side_json: Path,
    *,
    w25L_orig: Optional[int] = None,
    fleet_fv_path: Optional[Path] = None,
    g_honest_max: float = G_HONEST_MAX_DEFAULT,
    tier1_max: float = TIER1_MAX_DEFAULT,
    require_full_20of20: bool = True,
) -> dict:
    """Universal R=40 SAT text verifier (Mode A, Mode B, Mode C, multi-d6, legacy R=12)."""
    side_p = Path(side_json)
    side = json.loads(side_p.read_text(encoding="utf-8"))
    validate_sidecar_schema(side)
    vmode = detect_sidecar_mode(side)
    fv, fv_sha, fv_src = load_fleet_fv(fleet_fv_path)

    if vmode == "legacy_r12":
        if hasattr(fv, "verify_r40_sat_text"):
            res = fv.verify_r40_sat_text(txt, side_p, w25L_orig=w25L_orig)
        else:
            raise RuntimeError(f"Sibling fips_verify_r40.py required for {vmode} delegation (checked {fv_src})")
        res["verifier_mode"] = vmode
        res["fleet_fv_sha256"] = fv_sha
        return res

    if vmode == "mode_a_pinned":
        if hasattr(fv, "verify_r40_sat_text"):
            res = fv.verify_r40_sat_text(txt, side_p, w25L_orig=w25L_orig)
        else:
            raise RuntimeError(f"Sibling fips_verify_r40.py required for mode_a_pinned delegation (checked {fv_src})")
        if not side.get("multifiber_t27"):
            if require_full_20of20:
                _require(res.get("all_20_zero") is True, f"Mode A 20/20 FAIL: nz={res.get('nz_eqs_after_16')}")
                _require(res.get("xE5_ok") is True, f"Mode A xE5 FAIL: {res.get('xE5')}")
            elif bool(side.get("xe5_guard", True)):
                _require(res.get("xE5_ok") is True, f"Mode A xE5 FAIL: {res.get('xE5')}")
            res["verifier_mode"] = vmode
            res["fleet_fv_sha256"] = fv_sha
            return res

        mdl = fv.parse_model_text(txt)
        res_univ = _verify_r14_universal(
            side, mdl, fv, fv_sha, vmode,
            w25L_orig=w25L_orig,
            g_honest_max=g_honest_max,
            tier1_max=tier1_max,
            require_full_20of20=require_full_20of20,
        )
        _require(
            res.get("k_sel") == res_univ.get("k_sel"),
            f"k_sel mismatch between sibling fv and universal verifier: {res.get('k_sel')} vs {res_univ.get('k_sel')}",
        )
        return res_univ

    mdl = fv.parse_model_text(txt)
    return _verify_r14_universal(
        side, mdl, fv, fv_sha, vmode,
        w25L_orig=w25L_orig,
        g_honest_max=g_honest_max,
        tier1_max=tier1_max,
        require_full_20of20=require_full_20of20,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal R=40 FIPS-180-4 verifier (zero-assert, multi-d6)")
    ap.add_argument("solver_out_txt")
    ap.add_argument("side_json")
    ap.add_argument("out_json", nargs="?")
    ap.add_argument("--fleet-fv", default=None, help="Optional explicit path to fips_verify_r40.py")
    ap.add_argument("--g-honest-max", type=float, default=G_HONEST_MAX_DEFAULT)
    ap.add_argument("--tier1-max", type=float, default=TIER1_MAX_DEFAULT)
    ap.add_argument("--allow-partial-eqs", action="store_true", help="Report missing t=16..39 eqs without failing")
    args = ap.parse_args()

    txt = Path(args.solver_out_txt).read_text(encoding="utf-8")
    res = verify_r40_sat_text(
        txt,
        Path(args.side_json),
        fleet_fv_path=Path(args.fleet_fv) if args.fleet_fv else None,
        g_honest_max=args.g_honest_max,
        tier1_max=args.tier1_max,
        require_full_20of20=(not args.allow_partial_eqs),
    )
    js = json.dumps(res, indent=2) + "\n"
    if args.out_json:
        Path(args.out_json).write_text(js, encoding="utf-8")
    print(js, end="")


if __name__ == "__main__":
    main()
