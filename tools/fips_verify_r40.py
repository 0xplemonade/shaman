#!/usr/bin/env python3
"""Standalone unmodified FIPS-180-4 40-round differential/collision verifier.

Features:
  - Multi-fiber t=27 selector check (decode_sel27 validating sel27_vars + oh27_vars
    agreement, exact rewind_w0_3, check_20_local_eqs_m16, falling back to w25L_orig).
  - Computes true cv1 = rewind_4(s4L, fullL[:4]) and verifies unmodified
    compress40(cv1, fullL[:16]) vs compress40(cv1, fullR[:16]).
  - Records k_sel, w25_sel, local_20eq_ok_pinned_w25, full_collision_checked.
Supports BOTH:
  - R=14 + S_18 unshackled CNFs (rounds == 14, t=4..17)
  - Legacy R=12 + S_16 CNFs (rounds == 12, t=4..15)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

M32 = 0xFFFFFFFF
IV = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]
K = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
]
XE5_GUARD = 0x02100040


def rotr(x: int, n: int) -> int:
    x &= M32
    return ((x >> n) | (x << (32 - n))) & M32


def s0(x: int) -> int:
    return rotr(x, 7) ^ rotr(x, 18) ^ ((x & M32) >> 3)


def s1(x: int) -> int:
    return rotr(x, 17) ^ rotr(x, 19) ^ ((x & M32) >> 10)


def S0(x: int) -> int:
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)


def S1(x: int) -> int:
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)


def Ch(e: int, f: int, g: int) -> int:
    return ((e & f) ^ ((~e & M32) & g)) & M32


def Maj(a: int, b: int, c: int) -> int:
    return ((a & b) ^ (a & c) ^ (b & c)) & M32


def expand40(w16: List[int]) -> List[int]:
    w = [x & M32 for x in w16]
    if not (len(w) == 16):
        raise ValueError('len(w) == 16')
    for t in range(16, 40):
        w.append((s1(w[t - 2]) + w[t - 7] + s0(w[t - 15]) + w[t - 16]) & M32)
    return w


def compress40(cv: List[int], w16: List[int]) -> List[int]:
    w = expand40(w16)
    a, b, c, d, e, f, g, h = [x & M32 for x in cv]
    for t in range(40):
        t1 = (h + S1(e) + Ch(e, f, g) + K[t] + w[t]) & M32
        t2 = (S0(a) + Maj(a, b, c)) & M32
        h, g, f, e = g, f, e, (d + t1) & M32
        d, c, b, a = c, b, a, (t1 + t2) & M32
    return [(cv[i] + v) & M32 for i, v in enumerate((a, b, c, d, e, f, g, h))]


def step_fwd(st: List[int], w: int, t: int) -> List[int]:
    a, b, c, d, e, f, g, h = st
    t1 = (h + S1(e) + Ch(e, f, g) + K[t] + w) & M32
    t2 = (S0(a) + Maj(a, b, c)) & M32
    return [(t1 + t2) & M32, a, b, c, (d + t1) & M32, e, f, g]


def rewind_4(s4: List[int], w0_3: List[int]) -> List[int]:
    """Invert rounds 3, 2, 1, 0 exactly to recover CV_1 = S_0."""
    st = [x & M32 for x in s4]
    for t in (3, 2, 1, 0):
        a1, a0, am1, am2, e1, e0, em1, em2 = st
        t2 = (S0(a0) + Maj(a0, am1, am2)) & M32
        t1 = (a1 - t2) & M32
        am3 = (e1 - t1) & M32
        em3 = (t1 - S1(e0) - Ch(e0, em1, em2) - K[t] - w0_3[t]) & M32
        st = [a0, am1, am2, am3, e0, em1, em2, em3]
    return st


def rewind_w0_3(w4_16: List[int], w17: int, w25: int, w3: int = 0) -> List[int]:
    """Exact single-rail rewind of W[0..3] (identical on L/R) holding W[16], W[17], W[25]."""
    if not (len(w4_16) == 13):
        raise ValueError('len(w4_16) == 13')
    w = [0] * 16
    for i in range(12):
        w[4 + i] = w4_16[i] & M32
    w16 = w4_16[12] & M32
    w[3] = w3 & M32
    w19 = (w[3] + s0(w[4]) + w[12] + s1(w17)) & M32
    w21 = (w[5] + s0(w[6]) + w[14] + s1(w19)) & M32
    w23 = (w[7] + s0(w[8]) + w16 + s1(w21)) & M32
    w18 = (w25 - w[9] - s0(w[10]) - s1(w23)) & M32
    w[2] = (w18 - s0(w[3]) - w[11] - s1(w16)) & M32
    w[1] = (w17 - s0(w[2]) - w[10] - s1(w[15])) & M32
    w[0] = (w16 - s0(w[1]) - w[9] - s1(w[14])) & M32
    return w[:4]


def decode_sel27(side: dict, mdl: Dict[int, int]) -> Tuple[Optional[int], Optional[int]]:
    """Return (k_sel, w25_sel). Hard-fails if sel27_vars and oh27_vars disagree."""
    if not side.get("multifiber_t27"):
        raw = side.get("w25L_orig")
        if raw is None:
            return None, None
        return None, (int(raw, 16) if isinstance(raw, str) else int(raw)) & M32
    k_bits = sum((1 << j) for j, v in enumerate(side["sel27_vars"]) if mdl.get(int(v), 0))
    if "oh27_vars" in side and side["oh27_vars"]:
        k_oh = [k for k, v in enumerate(side["oh27_vars"]) if mdl.get(int(v), 0)]
        if not (k_oh == [k_bits]):
            raise ValueError(f"sel27/oh27 inconsistent: bits={k_bits} onehot={k_oh}")
    fibers = side["fibers_t27"]
    if not (0 <= k_bits < len(fibers)):
        raise ValueError(f"sel27 index out of range: {k_bits} vs {len(fibers)}")
    return k_bits, int(fibers[k_bits]["w25_wit"], 16) & M32


def check_20_local_eqs_m16(
    wL4_16: List[int],
    wR4_16: List[int],
    dk: int,
    w25_sel: int,
    w17: int = 0,
) -> Tuple[List[int], bool, List[int], List[int]]:
    """Rewind W[0..3] from (wL4_16, w17, w25_sel), expand full 40R on L and R, check dW[16..39]."""
    w03 = rewind_w0_3(wL4_16, w17, w25_sel)
    fullL = expand40(w03 + [x & M32 for x in wL4_16[:12]])
    if not (fullL[16] == (wL4_16[12] & M32) and fullL[17] == (w17 & M32) and fullL[25] == (w25_sel & M32)):
        raise ValueError('fullL[16] == (wL4_16[12] & M32) and fullL[17] == (w17 & M32) and fullL[25] == (w25_sel & M32)')
    fullR = expand40(w03 + [x & M32 for x in wR4_16[:12]])
    nz = [t for t in range(16, 40) if t not in (16, 25) and fullL[t] != fullR[t]]
    d25_ok = ((fullR[25] - fullL[25]) & M32) == ((-dk) & M32)
    d16_ok = (fullR[16] == (wR4_16[12] & M32))
    return nz, (d25_ok and d16_ok), fullL, fullR


def _check_20_local_eqs(
    wL4_16: List[int],
    wR4_16: List[int],
    dk: int,
    w25L: Optional[int] = None,
) -> Tuple[List[int], bool]:
    """Pinned-W[25] fallback check when multi-fiber metadata or W[25] rewind is absent."""
    if w25L is not None:
        nz, ok, _, _ = check_20_local_eqs_m16(wL4_16, wR4_16, dk, w25L & M32, w17=0)
        return nz, ok
    wL = [0, 0, 0, 0] + [x & M32 for x in wL4_16]
    wR = [0, 0, 0, 0] + [x & M32 for x in wR4_16]
    for t in range(17, 40):
        wL.append((s1(wL[t - 2]) + wL[t - 7] + s0(wL[t - 15]) + wL[t - 16]) & M32)
        wR.append((s1(wR[t - 2]) + wR[t - 7] + s0(wR[t - 15]) + wR[t - 16]) & M32)
    nz = [t for t in range(16, 40) if t not in (16, 25) and wL[t] != wR[t]]
    d25_rec = (
        (s1(wR[23]) - s1(wL[23]))
        + (wR[18] - wL[18])
        + (s0(wR[10]) - s0(wL[10]))
        + (wR[9] - wL[9])
    ) & M32
    return nz, (d25_rec == ((-dk) & M32))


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


def _wp_to_w(wp: int, t: int) -> int:
    return (wp - K[t] + K[t - 4]) & M32


def _verify_r14_s18(txt: str, side: dict, mdl: Dict[int, int], w25L_orig: Optional[int] = None) -> dict:
    names = side["names"]
    R = int(side["rounds"])
    if not (R == 14):
        raise ValueError('R == 14')
    dk = int(side["dk"], 16)
    xA4 = int(side["xA4"], 16)
    mm = int(side["mm"], 16)
    w16L = int(side["w16L_const"], 16)

    def dw(base: int) -> int:
        return sum((1 << j) for j in range(32) if mdl.get(base + j, 0))

    AL = [dw(names[f"A_{k}_f"]) for k in range(R + 4)]
    EL = [dw(names[f"E_{k}_f"]) for k in range(R + 4)]
    AR = [dw(names[f"A_{k}_g"]) for k in range(R + 4)]
    ER = [dw(names[f"E_{k}_g"]) for k in range(R + 4)]

    s4L = [AL[3], AL[2], AL[1], AL[0], EL[3], EL[2], EL[1], EL[0]]
    s4R = [AR[3], AR[2], AR[1], AR[0], ER[3], ER[2], ER[1], ER[0]]
    if not (s4L == s4R):
        raise ValueError("S_4 entry diff != 0!")

    s16L_exp = [AL[15], AL[14], AL[13], AL[12], EL[15], EL[14], EL[13], EL[12]]
    s16R_exp = [AR[15], AR[14], AR[13], AR[12], ER[15], ER[14], ER[13], ER[12]]
    s17L_exp = [AL[16], AL[15], AL[14], AL[13], EL[16], EL[15], EL[14], EL[13]]
    s17R_exp = [AR[16], AR[15], AR[14], AR[13], ER[16], ER[15], ER[14], ER[13]]
    s18L_exp = [AL[17], AL[16], AL[15], AL[14], EL[17], EL[16], EL[15], EL[14]]
    s18R_exp = [AR[17], AR[16], AR[15], AR[14], ER[17], ER[16], ER[15], ER[14]]

    wL4_17 = [_wp_to_w(dw(names[f"W_{tp}_f"]), tp + 4) for tp in range(14)]
    wR4_17 = [_wp_to_w(dw(names[f"W_{tp}_g"]), tp + 4) for tp in range(14)]
    if not (wL4_17[12] == w16L and wR4_17[12] == ((w16L + dk) & M32)):
        raise ValueError("W[16] mismatch!")
    if not (wL4_17[13] == 0 and wR4_17[13] == 0):
        raise ValueError("W[17] != 0!")

    stL, stR = list(s4L), list(s4R)
    for t in range(4, 18):
        stL = step_fwd(stL, wL4_17[t - 4], t)
        stR = step_fwd(stR, wR4_17[t - 4], t)
        if t == 15:
            if not (stL == s16L_exp and stR == s16R_exp):
                raise ValueError("FIPS S_16 mismatch!")
        elif t == 16:
            if not (stL == s17L_exp and stR == s17R_exp):
                raise ValueError("FIPS S_17 mismatch!")
        elif t == 17:
            if not (stL == s18L_exp and stR == s18R_exp):
                raise ValueError("FIPS S_18 mismatch!")

    s18L, s18R = stL, stR
    delta = _decode_any_word(mdl, names["DEL_sym_f"])
    dS18 = [(s18R[i] - s18L[i]) & M32 for i in range(8)]
    dS18_exp = [dk, 0, 0, delta, 0, 0, 0, (-delta) & M32]
    if not (dS18 == dS18_exp):
        raise ValueError(f"dS_18 mismatch: {[hex(x) for x in dS18]} vs {[hex(x) for x in dS18_exp]}")
    if not (((s18L[1] ^ s18L[2]) & xA4) == mm):
        raise ValueError("minmask (A_16 ^ A_15) & xA4 != mm!")

    dA12 = (s16R_exp[3] - s16L_exp[3]) & M32
    dE12 = (s16R_exp[7] - s16L_exp[7]) & M32
    dA13 = (s16R_exp[2] - s16L_exp[2]) & M32
    dE13 = (s16R_exp[6] - s16L_exp[6]) & M32

    s5L = step_fwd(s4L, wL4_17[0], 4); s5R = step_fwd(s4R, wR4_17[0], 4)
    s6L = step_fwd(s5L, wL4_17[1], 5); s6R = step_fwd(s5R, wR4_17[1], 5)
    xE5 = s6L[4] ^ s6R[4]
    if side.get("xe5_guard"):
        if not (xE5 == XE5_GUARD):
            raise ValueError(f"xE_5 guard failed: {xE5:#x}")

    w17_opt_canon = 0
    s18L_c = step_fwd(s17L_exp, w17_opt_canon, 17)
    s18R_c = step_fwd(s17R_exp, w17_opt_canon, 17)
    s19L_c = step_fwd(s18L_c, 0, 18)
    s19R_c = step_fwd(s18R_c, 0, 18)
    dS19_zero_w17 = [(s19R_c[i] - s19L_c[i]) & M32 for i in range(8)]

    wL4_16 = wL4_17[:13]
    wR4_16 = wR4_17[:13]
    if w25L_orig is not None:
        k_sel, w25_sel = None, w25L_orig & M32
    else:
        k_sel, w25_sel = decode_sel27(side, mdl)

    cv1_hex: Optional[List[str]] = None
    wL16_hex: Optional[List[str]] = None
    wR16_hex: Optional[List[str]] = None
    outL_hex: Optional[List[str]] = None
    outR_hex: Optional[List[str]] = None
    full_collision_checked = False
    full_collision_ok = False
    fullL = fullR = None
    if w25_sel is not None:
        nz, d25_ok, fullL, fullR = check_20_local_eqs_m16(wL4_16, wR4_16, dk, w25_sel, w17=0)
    else:
        nz, d25_ok = _check_20_local_eqs(wL4_16, wR4_16, dk, w25L=None)
    local_20_ok = (len(nz) == 0 and d25_ok)

    if local_20_ok and fullL is not None and fullR is not None:
        # Rewind true cv1 = rewind_4(s4L, fullL[:4]) and verify unmodified compress40
        cv1 = rewind_4(s4L, fullL[:4])
        if not (expand40(fullL[:16]) == fullL and expand40(fullR[:16]) == fullR):
            raise ValueError('expand40(fullL[:16]) == fullL and expand40(fullR[:16]) == fullR')
        outL = compress40(cv1, fullL[:16])
        outR = compress40(cv1, fullR[:16])
        full_collision_checked = True
        full_collision_ok = (fullL[:16] != fullR[:16] and outL == outR)
        cv1_hex = [f"0x{x:08x}" for x in cv1]
        wL16_hex = [f"0x{x:08x}" for x in fullL[:16]]
        wR16_hex = [f"0x{x:08x}" for x in fullR[:16]]
        outL_hex = [f"0x{x:08x}" for x in outL]
        outR_hex = [f"0x{x:08x}" for x in outR]

    return {
        "mode": "r14_s18_unshackled",
        "rounds": 14,
        "fips_s18_exact": True,
        "s4_eq": True,
        "xE5": f"0x{xE5:08x}",
        "xE5_ok": (xE5 == XE5_GUARD),
        "dk": f"0x{dk:08x}",
        "delta": f"0x{delta:08x}",
        "dS18": [f"0x{x:08x}" for x in dS18],
        "dS18_exact_fips": True,
        "dS19_at_w17_0": [f"0x{x:08x}" for x in dS19_zero_w17],
        "dA12": f"0x{dA12:08x}",
        "dE12": f"0x{dE12:08x}",
        "dA13": f"0x{dA13:08x}",
        "dE13": f"0x{dE13:08x}",
        "n_12_13_nonzero": sum(1 for x in (dA12, dE12, dA13, dE13) if x != 0),
        "w16L": f"0x{w16L:08x}",
        "w25L_orig": side.get("w25L_orig"),
        "w25_pinned": (w25_sel is not None),
        "k_sel": k_sel,
        "w25_sel": f"0x{w25_sel:08x}" if w25_sel is not None else None,
        "s4": [f"0x{x:08x}" for x in s4L],
        "s17L": [f"0x{x:08x}" for x in s17L_exp],
        "s17R": [f"0x{x:08x}" for x in s17R_exp],
        "s18L": [f"0x{x:08x}" for x in s18L],
        "s18R": [f"0x{x:08x}" for x in s18R],
        "wL4_16": [f"0x{x:08x}" for x in wL4_16],
        "wR4_16": [f"0x{x:08x}" for x in wR4_16],
        "nz_eqs_after_16": nz,
        "d25_ok": d25_ok,
        "all_20_zero": local_20_ok,
        "local_20eq_ok_pinned_w25": local_20_ok,
        "full_collision_checked": full_collision_checked,
        "is_full_20of20_r40_collision": full_collision_ok,
        "cv1_repaired_w17_0": cv1_hex,
        "wL16_repaired_w17_0": wL16_hex,
        "wR16_repaired_w17_0": wR16_hex,
        "outL_w17_0": outL_hex,
        "outR_w17_0": outR_hex,
        "note_w17_opt": "If local_20eq_ok_pinned_w25=True and outL_w17_0 != outR_w17_0, apply offline twin-table w17_opt=(a17L_t - s18L[0]) mod 2^32 & re-run check_20_local_eqs_m16 + rewind_4 + compress40 on raw_sat log!",
    }


def verify_r40_sat_text(txt: str, side_json: Path, w25L_orig: int | None = None) -> dict:
    side = json.loads(side_json.read_text())
    mdl = parse_model_text(txt)
    if int(side.get("rounds", 12)) == 14:
        return _verify_r14_s18(txt, side, mdl, w25L_orig=w25L_orig)

    names = side["names"]

    def dw(var_base: int) -> int:
        return sum((1 << j) for j in range(32) if mdl.get(var_base + j, 0))

    wL4_15 = [_wp_to_w(dw(names[f"W_{t - 4}_f"]), t) for t in range(4, 16)]
    wR4_15 = [_wp_to_w(dw(names[f"W_{t - 4}_g"]), t) for t in range(4, 16)]
    s4L = [dw(names[f"A_{3 - j}_f"]) for j in range(4)] + [dw(names[f"E_{3 - j}_f"]) for j in range(4)]
    s4R = [dw(names[f"A_{3 - j}_g"]) for j in range(4)] + [dw(names[f"E_{3 - j}_g"]) for j in range(4)]
    s16L_exp = [dw(names[f"A_{15 - j}_f"]) for j in range(4)] + [dw(names[f"E_{15 - j}_f"]) for j in range(4)]
    s16R_exp = [dw(names[f"A_{15 - j}_g"]) for j in range(4)] + [dw(names[f"E_{15 - j}_g"]) for j in range(4)]

    stL, stR = list(s4L), list(s4R)
    for i, t in enumerate(range(4, 16)):
        stL = step_fwd(stL, wL4_15[i], t)
        stR = step_fwd(stR, wR4_15[i], t)
    if not (stL == s16L_exp and stR == s16R_exp):
        raise ValueError("S_16 FIPS replay mismatch!")
    if not (s4L == s4R):
        raise ValueError("S_4 entry diff != 0!")

    res = {
        "mode": "r12_s16_legacy",
        "rounds": 12,
        "fips_s16_exact": True,
        "s4_eq": True,
        "s4": [f"0x{x:08x}" for x in s4L],
        "s16L": [f"0x{x:08x}" for x in stL],
        "s16R": [f"0x{x:08x}" for x in stR],
        "wL4_15": [f"0x{x:08x}" for x in wL4_15],
        "wR4_15": [f"0x{x:08x}" for x in wR4_15],
        "xE5_ok": (step_fwd(step_fwd(s4L, wL4_15[0], 4), wL4_15[1], 5)[4] ^
                   step_fwd(step_fwd(s4R, wR4_15[0], 4), wR4_15[1], 5)[4]) == XE5_GUARD,
        "full_collision_checked": False,
        "is_full_20of20_r40_collision": False,
    }
    w16L_hex = side.get("w16L_const") or side.get("w16L")
    if w16L_hex is not None:
        dk = int(side["dk"], 16)
        w16L = int(w16L_hex, 16)
        w16R = (w16L + dk) & M32
        w25_pin = w25L_orig if w25L_orig is not None else (
            int(side["w25L_orig"], 16) if isinstance(side.get("w25L_orig"), str) else side.get("w25L_orig")
        )
        fullL = fullR = None
        if w25_pin is not None:
            nz, d25_ok, fullL, fullR = check_20_local_eqs_m16(wL4_15 + [w16L], wR4_15 + [w16R], dk, w25_pin, w17=0)
        else:
            nz, d25_ok = _check_20_local_eqs(wL4_15 + [w16L], wR4_15 + [w16R], dk, w25L=None)
        res["dk"] = f"0x{dk:08x}"
        res["w25_pinned"] = (w25_pin is not None)
        res["nz_eqs_after_16"] = nz
        res["d25_ok"] = d25_ok
        res["all_20_zero"] = (len(nz) == 0 and d25_ok)
        res["local_20eq_ok_pinned_w25"] = res["all_20_zero"]
        if res["all_20_zero"] and fullL is not None and fullR is not None:
            cv1 = rewind_4(s4L, fullL[:4])
            outL = compress40(cv1, fullL[:16])
            outR = compress40(cv1, fullR[:16])
            res["cv1"] = [f"0x{x:08x}" for x in cv1]
            res["wL16"] = [f"0x{x:08x}" for x in fullL[:16]]
            res["wR16"] = [f"0x{x:08x}" for x in fullR[:16]]
            res["outL"] = [f"0x{x:08x}" for x in outL]
            res["outR"] = [f"0x{x:08x}" for x in outR]
            res["full_collision_checked"] = True
            res["is_full_20of20_r40_collision"] = (fullL[:16] != fullR[:16] and outL == outR)
    return res


def main():
    if len(sys.argv) < 3:
        print("usage: fips_verify_r40.py <solver_out_txt> <side_json> [out_json]", file=sys.stderr)
        sys.exit(2)
    txt = Path(sys.argv[1]).read_text()
    res = verify_r40_sat_text(txt, Path(sys.argv[2]))
    if len(sys.argv) >= 4:
        Path(sys.argv[3]).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
