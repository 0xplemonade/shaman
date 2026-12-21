#!/usr/bin/env python3
"""
build_ch18v31_b0b0_wave84.py -- Wave-84 Unified `b0b0` Highway + `Z_NEW` `9-XOR-ZC` CNF Builder.

Unifies the two verified Wave-84 Stage-A CNF generators into one standalone tool
with zero external repo dependencies (imports `compact_q4bp_cnf.py` from `tools/`):

  1. `b0b0` Highway Presets (`B0B0_PRESETS`, `dE11_b0 = 0 & dE12_b0 = 0`):
       - Arm 1 (`Z_0_B0B0_2200`, < 75g):
           arm1_z0_4801_x28, arm1_z0_4801_x0428, arm1_z0_4841_x28, arm1_z0_4841_x0428
           xE17 in {0x01084801, 0x01184841}, dE16 = 0xffffe200 (xE16 = 0x00002200),
           xE14 in {0x28, 0x04000028}, hw(xA15) = 6, hw(xE15) = 2,
           xA10[13] = xA10[22] = 0, dE11_b0 = 0, dE12_b0 = 0, odd dE10,
           xA14[31] = 1, s14 = -s12 (w17_xor4).
       - Arm 2 (`Z_NEW_B0B0_4801_E200`, < 70g, 9-XOR-ZC):
           arm2_zn_4801_e200
           dA16 = dE20 = 0xfdfe0000 (-0x02020000), xW16 = 0x33006000,
           w16[13] = 0, w16[14] = 1, 9 exact-ZC XORs (compact48, 0 aux vars),
           xE17 = 0x01084801, dE16 = 0xffffe200 (xE16 = 0x00002200), xE14 = 0x28.
       - Arm 3 (`Z_NEW_B0B0_7801_FE00`, < 70g, 9-XOR-ZC):
           arm3_zn_7801_fe00
           Same Z_NEW + 9-XOR-ZC + b0b0 invariants with xE17 = 0x01087801,
           dE16 = 0xfffffe00 (xE16 = 0x00000200), xE14 = 0x28.
       - Emits `c q_delta D 14 +E14 -A10 -A10 +S0_10 -S1_14 -Ch_14 +Maj_10`,
         NO R13 in CNF, 0 E12/E11 Sinz counters, optional `--with-v1v4` 0-FN
         guards, and optional `--with-fiber-headers` for `libfiber_sha256_w79_voltron.so`.

  2. `CH18V30` Dual-Track Wave-84 Presets (`WAVE84_PRESETS`):
       - Track A (`CH18V30_Z0`): xE14 = 0x14, dE11_b0 = 0, dE12_b0 = 0, optional
         `--odd-de10` and `--gold18` (`hw(xE11) <= 18`). Rejects proven-UNSAT trap
         xE17 in {0x01084801, 0x01184841} + dE16 = 0x00000200 unless `--allow-unsat-trap`.
       - Track B (`CH18V30_ZN`): Z_NEW = 0x02020000, w16[13] = 0, w16[14] = 1,
         `--znew-9xor` (`compact48` or `direct60`, 0 aux vars).

Quick copy-paste usage:
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --selftest
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --list-presets
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --preset arm1_z0_4801_x28 --with-fiber-headers --out-dir ./b0b0_cnfs
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --preset arm2_zn_4801_e200 --with-v1v4 --out-dir ./b0b0_cnfs
  python3 tools/sha256/build_ch18v31_b0b0_wave84.py --preset zn_7801_x10_9xor --out-dir ./wave84_cnfs

Attribution:
  - Lamb (@lamb356): Waves 85-92 b0b0 highway, Z_NEW 9-XOR-ZC, CH18V30_Z0, Coset Invariance.
  - CyberAxe (@Jbenisek): carry-knife=5 q_delta discovery, Z_NEW R5 W24 closure,
    xA14[31]==1 zero-carry MSB law, start_step=13 closer.
  - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028):
    foundational SHA-256 Double-Claw / < 2^80 collision track.
  - Devon Jonte (devonjonte/hash-collision-frontier): BLAKE3 differential lineage.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import compact_q4bp_cnf as COMP  # noqa: E402

M = 0xFFFFFFFF
H = 1 << 31
Z0 = 0x06020000
Z_NEW = 0x02020000
NEG_Z0 = (-Z0) & M        # 0xf9fe0000
NEG_Z_NEW = (-Z_NEW) & M  # 0xfdfe0000

ZNEW_9XOR_PAIRS: Tuple[int, ...] = (3, 5, 7, 9, 11, 14, 18, 26, 28)
ZNEW_S1_MASK = 0x3C0CDFF8
ZNEW_S0_ACTIVE_BITS: Tuple[int, ...] = (17, 18, 25, 26, 27, 28)
ZNEW_S0_TARGET_NEG: Tuple[Tuple[int, int], ...] = (
    (17, 0), (18, 1), (25, 0), (26, 0), (27, 0), (28, 1),
)
ZNEW_S0_TARGET_POS: Tuple[Tuple[int, int], ...] = (
    (17, 1), (18, 0), (25, 1), (26, 1), (27, 1), (28, 0),
)
ZNEW_W16_FLIP_BITS: Tuple[int, ...] = (13, 14, 24, 25, 28, 29)
Z0_W16_FLIP_BITS: Tuple[int, ...] = (13, 24, 28)

UNSAT_TRAP_XE17 = (0x01084801, 0x01184841)
UNSAT_TRAP_DE16 = 0x00000200

QD14_LINE = "c q_delta D 14 +E14 -A10 -A10 +S0_10 -S1_14 -Ch_14 +Maj_10"
QD14_W_LINE = "c q_delta w 14 +E14 -A10 -A10 +S0_10 -S1_14 -Ch_14 +Maj_10"


def rotr32(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & M


def s0_u32(x: int) -> int:
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3)


def s1_u32(x: int) -> int:
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10)


def S0_u32(x: int) -> int:
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22)


def S1_u32(x: int) -> int:
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25)


def ch32(e: int, f: int, g: int) -> int:
    return (e & f) ^ ((~e & M) & g)


def maj32(a: int, b: int, c: int) -> int:
    return (a & b) ^ (a & c) ^ (b & c)


def T2_u32(a: int, b: int, c: int) -> int:
    return (S0_u32(a) + maj32(a, b, c)) & M


def ctz32(x: int) -> int:
    x &= M
    return 32 if x == 0 else ((x & -x).bit_length() - 1)


def is_znew_9xor_zc(w16l: int) -> bool:
    sv = s1_u32(w16l)
    return all((((sv >> j) ^ (sv >> (j + 1))) & 1) == 1 for j in ZNEW_9XOR_PAIRS)


def s17_free_gen_count(w16_mask: int, e17_xor: int, e16_xor: int, e15_xor: int) -> int:
    """Count exact W17L free generator bits (in 0..30) preserving dW16 & dW12 and
    disjoint from E17 active mask and S1(xE17) (|S17*| >= 2^k)."""
    s0_ban = 0x11002000
    s1_ban = 0x00205000
    s1_e17 = S1_u32(e17_xor)
    gens = 0
    for b in range(31):
        bit = 1 << b
        if (s0_u32(bit) & s0_ban) != 0:
            continue
        if (s1_u32(bit) & s1_ban) != 0:
            continue
        if (e17_xor & bit) != 0:
            continue
        if (S1_u32(bit) & s1_e17) != 0:
            continue
        gens += 1
    _ = (w16_mask, e16_xor, e15_xor)
    return gens


def s0_word_compact(c: COMP.CompactQuotient4BPCnf, W: Sequence[int]) -> List[int]:
    out = []
    for b in range(32):
        taps = COMP.s0_bit_taps(b)
        if len(taps) == 3:
            out.append(c.xor3(W[taps[0]], W[taps[1]], W[taps[2]]))
        else:
            out.append(c.xor2(W[taps[0]], W[taps[1]]))
    return out


def ensure_sigma_direct(c: COMP.CompactQuotient4BPCnf, kind: str, out_name: str, in_name: str) -> None:
    oL_pos, oR_pos, _ = c.q_pos_words[out_name]
    iL_pos, iR_pos, _ = c.q_pos_words[in_name]
    for s in (0, 1):
        in_p = iL_pos if s == 0 else iR_pos
        out_p = oL_pos if s == 0 else oR_pos
        if s == 1 and oL_pos == oR_pos and iL_pos == iR_pos:
            continue
        for j in range(32):
            taps = COMP.s0_bit_taps(j) if kind == "s0" else COMP.s1_bit_taps(j)
            if len(taps) == 3:
                c.assert_xor3_eq(in_p[taps[0]], in_p[taps[1]], in_p[taps[2]], out_p[j])
            else:
                c.assert_xor2_eq(in_p[taps[0]], in_p[taps[1]], out_p[j])


def reg_const_word(c: COMP.CompactQuotient4BPCnf, name: str, val_rl: int) -> None:
    wL = [COMP.ZERO] * 32
    wR = [COMP.ONE if ((val_rl >> b) & 1) else COMP.ZERO for b in range(32)]
    c.reg_word(name, wL, wR)


def make_znew_neg_pair(c: COMP.CompactQuotient4BPCnf, name: str) -> Tuple[List[int], List[int]]:
    """Exact dV = -0x02020000 = 0xfdfe0000, xV = 0x02020000 (VL[17]=VL[25]=1, VR[17]=VR[25]=0)."""
    VL = c.word(f"{name}L")
    VR = list(VL)
    c.add_clause([VL[17]])
    c.add_clause([VL[25]])
    VL[17] = COMP.ONE
    VR[17] = COMP.ZERO
    VL[25] = COMP.ONE
    VR[25] = COMP.ZERO
    c.named[f"{name}L"], c.named[f"{name}R"] = VL, VR
    return VL, VR


def pin_xor_exact(
    c: COMP.CompactQuotient4BPCnf,
    VL: Sequence[int],
    VR: Sequence[int],
    xmask: int,
    lval: Optional[int] = None,
) -> None:
    for b in range(32):
        if (xmask >> b) & 1:
            c.eq(VR[b], -VL[b])
            if lval is not None:
                c.add_clause([VL[b] if ((lval >> b) & 1) else -VL[b]])
        else:
            c.eq(VR[b], VL[b])


def add_hw_in_set(c: COMP.CompactQuotient4BPCnf, lits: Sequence[int], allowed: Sequence[int]) -> None:
    allowed_set = set(allowed)
    n = len(lits)
    hi = max(allowed_set)
    k = min(hi + 1, n)
    s = [[c.var() for _ in range(k)] for _ in range(n)]
    c.eq(s[0][0], lits[0])
    for j in range(1, k):
        c.add_clause([-s[0][j]])
    for i in range(1, n):
        c.add_clause([-lits[i], s[i][0]])
        c.add_clause([-s[i - 1][0], s[i][0]])
        c.add_clause([-s[i][0], lits[i], s[i - 1][0]])
        for j in range(1, k):
            c.add_clause([-s[i - 1][j], s[i][j]])
            c.add_clause([-lits[i], -s[i - 1][j - 1], s[i][j]])
            c.add_clause([-s[i][j], s[i - 1][j], lits[i]])
            c.add_clause([-s[i][j], s[i - 1][j], s[i - 1][j - 1]])
    if hi < n:
        c.add_clause([-s[n - 1][hi]])
    lo = min(allowed_set)
    if lo > 0:
        c.add_clause([s[n - 1][lo - 1]])
    for h in range(lo + 1, hi):
        if h not in allowed_set:
            c.add_clause([-s[n - 1][h - 1], s[n - 1][h]])


def add_znew_9xor_zc_clauses(
    c: COMP.CompactQuotient4BPCnf,
    WL16: Sequence[int],
    mode: str = "compact48",
) -> int:
    """Bake exact 9-pair s1(W16L)[j] ^ s1(W16L)[j+1] == 1 (0 aux vars!) given
    W16L[14]=~W16L[13], W16L[25]=~W16L[24], W16L[29]=~W16L[28]."""
    before = len(c.clauses)
    if mode == "compact48":
        for a, b in ((11, 12), (15, 16), (22, 23), (20, 21)):
            c.add_xor_clauses([WL16[a], WL16[b]], 0)
        for tup in (
            (17, 18, 26, 27),
            (19, 20, 26, 27),
            (21, 22, 30, 31),
            (0, 1, 2, 31),
            (3, 4, 5, 6),
        ):
            c.add_xor_clauses([WL16[i] for i in tup], 0)
    elif mode == "direct60":
        for j in ZNEW_9XOR_PAIRS:
            sym = set(COMP.s1_bit_taps(j)) ^ set(COMP.s1_bit_taps(j + 1))
            rhs = 1
            red = set()
            for b in sym:
                if b in (14, 25, 29):
                    red ^= {b - 1}
                    rhs ^= 1
                else:
                    red ^= {b}
            c.add_xor_clauses([WL16[i] for i in sorted(red)], rhs)
    else:
        raise ValueError(f"unsupported znew_9xor_mode: {mode}")
    return len(c.clauses) - before


def add_e18z_guards_exact(
    c: COMP.CompactQuotient4BPCnf,
    A14: Sequence[int],
    A15: Sequence[int],
    A16: Sequence[int],
    A17: Sequence[int],
    guard_bit25: bool = True,
) -> None:
    nb = 26 if guard_bit25 else 18
    s0_17 = c.S0_word(A17)[:nb]
    mj18 = [c.maj3(A17[i], A16[i], A15[i]) for i in range(nb)]
    neg_a14 = [-A14[i] for i in range(nb)]
    ps = []
    pc = [COMP.ONE]
    for i in range(nb):
        ps.append(c.xor3(s0_17[i], mj18[i], neg_a14[i]))
        if i < nb - 1:
            pc.append(c.maj3(s0_17[i], mj18[i], neg_a14[i]))
    carry = COMP.ZERO
    c18 = []
    for i in range(nb):
        c18.append(c.xor3(ps[i], pc[i], carry))
        if i < nb - 1:
            carry = c.maj3(ps[i], pc[i], carry)
    c.add_clause([-c18[16]])
    c.eq(c18[17], A17[17])
    if guard_bit25:
        c.add_clause([-c18[24]])
        c.eq(c18[25], A17[25])


def _append_hw_ge_clauses(
    nvars: int,
    clauses: List[Tuple[int, ...]],
    bits: Sequence[int],
    min_hw: int,
) -> Tuple[int, List[Tuple[int, ...]], int]:
    """Append exact sequential-counter hw(bits) >= min_hw directly to parsed CNF."""
    if min_hw <= 0:
        return nvars, clauses, 0
    n = len(bits)
    k = min(min_hw, n)
    cur_v = nvars
    added: List[Tuple[int, ...]] = []

    def new_var() -> int:
        nonlocal cur_v
        cur_v += 1
        return cur_v

    dp: List[List[int]] = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        b = bits[i - 1]
        for j in range(1, min(i, k) + 1):
            v = new_var()
            dp[i][j] = v
            if j == 1:
                if i == 1:
                    added.append((-v, b))
                    added.append((v, -b))
                else:
                    p = dp[i - 1][1]
                    added.append((-p, v))
                    added.append((-b, v))
                    added.append((p, b, -v))
            elif i == j:
                p = dp[i - 1][j - 1]
                added.append((-v, p))
                added.append((-v, b))
                added.append((v, -p, -b))
            else:
                p0 = dp[i - 1][j]
                p1 = dp[i - 1][j - 1]
                added.append((-p0, v))
                added.append((-p1, -b, v))
                added.append((p0, p1, -v))
                added.append((p0, b, -v))
    added.append((dp[n][k],))
    return cur_v, clauses + added, len(added)


def _append_xor_diff_hw_max(
    nvars: int,
    clauses: List[Tuple[int, ...]],
    eL: Sequence[int],
    eR: Sequence[int],
    hw_max: int,
) -> Tuple[int, List[Tuple[int, ...]], int]:
    """Enforce hw(eL ^ eR) <= hw_max via exact complement counter hw(~xe) >= 32 - hw_max."""
    if not (0 <= hw_max <= 32):
        raise ValueError(f"invalid hw_e11_max: {hw_max}")
    if hw_max == 32:
        return nvars, clauses, 0
    cur_v = nvars
    extra: List[Tuple[int, ...]] = []
    xe: List[int] = []
    for b in range(32):
        cur_v += 1
        xv = cur_v
        ll, lr = eL[b], eR[b]
        extra.append((-ll, -lr, -xv))
        extra.append((-ll, lr, xv))
        extra.append((ll, -lr, xv))
        extra.append((ll, lr, -xv))
        xe.append(xv)
    cur_v, out_cls, n_add = _append_hw_ge_clauses(cur_v, clauses + extra, [-x for x in xe], 32 - hw_max)
    return cur_v, out_cls, len(extra) + n_add


def _parse_simple_qdelta(line: str) -> Optional[Tuple[str, int, List[Tuple[int, str]]]]:
    toks = line.split()
    if len(toks) < 6 or toks[0] != "c" or toks[1] != "q_delta":
        return None
    kind = toks[2]
    try:
        step = int(toks[3])
    except ValueError:
        return None
    terms: List[Tuple[int, str]] = []
    for tok in toks[4:]:
        if len(tok) < 2 or tok[0] not in ("+", "-") or "<<" in tok:
            return None
        terms.append((1 if tok[0] == "+" else -1, tok[1:]))
    return kind, step, terms


def derive_cross4_bridges(
    comments: Sequence[str],
    known_syms: set[str],
    pairs: Sequence[Tuple[int, int]] = ((9, 13), (10, 14), (11, 15)),
) -> List[str]:
    parsed: List[Tuple[str, int, List[Tuple[int, str]]]] = []
    for cm in comments:
        p = _parse_simple_qdelta(cm)
        if p is not None:
            parsed.append(p)
    existing = set(comments)
    bridges: List[str] = []
    for src, dst in pairs:
        e_sym, a_src, a_dst, e_dst = f"E{src}", f"A{src}", f"A{dst}", f"E{dst}"
        eq_e = eq_a = None
        for kind, step, terms in parsed:
            syms = {s for _, s in terms}
            if step == src and e_sym in syms and a_src not in syms and a_dst not in syms and e_dst not in syms:
                if eq_e is None or len(terms) < len(eq_e):
                    eq_e = terms
            if kind == "7" and step == dst and a_dst in syms and e_sym in syms and a_src not in syms and e_dst not in syms:
                if eq_a is None or len(terms) < len(eq_a):
                    eq_a = terms
        if eq_e is None or eq_a is None:
            continue
        ce_in_e = dict((s, cf) for cf, s in eq_e)[e_sym]
        ce_in_a = dict((s, cf) for cf, s in eq_a)[e_sym]
        ca_in_a = dict((s, cf) for cf, s in eq_a)[a_dst]
        s_a = ca_in_a
        s_e = -(s_a * ce_in_a) * ce_in_e
        coeffs: Dict[str, int] = {}
        order: List[str] = [a_dst]
        for _, s in eq_e:
            if s != e_sym and s not in order:
                order.append(s)
        for _, s in eq_a:
            if s != e_sym and s not in order:
                order.append(s)
        for cf, s in eq_a:
            coeffs[s] = coeffs.get(s, 0) + s_a * cf
        for cf, s in eq_e:
            coeffs[s] = coeffs.get(s, 0) + s_e * cf
        if coeffs.get(e_sym, 0) != 0 or coeffs.get(a_dst, 0) != 1:
            continue
        out_terms: List[Tuple[int, str]] = []
        ok = True
        for s in order:
            cf = coeffs.get(s, 0)
            if cf == 0:
                continue
            if cf not in (-1, 1) or s not in known_syms:
                ok = False
                break
            out_terms.append((cf, s))
        if not ok or not (2 <= len(out_terms) <= 10):
            continue
        line = f"c q_delta 7 {dst} " + " ".join(f"{'+' if cf > 0 else '-'}{s}" for cf, s in out_terms)
        if line not in existing and line not in bridges:
            bridges.append(line)
    return bridges


def inject_cross4_bridges(cnf_path: Path) -> Tuple[int, int, int]:
    comments, nvars, clauses, _ = COMP.parse_cnf(cnf_path)
    known_syms: set[str] = set()
    for cm in comments:
        toks = cm.split()
        if len(toks) >= 3 and toks[0] == "c" and toks[1] in ("q_word", "q_const"):
            known_syms.add(toks[2])
    bridges = derive_cross4_bridges(comments, known_syms)
    if bridges:
        comments = list(comments) + bridges
        COMP.write_cnf(cnf_path, comments, nvars, clauses)
    return nvars, len(clauses), len(bridges)


def _add_universal_v1v4_b0b0_guards(
    c: COMP.CompactQuotient4BPCnf,
    AL: Dict[int, List[int]],
    AR: Dict[int, List[int]],
    EL: Dict[int, List[int]],
    ER: Dict[int, List[int]],
    WL: Dict[int, List[int]],
    WR: Dict[int, List[int]],
    Maj16L: Sequence[int],
    Maj16R: Sequence[int],
    e11L: Sequence[int],
    e11R: Sequence[int],
    xe16_exact: int,
    xe14_exact: int,
    track: str,
) -> int:
    """Append universal 0-FN guard clauses (b0b0 parity, exact E16/E14/W17/W16/A16,
    and R16 Maj_16(A15, A14, A13)[31] lock when xA14[31] == 1)."""
    before = len(c.clauses)

    # 1. b0b0 parity locks (redundant binary clauses aiding immediate BCP / VSIDS).
    c.eq(EL[12][0], ER[12][0])
    c.eq(e11L[0], e11R[0])

    # 2. Exact A11, A17 low bits equal, W17 low-31 equal / bit-31 flip, W16 ctz=13 equal / b13 flip.
    for b in (0, 1):
        c.eq(AL[11][b], AR[11][b])
        c.eq(AL[17][b], AR[17][b])
    for b in range(31):
        c.eq(WL[17][b], WR[17][b])
    c.eq(WL[17][31], -WR[17][31])
    for b in range(13):
        c.eq(WL[16][b], WR[16][b])
    c.eq(WL[16][13], -WR[16][13])

    # 3. E16 & E14 exact zero-diff / flip bits.
    for b in range(32):
        if (xe16_exact >> b) & 1:
            c.eq(EL[16][b], -ER[16][b])
        else:
            c.eq(EL[16][b], ER[16][b])
    for b in range(32):
        if not ((xe14_exact >> b) & 1):
            c.eq(EL[14][b], ER[14][b])

    # 4. A16 low-17 equal, bit-17 flip (holds for both Z_0=0x06020000 and Z_NEW=0x02020000).
    for b in range(17):
        c.eq(AL[16][b], AR[16][b])
    c.eq(AL[16][17], -AR[16][17])

    # 5. Track-specific W16[13,14] zero-FN consistency.
    if track == "zn":
        c.add_clause([-WL[16][13]])
        c.add_clause([WR[16][13]])
        c.add_clause([WL[16][14]])
        c.add_clause([-WR[16][14]])
    else:
        c.eq(WL[16][14], WR[16][14])

    # 6. Universal R16 Maj_16(A15, A14, A13)[31] lock when xA14[31] == 1.
    a15l, a15r = AL[15][31], AR[15][31]
    a14l, a14r = AL[14][31], AR[14][31]
    a13l, a13r = AL[13][31], AR[13][31]
    m16l, m16r = Maj16L[31], Maj16R[31]
    for x, y, z, m in ((a15l, a14l, a13l, m16l), (a15r, a14r, a13r, m16r)):
        c.add_clause([-x, -y, m])
        c.add_clause([-x, -z, m])
        c.add_clause([-y, -z, m])
        c.add_clause([x, y, -m])
        c.add_clause([x, z, -m])
        c.add_clause([y, z, -m])
    for s15 in (0, 1):
        for s13 in (0, 1):
            p = [
                -a15l if s15 else a15l,
                -a15r if s15 else a15r,
                -a13l if s13 else a13l,
                -a13r if s13 else a13r,
            ]
            if s15 == s13:
                c.add_clause(p + [-m16l, m16r])
                c.add_clause(p + [m16l, -m16r])
            else:
                c.add_clause(p + [a14l, a14r, m16l, m16r])
                c.add_clause(p + [-a14l, -a14r, m16l, m16r])
                c.add_clause(p + [a14l, a14r, -m16l, -m16r])
                c.add_clause(p + [-a14l, -a14r, -m16l, -m16r])

    return len(c.clauses) - before


def _build_fiber_headers(meta: Dict) -> List[str]:
    """Emit c fiber_meta + c fiber_trunk headers for libfiber_sha256_w79_voltron.so.

    Omits AL8..AR10 so trunks also stay compatible with older w79 builds that
    unconditionally enforced odd dE11. Wave-84 w79 respects req_odd=0 directly.
    """
    vm = meta["vars"]
    lines = [
        f"c fiber_meta cohort {meta['target']}",
        "c fiber_meta hw_a14_min 1",
        "c fiber_meta hw_a14_max 3",
        "c fiber_meta xa14_msb1 1",
        "c fiber_meta hw_e14_max 3",
        "c fiber_meta hw_e16_max 5",
        f"c fiber_meta hw_e15_max {meta['hw_e15_exact'] if meta['hw_e15_exact'] is not None else -1}",
        "c fiber_meta max_he12 32",
        "c fiber_meta min_e12_00 0",
        "c fiber_meta ctz_e12_max -1",
        f"c fiber_meta de16_exact {meta['de16_exact']}",
        f"c fiber_meta w17_xor4 {1 if meta['s14_neg_s12'] else 0}",
        f"c fiber_meta w16_b13 {meta['w16_b13'] if meta['w16_b13'] is not None else -1}",
    ]
    req = [
        ("AL14", vm["AL"]["14"]), ("AR14", vm["AR"]["14"]),
        ("AL15", vm["AL"]["15"]), ("AR15", vm["AR"]["15"]),
        ("AL16", vm["AL"]["16"]), ("AR16", vm["AR"]["16"]),
        ("AL17", vm["AL"]["17"]),
        ("EL15", vm["EL"]["15"]), ("ER15", vm["ER"]["15"]),
        ("EL16", vm["EL"]["16"]), ("ER16", vm["ER"]["16"]),
        ("EL17", vm["EL"]["17"]), ("ER17", vm["ER"]["17"]),
        ("WL17", vm["WL"]["17"]),
        ("EL12", vm["EL"]["12"]), ("ER12", vm["ER"]["12"]),
        ("EL14", vm["EL"]["14"]), ("ER14", vm["ER"]["14"]),
        ("WL16", vm["WL"]["16"]), ("WR16", vm["WR"]["16"]),
    ]
    for nm, bits in req:
        lines.append(f"c fiber_trunk {nm} " + " ".join(str(x) for x in bits))
    return lines


def build_b0b0_cnf(
    name: str,
    out_dir: Path,
    track: str,
    xe17_exact: int,
    de16_exact: int,
    xe16_exact: int,
    xe14_exact: int,
    hw_a15_exact: Optional[int] = 6,
    hw_e15_exact: Optional[int] = 2,
    hw_a14_set: Optional[Sequence[int]] = (1, 2, 3),
    xa10_b13_zero: bool = True,
    xa10_b22_zero: bool = False,
    xa14_msb1: bool = True,
    de11_b0: int = 0,
    de12_b0: int = 0,
    odd_de10: bool = True,
    s14_neg_s12: bool = True,
    w16_b13: Optional[int] = None,
    znew_9xor: bool = True,
    znew_9xor_mode: str = "compact48",
    guard_bit25: bool = True,
    with_qd14: bool = True,
    with_bridges: bool = True,
    with_v1v4: bool = False,
    with_fiber_headers: bool = False,
) -> Tuple[Path, Path, Dict]:
    if track not in ("z0", "zn"):
        raise ValueError(f"unsupported track: {track}")
    if track == "zn":
        da16_val = NEG_Z_NEW
        eff_w16_b13 = 0 if w16_b13 is None else w16_b13
        if eff_w16_b13 != 0:
            raise ValueError("Z_NEW requires w16[13]=0, w16[14]=1")
    else:
        da16_val = NEG_Z0
        eff_w16_b13 = w16_b13

    c = COMP.CompactQuotient4BPCnf()
    AL, AR, EL, ER, WL, WR = {}, {}, {}, {}, {}, {}
    dA_sym: Dict[int, List[int]] = {}
    dE_sym: Dict[int, List[int]] = {}

    AL[8], AR[8] = COMP.make_compact_xor_flip_pair(c, "A8", (31,))
    dA_sym[8] = c.reg_word("A8", AL[8], AR[8])
    c.q_lines.append("c q_map A 12 A8")
    for r in range(9, 18):
        if r == 11:
            AL[11] = AR[11] = c.word("A11")
        elif r == 16:
            if track == "zn":
                AL[16], AR[16] = make_znew_neg_pair(c, "A16")
            else:
                AL[16], AR[16] = COMP.make_compact_dual_zc(c, "A16", hflip=False)
        elif r == 17:
            AL[17] = AR[17] = c.word("A17")
        else:
            AL[r], AR[r] = c.word(f"A{r}L"), c.word(f"A{r}R")
        dA_sym[r] = c.reg_word(f"A{r}", AL[r], AR[r])
        c.q_lines.append(f"c q_map A {r+4} A{r}")
    c.eq(AL[17][31], AL[16][31])

    for r in range(12, 18):
        EL[r], ER[r] = c.word(f"E{r}L"), c.word(f"E{r}R")
        dE_sym[r] = c.reg_word(f"E{r}", EL[r], ER[r])
        c.q_lines.append(f"c q_map E {r+4} E{r}")

    pin_xor_exact(c, EL[17], ER[17], xe17_exact)
    pin_xor_exact(c, EL[16], ER[16], xe16_exact)
    c.eq_sum([EL[16]], [ER[16]], rhs_const=(-de16_exact) & M)
    pin_xor_exact(c, EL[14], ER[14], xe14_exact)
    c.add_clause([dE_sym[12][0] if de12_b0 else -dE_sym[12][0]])

    if xa10_b13_zero:
        c.eq(AL[10][13], AR[10][13])
    if xa10_b22_zero:
        c.eq(AL[10][22], AR[10][22])
    if hw_a14_set is not None:
        add_hw_in_set(c, dA_sym[14], hw_a14_set)
    if xa14_msb1:
        c.add_clause([-AL[14][31], -AR[14][31]])
        c.add_clause([AL[14][31], AR[14][31]])
    if hw_a15_exact is not None:
        add_hw_in_set(c, dA_sym[15], (hw_a15_exact,))
    if hw_e15_exact is not None:
        add_hw_in_set(c, dE_sym[15], (hw_e15_exact,))

    WL[17], WR[17] = COMP.make_compact_xor_flip_pair(c, "W17", (31,))
    c.reg_word("W17", WL[17], WR[17])
    c.q_lines.append("c q_map W 17 W17")
    if s14_neg_s12:
        c.add_xor_clauses([WL[17][1], WL[17][22], WL[17][24], WL[17][29]], 1)

    znew_9xor_clauses = 0
    if track == "zn":
        WL[16], WR[16] = COMP.make_compact_xor_flip_pair(c, "W16", ZNEW_W16_FLIP_BITS)
        c.add_clause([-WL[16][13]])
        c.add_clause([WL[16][14]])
        c.eq(WL[16][25], -WL[16][24])
        c.eq(WL[16][29], -WL[16][28])
        dW9L, dW9R = COMP.make_compact_parity_sign_word(
            c, "dW9_free", {28: -WL[16][28], 24: -WL[16][24], 13: -WL[16][13]}
        )
        c.reg_word("W16", WL[16], WR[16])
        c.q_lines.append("c q_map W 16 W16")

        s0_W16L, s0_W16R = s0_word_compact(c, WL[16]), s0_word_compact(c, WR[16])
        s0_W17L, s0_W17R = s0_word_compact(c, WL[17]), s0_word_compact(c, WR[17])
        for kind, out_nm, in_nm, oL, oR in (
            ("s0", "s0_W16", "W16", s0_W16L, s0_W16R),
            ("s0", "s0_W17", "W17", s0_W17L, s0_W17R),
        ):
            c.reg_word(out_nm, oL, oR)
            c.q_lines.append(f"c q_{kind} {out_nm} {in_nm}")
            ensure_sigma_direct(c, kind, out_nm, in_nm)

        for b, val in ZNEW_S0_TARGET_NEG:
            c.add_clause([s0_W16L[b] if val else -s0_W16L[b]])
        for b in (13, 24, 28):
            c.eq(s0_W17L[b], WL[16][b])

        if znew_9xor:
            znew_9xor_clauses = add_znew_9xor_zc_clauses(c, WL[16], mode=znew_9xor_mode)
    else:
        WL[16], WR[16] = COMP.make_compact_xor_flip_pair(c, "W16", Z0_W16_FLIP_BITS)
        if eff_w16_b13 is not None:
            c.add_clause([WL[16][13] if eff_w16_b13 else -WL[16][13]])
        dW9L, dW9R = COMP.make_compact_parity_sign_word(
            c, "dW9_free", {28: WL[16][28], 24: WL[16][24], 13: WL[16][13]}
        )
        c.reg_word("W16", WL[16], WR[16])
        c.q_lines.append("c q_map W 16 W16")

        s0_W16L, s0_W16R = s0_word_compact(c, WL[16]), s0_word_compact(c, WR[16])
        s0_W17L, s0_W17R = s0_word_compact(c, WL[17]), s0_word_compact(c, WR[17])
        for kind, out_nm, in_nm, oL, oR in (
            ("s0", "s0_W16", "W16", s0_W16L, s0_W16R),
            ("s0", "s0_W17", "W17", s0_W17L, s0_W17R),
        ):
            c.reg_word(out_nm, oL, oR)
            c.q_lines.append(f"c q_{kind} {out_nm} {in_nm}")
            ensure_sigma_direct(c, kind, out_nm, in_nm)

        for b, val in ((27, 1), (25, 0), (17, 1)):
            c.add_clause([s0_W16L[b] if val else -s0_W16L[b]])
        for b in (13, 24, 28):
            c.eq(s0_W17L[b], -WL[16][b])

    # Step 9
    S0_9L, S0_9R = c.S0_word(AL[8]), c.S0_word(AR[8])
    c.reg_word("S0_9", S0_9L, S0_9R)
    c.q_lines.append("c q_S0 S0_9 A8")
    c.ensure_bitslice_direct("S0", "S0_9", ("A8",))
    s6_e8, s20_e8, s25_e8 = c.var(), c.var(), c.var()
    S1_9L, S1_9R = COMP.make_compact_parity_sign_word(c, "S1_9", {6: s6_e8, 20: s20_e8, 25: s25_e8})
    flg31_s9 = c.var()
    Flg31L, Flg31R = COMP.make_compact_bit31_flag_word(c, "Flg31_s9", flg31_s9)
    c.eq_sum([AR[9], S0_9L, S1_9L, dW9L, Flg31L], [AL[9], S0_9R, S1_9R, dW9R, Flg31R])

    # Step 11 (dA11 == 0, dE11 == -dT2[11])
    S0_11L, S0_11R = c.S0_word(AL[10]), c.S0_word(AR[10])
    c.reg_word("S0_11", S0_11L, S0_11R)
    c.q_lines.append("c q_S0 S0_11 A10")
    c.ensure_bitslice_direct("S0", "S0_11", ("A10",))
    Maj_11L, Maj_11R = c.maj_word(AL[10], AL[9], AL[8]), c.maj_word(AR[10], AR[9], AR[8])
    c.reg_word("Maj_11", Maj_11L, Maj_11R)
    c.q_lines.append("c q_maj Maj_11 A10 A9 A8")
    c.ensure_bitslice_direct("maj", "Maj_11", ("A10", "A9", "A8"))
    c.add_xor_clauses([S0_11L[0], S0_11R[0], Maj_11L[0], Maj_11R[0]], de11_b0)

    # Step 12
    S0_12L, S0_12R = c.S0_word(AL[11]), c.S0_word(AR[11])
    c.reg_word("S0_12", S0_12L, S0_12R)
    c.q_lines.append("c q_S0 S0_12 A11")
    c.ensure_bitslice_direct("S0", "S0_12", ("A11",))
    Maj_12L, Maj_12R = c.maj_word(AL[11], AL[10], AL[9]), c.maj_word(AR[11], AR[10], AR[9])
    c.reg_word("Maj_12", Maj_12L, Maj_12R)
    c.q_lines.append("c q_maj Maj_12 A11 A10 A9")
    c.ensure_bitslice_direct("maj", "Maj_12", ("A11", "A10", "A9"))
    c.eq_sum([AL[12], AL[8]], [EL[12], S0_12L, Maj_12L])
    c.eq_sum([AR[12], AR[8]], [ER[12], S0_12R, Maj_12R])
    c.q_lines.append("c q_ae 12 A12 A8 E12 S0_12 Maj_12")

    # Steps 13..17
    Maj16L_ref: List[int] = []
    Maj16R_ref: List[int] = []
    for t in range(13, 18):
        S0L, S0R = c.S0_word(AL[t - 1]), c.S0_word(AR[t - 1])
        c.reg_word(f"S0_{t}", S0L, S0R)
        c.q_lines.append(f"c q_S0 S0_{t} A{t-1}")
        c.ensure_bitslice_direct("S0", f"S0_{t}", (f"A{t-1}",))
        MajL, MajR = c.maj_word(AL[t - 1], AL[t - 2], AL[t - 3]), c.maj_word(AR[t - 1], AR[t - 2], AR[t - 3])
        if t == 16:
            Maj16L_ref, Maj16R_ref = MajL, MajR
        c.reg_word(f"Maj_{t}", MajL, MajR)
        c.q_lines.append(f"c q_maj Maj_{t} A{t-1} A{t-2} A{t-3}")
        c.ensure_bitslice_direct("maj", f"Maj_{t}", (f"A{t-1}", f"A{t-2}", f"A{t-3}"))
        c.eq_sum([AL[t], AL[t - 4]], [EL[t], S0L, MajL])
        c.eq_sum([AR[t], AR[t - 4]], [ER[t], S0R, MajR])
        c.q_lines.append(f"c q_ae {t} A{t} A{t-4} E{t} S0_{t} Maj_{t}")

        if t >= 15:
            S1L, S1R = c.S1_word(EL[t - 1]), c.S1_word(ER[t - 1])
            c.reg_word(f"S1_{t}", S1L, S1R)
            c.q_lines.append(f"c q_S1 S1_{t} E{t-1}")
            c.ensure_bitslice_direct("S1", f"S1_{t}", (f"E{t-1}",))
            ChL, ChR = c.ch_word(EL[t - 1], EL[t - 2], EL[t - 3]), c.ch_word(ER[t - 1], ER[t - 2], ER[t - 3])
            c.reg_word(f"Ch_{t}", ChL, ChR)
            c.q_lines.append(f"c q_ch Ch_{t} E{t-1} E{t-2} E{t-3}")
            c.ensure_bitslice_direct("ch", f"Ch_{t}", (f"E{t-1}", f"E{t-2}", f"E{t-3}"))
            if t == 15:
                c.eq_sum([ER[15], S0_11R, Maj_11R, S1L, ChL], [EL[15], S0_11L, Maj_11L, S1R, ChR])
            else:
                c.eq_sum([EL[t]], [AL[t - 4], EL[t - 4], S1L, ChL, WL[t]], rhs_const=COMP.K40[t])
                c.eq_sum([ER[t]], [AR[t - 4], ER[t - 4], S1R, ChR, WR[t]], rhs_const=COMP.K40[t])
                c.q_lines.append(f"c q_ew {t} E{t} A{t-4} E{t-4} S1_{t} Ch_{t} {COMP.K40[t]:08x} W{t}")

    # Full 32-bit R14 (dW14 == 0), NO R13 in CNF, NO E12/E11 Sinz counters!
    S1_14L, S1_14R = c.S1_word(EL[13]), c.S1_word(ER[13])
    c.reg_word("S1_14", S1_14L, S1_14R)
    c.q_lines.append("c q_S1 S1_14 E13")
    c.ensure_bitslice_direct("S1", "S1_14", ("E13",))

    S0_10L, S0_10R = c.S0_word(AL[9]), c.S0_word(AR[9])
    c.reg_word("S0_10", S0_10L, S0_10R)
    c.q_lines.append("c q_S0 S0_10 A9")
    c.ensure_bitslice_direct("S0", "S0_10", ("A9",))

    e11L = c.word("b0b0_e11L")
    e11R = c.word("b0b0_e11R")
    A7 = c.word("b0b0_A7")
    c.reg_word("E11", e11L, e11R)
    c.reg_word("A7", A7, A7)
    c.eq_sum([e11R, S0_11R, Maj_11R], [e11L, S0_11L, Maj_11L])
    c.eq_sum([A7, AL[11]], [e11L, S0_11L, Maj_11L])
    c.q_lines.append("c q_delta w 11 +E11 +S0_11 +Maj_11")

    Ch_14L = c.ch_word(EL[13], EL[12], e11L)
    Ch_14R = c.ch_word(ER[13], ER[12], e11R)
    c.reg_word("Ch_14", Ch_14L, Ch_14R)
    c.q_lines.append("c q_ch Ch_14 E13 E12 E11")
    c.ensure_bitslice_direct("ch", "Ch_14", ("E13", "E12", "E11"))

    Maj_10L = c.maj_word(AL[9], AL[8], A7)
    Maj_10R = c.maj_word(AR[9], AR[8], A7)
    c.reg_word("Maj_10", Maj_10L, Maj_10R)
    c.q_lines.append("c q_maj Maj_10 A9 A8 A7")
    c.ensure_bitslice_direct("maj", "Maj_10", ("A9", "A8", "A7"))

    c.eq_sum(
        [ER[14], AL[10], AL[10], S0_10R, S1_14L, Ch_14L, Maj_10R],
        [EL[14], AR[10], AR[10], S0_10L, S1_14R, Ch_14R, Maj_10L],
    )
    if with_qd14:
        c.q_lines.append(QD14_LINE)

    if odd_de10:
        c.add_xor_clauses(
            [AL[10][0], AR[10][0], S0_10L[0], S0_10R[0], Maj_10L[0], Maj_10R[0]],
            1,
        )

    # Step 18 (dA18=H32, dE18=0, dW18=0)
    S1_18L, S1_18R = c.S1_word(EL[17]), c.S1_word(ER[17])
    Ch_18L, Ch_18R = c.ch_word(EL[17], EL[16], EL[15]), c.ch_word(ER[17], ER[16], ER[15])
    c.reg_word("S1_18", S1_18L, S1_18R)
    c.q_lines.append("c q_S1 S1_18 E17")
    c.ensure_bitslice_direct("S1", "S1_18", ("E17",))
    c.reg_word("Ch_18", Ch_18L, Ch_18R)
    c.q_lines.append("c q_ch Ch_18 E17 E16 E15")
    c.ensure_bitslice_direct("ch", "Ch_18", ("E17", "E16", "E15"))
    S0_18 = c.S0_word(AL[17])
    Maj_18L, Maj_18R = c.maj_word(AL[17], AL[16], AL[15]), c.maj_word(AR[17], AR[16], AR[15])
    c.reg_word("S0_18", S0_18, S0_18)
    c.q_lines.append("c q_S0 S0_18 A17")
    c.ensure_bitslice_direct("S0", "S0_18", ("A17",))
    c.reg_word("Maj_18", Maj_18L, Maj_18R)
    c.q_lines.append("c q_maj Maj_18 A17 A16 A15")
    c.ensure_bitslice_direct("maj", "Maj_18", ("A17", "A16", "A15"))
    c.eq_sum([AR[14], ER[14], S1_18R, Ch_18R], [AL[14], EL[14], S1_18L, Ch_18L])
    c.eq_sum([Maj_18R, AL[14]], [Maj_18L, AR[14]], rhs_const=H)
    c.eq_sum([ER[14], S1_18R, Ch_18R, Maj_18R], [EL[14], S1_18L, Ch_18L, Maj_18L], rhs_const=H)

    # Steps 19..21 (dE19=Y0, dE20=dA16, dE22=H32)
    E18s = c.word("E18_sel")
    c.reg_word("E18_sel", E18s, E18s)
    E19L, E19R = COMP.make_compact_xor_flip_pair(c, "E19_s", (6, 20))
    c.reg_word("E19_s", E19L, E19R)
    if track == "zn":
        E20L, E20R = make_znew_neg_pair(c, "E20_s")
    else:
        E20L, E20R = COMP.make_compact_dual_zc(c, "E20_s", hflip=False)
    c.reg_word("E20_s", E20L, E20R)
    S1_20L, S1_20R = c.S1_word(E20L), c.S1_word(E20R)
    c.reg_word("S1_20s", S1_20L, S1_20R)
    c.q_lines.append("c q_S1 S1_20s E20_s")
    c.ensure_bitslice_direct("S1", "S1_20s", ("E20_s",))
    Ch21L, Ch21R = c.ch_word(E20L, E19L, E18s), c.ch_word(E20R, E19R, E18s)
    c.reg_word("Ch21s", Ch21L, Ch21R)
    c.q_lines.append("c q_ch Ch21s E20_s E19_s E18_sel")
    c.ensure_bitslice_direct("ch", "Ch21s", ("E20_s", "E19_s", "E18_sel"))
    c.eq_sum([ER[17], S1_20R, Ch21R], [EL[17], S1_20L, Ch21L])
    c.q_lines.append("c q_delta w 17 +E17 +S1_20s +Ch21s")
    S1_19L, S1_19R = c.S1_word(E19L), c.S1_word(E19R)
    c.reg_word("S1_19s", S1_19L, S1_19R)
    c.q_lines.append("c q_S1 S1_19s E19_s")
    c.ensure_bitslice_direct("S1", "S1_19s", ("E19_s",))
    Ch20L, Ch20R = c.ch_word(E19L, E18s, EL[17]), c.ch_word(E19R, E18s, ER[17])
    c.reg_word("Ch20s", Ch20L, Ch20R)
    c.q_lines.append("c q_ch Ch20s E19_s E18_sel E17")
    c.ensure_bitslice_direct("ch", "Ch20s", ("E19_s", "E18_sel", "E17"))
    c.eq_sum([ER[16], S1_19R, Ch20R], [EL[16], S1_19L, Ch20L])
    c.q_lines.append("c q_delta w 16 +E16 +S1_19s +Ch20s")
    s9_v, s18_v, s29_v = c.var(), c.var(), c.var()
    S0dL, S0dR = COMP.make_compact_parity_sign_word(c, "S0d18", {9: s9_v, 18: s18_v, 29: s29_v})
    Ch19L, Ch19R = c.ch_word(E18s, EL[17], EL[16]), c.ch_word(E18s, ER[17], ER[16])
    c.reg_word("Ch19s", Ch19L, Ch19R)
    c.q_lines.append("c q_ch Ch19s E18_sel E17 E16")
    c.ensure_bitslice_direct("ch", "Ch19s", ("E18_sel", "E17", "E16"))
    c.eq_sum([AR[15], E19L, S0dL], [AL[15], E19R, S0dR])
    c.eq_sum([ER[15], Ch19R, S0dR], [EL[15], Ch19L, S0dL])
    c.q_lines.extend([
        "c q_delta w 15 +A15 -E19_s -S0d18",
        "c q_delta w 15 +E15 +Ch19s +S0d18",
        "c q_delta w 15 +A15 +E15 +Ch19s -E19_s",
    ])
    if guard_bit25:
        add_e18z_guards_exact(c, AL[14], AL[15], AL[16], AL[17], guard_bit25=True)

    v1v4_clauses = 0
    if with_v1v4:
        v1v4_clauses = _add_universal_v1v4_b0b0_guards(
            c, AL, AR, EL, ER, WL, WR, Maj16L_ref, Maj16R_ref, e11L, e11R,
            xe16_exact, xe14_exact, track,
        )

    reg_const_word(c, "C_H", H)
    reg_const_word(c, "C_DA16", da16_val)
    c.q_lines.extend([
        "c q_delta w 9 +A9 -S0_9 -S1_9 -dW9_free -Flg31_s9",
        "c q_delta w 16 +W16 -dW9_free",
        "c q_delta w 17 +W17 -C_H",
        "c q_delta w 16 +A16 -C_DA16",
        "c q_delta w 31 +s0_W16 -C_DA16",
        "c q_delta w 32 +s0_W17 +dW9_free",
        "c q_delta w 15 +E15 +S0_11 +Maj_11 -S1_15 -Ch_15",
        "c q_delta D 11 +A15 -S0_15 -Maj_15 +S0_11 +Maj_11 -S1_15 -Ch_15",
        "c q_delta w 20 +E20_s -C_DA16",
    ])

    def sym_A(r: int) -> Optional[str]:
        if r in (11, 17):
            return None
        if r in (8, 18):
            return "C_H"
        if r == 16:
            return "C_DA16"
        return f"A{r}"

    def sym_E(r: int) -> Optional[str]:
        return None if r == 18 else f"E{r}"

    def sym_W(r: int) -> Optional[str]:
        return "W16" if r == 16 else ("C_H" if r == 17 else None)

    def add_qd(kind: str, step: int, terms: Sequence[Tuple[str, Optional[str]]]) -> None:
        toks = [f"{s}{n}" for s, n in terms if n is not None]
        if len(toks) >= 2:
            c.q_lines.append(f"c q_delta {kind} {step} " + " ".join(toks))

    add_qd("7", 12, [("+", "A12"), ("+", "C_H"), ("-", "E12"), ("-", "Maj_12")])
    for t in range(13, 19):
        has_s0 = (t - 1) not in (11, 17)
        add_qd("7", t, [("+", sym_A(t)), ("+", sym_A(t - 4)), ("-", sym_E(t)),
                        ("-", f"S0_{t}" if has_s0 else None), ("-", f"Maj_{t}")])
        if t in (16, 17, 18):
            add_qd("7", t, [("+", sym_E(t)), ("-", sym_A(t - 4)), ("-", sym_E(t - 4)),
                            ("-", f"S1_{t}"), ("-", f"Ch_{t}"), ("-", sym_W(t))])
            add_qd("7", t, [("+", sym_E(t - 4)), ("+", f"S1_{t}"), ("+", f"Ch_{t}"), ("+", sym_W(t)),
                            ("+", f"S0_{t}" if has_s0 else None), ("+", f"Maj_{t}"), ("-", sym_A(t))])

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_p = out_dir / f"{name}_raw.cnf"
    c.write_with_q(raw_p, order=39, state_steps=19)
    comments, nvars, clauses, _ = COMP.parse_cnf(raw_p)
    prop_u = COMP.extract_propositional_xor_units(clauses)
    base_cnf = out_dir / f"{name}.cnf"
    COMP.write_cnf(base_cnf, comments, nvars, clauses + [(u,) for u in prop_u])
    raw_p.unlink()

    if with_bridges:
        nv, nc, nbr = inject_cross4_bridges(base_cnf)
    else:
        nv, nc, nbr = nvars, len(clauses) + len(prop_u), 0

    vmap: Dict[str, Dict[str, List[int]]] = {k: {} for k in ("AL", "AR", "EL", "ER", "WL", "WR")}
    for r in range(8, 18):
        vmap["AL"][str(r)], vmap["AR"][str(r)] = c.q_pos_words[f"A{r}"][:2]
    for r in range(12, 18):
        vmap["EL"][str(r)], vmap["ER"][str(r)] = c.q_pos_words[f"E{r}"][:2]
    for r in (16, 17):
        vmap["WL"][str(r)], vmap["WR"][str(r)] = c.q_pos_words[f"W{r}"][:2]
    vmap["EL"]["11"], vmap["ER"]["11"] = e11L, e11R

    meta = {
        "builder": "CH18V31_B0B0_WAVE84",
        "target": name,
        "track": track,
        "dA16": f"0x{da16_val:08x}",
        "xW16": "0x33006000" if track == "zn" else "0x11002000",
        "w16_b13": eff_w16_b13,
        "w16_b14": 1 if track == "zn" else None,
        "znew_9xor": bool(track == "zn" and znew_9xor),
        "znew_9xor_mode": znew_9xor_mode if (track == "zn" and znew_9xor) else None,
        "znew_9xor_clauses": znew_9xor_clauses,
        "xe17_exact": f"0x{xe17_exact:08x}",
        "de16_exact": f"0x{de16_exact:08x}",
        "xe16_exact": f"0x{xe16_exact:08x}",
        "xe14_exact": f"0x{xe14_exact:08x}",
        "hw_a15_exact": hw_a15_exact,
        "hw_e15_exact": hw_e15_exact,
        "hw_a14_set": list(hw_a14_set) if hw_a14_set is not None else None,
        "xa10_b13_zero": xa10_b13_zero,
        "xa10_b22_zero": xa10_b22_zero,
        "xa14_msb1": xa14_msb1,
        "de11_b0": de11_b0,
        "de12_b0": de12_b0,
        "odd_de10": odd_de10,
        "s14_neg_s12": s14_neg_s12,
        "with_qd14": with_qd14,
        "with_v1v4": with_v1v4,
        "v1v4_clauses": v1v4_clauses,
        "with_fiber_headers": with_fiber_headers,
        "r13_in_cnf": False,
        "e12_sinz_in_cnf": False,
        "e11_sinz_in_cnf": False,
        "cross4_bridges": nbr,
        "nvars": nv,
        "nclauses": nc,
        "vars": vmap,
    }

    if with_fiber_headers:
        comments2, nv2, cls2, _ = COMP.parse_cnf(base_cnf)
        fhdrs = _build_fiber_headers(meta)
        COMP.write_cnf(base_cnf, list(comments2) + fhdrs, nv2, cls2)

    meta_p = out_dir / f"{name}.meta.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")
    return base_cnf, meta_p, meta


def build_wave84(
    name: str,
    out_dir: Path,
    track: str = "z0",
    xe17_exact: Optional[int] = 0x01087801,
    de16_exact: Optional[int] = 0xFFFFE202,
    xe16_exact: Optional[int] = None,
    xe14_exact: Optional[int] = 0x14,
    de11_b0: Optional[int] = 0,
    de12_b0: Optional[int] = 0,
    odd_de10: bool = False,
    gold18: bool = False,
    hw_e11_max: Optional[int] = None,
    hw_a10_set: Optional[Sequence[int]] = None,
    hw_a14_set: Optional[Sequence[int]] = (1, 2, 3),
    xa14_msb1: bool = True,
    hw_a15_set: Optional[Sequence[int]] = (7, 8, 9),
    hw_e15_set: Optional[Sequence[int]] = (4,),
    hw_e16_set: Optional[Sequence[int]] = None,
    w16_b13: Optional[int] = None,
    znew_9xor: bool = True,
    znew_9xor_mode: str = "compact48",
    add_w17_xor4: bool = False,
    guard_bit25: bool = True,
    with_e10_word: bool = False,
    with_bridges: bool = True,
    allow_unsat_trap: bool = False,
) -> Tuple[Path, Path, Dict]:
    if track not in ("z0", "zn"):
        raise ValueError(f"unsupported track: {track}")
    if (
        not allow_unsat_trap
        and track == "z0"
        and xe17_exact in UNSAT_TRAP_XE17
        and de16_exact == UNSAT_TRAP_DE16
    ):
        raise ValueError(
            f"Refusing proven-UNSAT Z_0 trap: xE17=0x{xe17_exact:08x} + dE16=0x{de16_exact:08x}"
        )

    eff_hw_e11_max = 18 if (gold18 and hw_e11_max is None) else hw_e11_max
    if track == "zn":
        da16_val = NEG_Z_NEW
        eff_w16_b13 = 0 if w16_b13 is None else w16_b13
        if eff_w16_b13 != 0:
            raise ValueError("CH18V30_ZN requires w16[13]=0, w16[14]=1")
    else:
        da16_val = NEG_Z0
        if w16_b13 is None:
            eff_w16_b13 = ((de16_exact >> 13) & 1) if de16_exact is not None else None
        else:
            eff_w16_b13 = w16_b13

    c = COMP.CompactQuotient4BPCnf()
    AL, AR, EL, ER, WL, WR = {}, {}, {}, {}, {}, {}
    dA_sym: Dict[int, List[int]] = {}
    dE_sym: Dict[int, List[int]] = {}

    AL[8], AR[8] = COMP.make_compact_xor_flip_pair(c, "A8", (31,))
    dA_sym[8] = c.reg_word("A8", AL[8], AR[8])
    c.q_lines.append("c q_map A 12 A8")
    for r in range(9, 18):
        if r == 11:
            AL[11] = AR[11] = c.word("A11")
        elif r == 16:
            if track == "zn":
                AL[16], AR[16] = make_znew_neg_pair(c, "A16")
            else:
                AL[16], AR[16] = COMP.make_compact_dual_zc(c, "A16", hflip=False)
        elif r == 17:
            AL[17] = AR[17] = c.word("A17")
        else:
            AL[r], AR[r] = c.word(f"A{r}L"), c.word(f"A{r}R")
        dA_sym[r] = c.reg_word(f"A{r}", AL[r], AR[r])
        c.q_lines.append(f"c q_map A {r+4} A{r}")
    c.eq(AL[17][31], AL[16][31])

    for r in range(12, 18):
        EL[r], ER[r] = c.word(f"E{r}L"), c.word(f"E{r}R")
        dE_sym[r] = c.reg_word(f"E{r}", EL[r], ER[r])
        c.q_lines.append(f"c q_map E {r+4} E{r}")

    if xe17_exact is not None:
        pin_xor_exact(c, EL[17], ER[17], xe17_exact)
    if xe16_exact is not None:
        pin_xor_exact(c, EL[16], ER[16], xe16_exact)
    if de16_exact is not None:
        c.eq_sum([EL[16]], [ER[16]], rhs_const=(-de16_exact) & M)
    if xe14_exact is not None:
        pin_xor_exact(c, EL[14], ER[14], xe14_exact)
    if de12_b0 is not None:
        c.add_clause([dE_sym[12][0] if de12_b0 else -dE_sym[12][0]])

    if hw_a10_set is not None:
        add_hw_in_set(c, dA_sym[10], hw_a10_set)
    if hw_a14_set is not None:
        add_hw_in_set(c, dA_sym[14], hw_a14_set)
    if xa14_msb1:
        c.add_clause([-AL[14][31], -AR[14][31]])
        c.add_clause([AL[14][31], AR[14][31]])
    if hw_a15_set is not None:
        add_hw_in_set(c, dA_sym[15], hw_a15_set)
    if hw_e15_set is not None:
        add_hw_in_set(c, dE_sym[15], hw_e15_set)
    if hw_e16_set is not None:
        add_hw_in_set(c, dE_sym[16], hw_e16_set)

    WL[17], WR[17] = COMP.make_compact_xor_flip_pair(c, "W17", (31,))
    c.reg_word("W17", WL[17], WR[17])
    c.q_lines.append("c q_map W 17 W17")
    if add_w17_xor4:
        c.add_xor_clauses([WL[17][1], WL[17][22], WL[17][24], WL[17][29]], 1)

    znew_9xor_clauses = 0
    if track == "zn":
        WL[16], WR[16] = COMP.make_compact_xor_flip_pair(c, "W16", ZNEW_W16_FLIP_BITS)
        c.add_clause([-WL[16][13]])
        c.add_clause([WL[16][14]])
        c.eq(WL[16][25], -WL[16][24])
        c.eq(WL[16][29], -WL[16][28])
        dW9L, dW9R = COMP.make_compact_parity_sign_word(
            c, "dW9_free", {28: -WL[16][28], 24: -WL[16][24], 13: -WL[16][13]}
        )
        c.reg_word("W16", WL[16], WR[16])
        c.q_lines.append("c q_map W 16 W16")

        s0_W16L, s0_W16R = s0_word_compact(c, WL[16]), s0_word_compact(c, WR[16])
        s0_W17L, s0_W17R = s0_word_compact(c, WL[17]), s0_word_compact(c, WR[17])
        for kind, out_nm, in_nm, oL, oR in (
            ("s0", "s0_W16", "W16", s0_W16L, s0_W16R),
            ("s0", "s0_W17", "W17", s0_W17L, s0_W17R),
        ):
            c.reg_word(out_nm, oL, oR)
            c.q_lines.append(f"c q_{kind} {out_nm} {in_nm}")
            ensure_sigma_direct(c, kind, out_nm, in_nm)

        for b, val in ZNEW_S0_TARGET_NEG:
            c.add_clause([s0_W16L[b] if val else -s0_W16L[b]])
        for b in (13, 24, 28):
            c.eq(s0_W17L[b], WL[16][b])

        if znew_9xor:
            znew_9xor_clauses = add_znew_9xor_zc_clauses(c, WL[16], mode=znew_9xor_mode)
    else:
        WL[16], WR[16] = COMP.make_compact_xor_flip_pair(c, "W16", Z0_W16_FLIP_BITS)
        if eff_w16_b13 is not None:
            c.add_clause([WL[16][13] if eff_w16_b13 else -WL[16][13]])
        dW9L, dW9R = COMP.make_compact_parity_sign_word(
            c, "dW9_free", {28: WL[16][28], 24: WL[16][24], 13: WL[16][13]}
        )
        c.reg_word("W16", WL[16], WR[16])
        c.q_lines.append("c q_map W 16 W16")

        s0_W16L, s0_W16R = s0_word_compact(c, WL[16]), s0_word_compact(c, WR[16])
        s0_W17L, s0_W17R = s0_word_compact(c, WL[17]), s0_word_compact(c, WR[17])
        for kind, out_nm, in_nm, oL, oR in (
            ("s0", "s0_W16", "W16", s0_W16L, s0_W16R),
            ("s0", "s0_W17", "W17", s0_W17L, s0_W17R),
        ):
            c.reg_word(out_nm, oL, oR)
            c.q_lines.append(f"c q_{kind} {out_nm} {in_nm}")
            ensure_sigma_direct(c, kind, out_nm, in_nm)

        for b, val in ((27, 1), (25, 0), (17, 1)):
            c.add_clause([s0_W16L[b] if val else -s0_W16L[b]])
        for b in (13, 24, 28):
            c.eq(s0_W17L[b], -WL[16][b])

    S0_9L, S0_9R = c.S0_word(AL[8]), c.S0_word(AR[8])
    c.reg_word("S0_9", S0_9L, S0_9R)
    c.q_lines.append("c q_S0 S0_9 A8")
    c.ensure_bitslice_direct("S0", "S0_9", ("A8",))
    s6_e8, s20_e8, s25_e8 = c.var(), c.var(), c.var()
    S1_9L, S1_9R = COMP.make_compact_parity_sign_word(c, "S1_9", {6: s6_e8, 20: s20_e8, 25: s25_e8})
    flg31_s9 = c.var()
    Flg31L, Flg31R = COMP.make_compact_bit31_flag_word(c, "Flg31_s9", flg31_s9)
    c.eq_sum([AR[9], S0_9L, S1_9L, dW9L, Flg31L], [AL[9], S0_9R, S1_9R, dW9R, Flg31R])

    S0_11L, S0_11R = c.S0_word(AL[10]), c.S0_word(AR[10])
    c.reg_word("S0_11", S0_11L, S0_11R)
    c.q_lines.append("c q_S0 S0_11 A10")
    c.ensure_bitslice_direct("S0", "S0_11", ("A10",))
    Maj_11L, Maj_11R = c.maj_word(AL[10], AL[9], AL[8]), c.maj_word(AR[10], AR[9], AR[8])
    c.reg_word("Maj_11", Maj_11L, Maj_11R)
    c.q_lines.append("c q_maj Maj_11 A10 A9 A8")
    c.ensure_bitslice_direct("maj", "Maj_11", ("A10", "A9", "A8"))
    if de11_b0 is not None:
        c.add_xor_clauses([S0_11L[0], S0_11R[0], Maj_11L[0], Maj_11R[0]], de11_b0)

    S0_12L, S0_12R = c.S0_word(AL[11]), c.S0_word(AR[11])
    c.reg_word("S0_12", S0_12L, S0_12R)
    c.q_lines.append("c q_S0 S0_12 A11")
    c.ensure_bitslice_direct("S0", "S0_12", ("A11",))
    Maj_12L, Maj_12R = c.maj_word(AL[11], AL[10], AL[9]), c.maj_word(AR[11], AR[10], AR[9])
    c.reg_word("Maj_12", Maj_12L, Maj_12R)
    c.q_lines.append("c q_maj Maj_12 A11 A10 A9")
    c.ensure_bitslice_direct("maj", "Maj_12", ("A11", "A10", "A9"))
    c.eq_sum([AL[12], AL[8]], [EL[12], S0_12L, Maj_12L])
    c.eq_sum([AR[12], AR[8]], [ER[12], S0_12R, Maj_12R])
    c.q_lines.append("c q_ae 12 A12 A8 E12 S0_12 Maj_12")

    for t in range(13, 18):
        S0L, S0R = c.S0_word(AL[t - 1]), c.S0_word(AR[t - 1])
        c.reg_word(f"S0_{t}", S0L, S0R)
        c.q_lines.append(f"c q_S0 S0_{t} A{t-1}")
        c.ensure_bitslice_direct("S0", f"S0_{t}", (f"A{t-1}",))
        MajL, MajR = c.maj_word(AL[t - 1], AL[t - 2], AL[t - 3]), c.maj_word(AR[t - 1], AR[t - 2], AR[t - 3])
        c.reg_word(f"Maj_{t}", MajL, MajR)
        c.q_lines.append(f"c q_maj Maj_{t} A{t-1} A{t-2} A{t-3}")
        c.ensure_bitslice_direct("maj", f"Maj_{t}", (f"A{t-1}", f"A{t-2}", f"A{t-3}"))
        c.eq_sum([AL[t], AL[t - 4]], [EL[t], S0L, MajL])
        c.eq_sum([AR[t], AR[t - 4]], [ER[t], S0R, MajR])
        c.q_lines.append(f"c q_ae {t} A{t} A{t-4} E{t} S0_{t} Maj_{t}")

        if t >= 15:
            S1L, S1R = c.S1_word(EL[t - 1]), c.S1_word(ER[t - 1])
            c.reg_word(f"S1_{t}", S1L, S1R)
            c.q_lines.append(f"c q_S1 S1_{t} E{t-1}")
            c.ensure_bitslice_direct("S1", f"S1_{t}", (f"E{t-1}",))
            ChL, ChR = c.ch_word(EL[t - 1], EL[t - 2], EL[t - 3]), c.ch_word(ER[t - 1], ER[t - 2], ER[t - 3])
            c.reg_word(f"Ch_{t}", ChL, ChR)
            c.q_lines.append(f"c q_ch Ch_{t} E{t-1} E{t-2} E{t-3}")
            c.ensure_bitslice_direct("ch", f"Ch_{t}", (f"E{t-1}", f"E{t-2}", f"E{t-3}"))
            if t == 15:
                c.eq_sum([ER[15], S0_11R, Maj_11R, S1L, ChL], [EL[15], S0_11L, Maj_11L, S1R, ChR])
            else:
                c.eq_sum([EL[t]], [AL[t - 4], EL[t - 4], S1L, ChL, WL[t]], rhs_const=COMP.K40[t])
                c.eq_sum([ER[t]], [AR[t - 4], ER[t - 4], S1R, ChR, WR[t]], rhs_const=COMP.K40[t])
                c.q_lines.append(f"c q_ew {t} E{t} A{t-4} E{t-4} S1_{t} Ch_{t} {COMP.K40[t]:08x} W{t}")

    S1_14L, S1_14R = c.S1_word(EL[13]), c.S1_word(ER[13])
    c.reg_word("S1_14", S1_14L, S1_14R)
    c.q_lines.append("c q_S1 S1_14 E13")
    c.ensure_bitslice_direct("S1", "S1_14", ("E13",))

    S0_10L, S0_10R = c.S0_word(AL[9]), c.S0_word(AR[9])
    c.reg_word("S0_10", S0_10L, S0_10R)
    c.q_lines.append("c q_S0 S0_10 A9")
    c.ensure_bitslice_direct("S0", "S0_10", ("A9",))

    e11L = c.word("w84_e11L")
    e11R = c.word("w84_e11R")
    A7 = c.word("w84_A7")
    c.reg_word("E11", e11L, e11R)
    c.reg_word("A7", A7, A7)
    c.eq_sum([e11R, S0_11R, Maj_11R], [e11L, S0_11L, Maj_11L])
    c.eq_sum([A7, AL[11]], [e11L, S0_11L, Maj_11L])
    c.q_lines.append("c q_delta w 11 +E11 +S0_11 +Maj_11")

    Ch_14L = c.ch_word(EL[13], EL[12], e11L)
    Ch_14R = c.ch_word(ER[13], ER[12], e11R)
    c.reg_word("Ch_14", Ch_14L, Ch_14R)
    c.q_lines.append("c q_ch Ch_14 E13 E12 E11")
    c.ensure_bitslice_direct("ch", "Ch_14", ("E13", "E12", "E11"))

    Maj_10L = c.maj_word(AL[9], AL[8], A7)
    Maj_10R = c.maj_word(AR[9], AR[8], A7)
    c.reg_word("Maj_10", Maj_10L, Maj_10R)
    c.q_lines.append("c q_maj Maj_10 A9 A8 A7")
    c.ensure_bitslice_direct("maj", "Maj_10", ("A9", "A8", "A7"))

    c.eq_sum(
        [ER[14], AL[10], AL[10], S0_10R, S1_14L, Ch_14L, Maj_10R],
        [EL[14], AR[10], AR[10], S0_10L, S1_14R, Ch_14R, Maj_10L],
    )
    c.q_lines.append(QD14_W_LINE)

    extra_vars_info: Dict[str, List[int]] = {"e11L": e11L, "e11R": e11R, "A7": A7}
    if with_e10_word:
        e10L = c.word("w84_e10L")
        e10R = c.word("w84_e10R")
        dE10_sym = c.reg_word("E10", e10L, e10R)
        c.eq_sum([e10R, AL[10], S0_10R, Maj_10R], [e10L, AR[10], S0_10L, Maj_10L])
        c.q_lines.append("c q_delta w 10 +E10 -A10 +S0_10 +Maj_10")
        extra_vars_info["e10L"] = e10L
        extra_vars_info["e10R"] = e10R
        if odd_de10:
            c.add_clause([dE10_sym[0]])
    elif odd_de10:
        c.add_xor_clauses(
            [AL[10][0], AR[10][0], S0_10L[0], S0_10R[0], Maj_10L[0], Maj_10R[0]],
            1,
        )

    S1_18L, S1_18R = c.S1_word(EL[17]), c.S1_word(ER[17])
    Ch_18L, Ch_18R = c.ch_word(EL[17], EL[16], EL[15]), c.ch_word(ER[17], ER[16], ER[15])
    c.reg_word("S1_18", S1_18L, S1_18R)
    c.q_lines.append("c q_S1 S1_18 E17")
    c.ensure_bitslice_direct("S1", "S1_18", ("E17",))
    c.reg_word("Ch_18", Ch_18L, Ch_18R)
    c.q_lines.append("c q_ch Ch_18 E17 E16 E15")
    c.ensure_bitslice_direct("ch", "Ch_18", ("E17", "E16", "E15"))
    S0_18 = c.S0_word(AL[17])
    Maj_18L, Maj_18R = c.maj_word(AL[17], AL[16], AL[15]), c.maj_word(AR[17], AR[16], AR[15])
    c.reg_word("S0_18", S0_18, S0_18)
    c.q_lines.append("c q_S0 S0_18 A17")
    c.ensure_bitslice_direct("S0", "S0_18", ("A17",))
    c.reg_word("Maj_18", Maj_18L, Maj_18R)
    c.q_lines.append("c q_maj Maj_18 A17 A16 A15")
    c.ensure_bitslice_direct("maj", "Maj_18", ("A17", "A16", "A15"))
    c.eq_sum([AR[14], ER[14], S1_18R, Ch_18R], [AL[14], EL[14], S1_18L, Ch_18L])
    c.eq_sum([Maj_18R, AL[14]], [Maj_18L, AR[14]], rhs_const=H)
    c.eq_sum([ER[14], S1_18R, Ch_18R, Maj_18R], [EL[14], S1_18L, Ch_18L, Maj_18L], rhs_const=H)

    E18s = c.word("E18_sel")
    c.reg_word("E18_sel", E18s, E18s)
    E19L, E19R = COMP.make_compact_xor_flip_pair(c, "E19_s", (6, 20))
    c.reg_word("E19_s", E19L, E19R)
    if track == "zn":
        E20L, E20R = make_znew_neg_pair(c, "E20_s")
    else:
        E20L, E20R = COMP.make_compact_dual_zc(c, "E20_s", hflip=False)
    c.reg_word("E20_s", E20L, E20R)
    S1_20L, S1_20R = c.S1_word(E20L), c.S1_word(E20R)
    c.reg_word("S1_20s", S1_20L, S1_20R)
    c.q_lines.append("c q_S1 S1_20s E20_s")
    c.ensure_bitslice_direct("S1", "S1_20s", ("E20_s",))
    Ch21L, Ch21R = c.ch_word(E20L, E19L, E18s), c.ch_word(E20R, E19R, E18s)
    c.reg_word("Ch21s", Ch21L, Ch21R)
    c.q_lines.append("c q_ch Ch21s E20_s E19_s E18_sel")
    c.ensure_bitslice_direct("ch", "Ch21s", ("E20_s", "E19_s", "E18_sel"))
    c.eq_sum([ER[17], S1_20R, Ch21R], [EL[17], S1_20L, Ch21L])
    c.q_lines.append("c q_delta w 17 +E17 +S1_20s +Ch21s")
    S1_19L, S1_19R = c.S1_word(E19L), c.S1_word(E19R)
    c.reg_word("S1_19s", S1_19L, S1_19R)
    c.q_lines.append("c q_S1 S1_19s E19_s")
    c.ensure_bitslice_direct("S1", "S1_19s", ("E19_s",))
    Ch20L, Ch20R = c.ch_word(E19L, E18s, EL[17]), c.ch_word(E19R, E18s, ER[17])
    c.reg_word("Ch20s", Ch20L, Ch20R)
    c.q_lines.append("c q_ch Ch20s E19_s E18_sel E17")
    c.ensure_bitslice_direct("ch", "Ch20s", ("E19_s", "E18_sel", "E17"))
    c.eq_sum([ER[16], S1_19R, Ch20R], [EL[16], S1_19L, Ch20L])
    c.q_lines.append("c q_delta w 16 +E16 +S1_19s +Ch20s")
    s9_v, s18_v, s29_v = c.var(), c.var(), c.var()
    S0dL, S0dR = COMP.make_compact_parity_sign_word(c, "S0d18", {9: s9_v, 18: s18_v, 29: s29_v})
    Ch19L, Ch19R = c.ch_word(E18s, EL[17], EL[16]), c.ch_word(E18s, ER[17], ER[16])
    c.reg_word("Ch19s", Ch19L, Ch19R)
    c.q_lines.append("c q_ch Ch19s E18_sel E17 E16")
    c.ensure_bitslice_direct("ch", "Ch19s", ("E18_sel", "E17", "E16"))
    c.eq_sum([AR[15], E19L, S0dL], [AL[15], E19R, S0dR])
    c.eq_sum([ER[15], Ch19R, S0dR], [EL[15], Ch19L, S0dL])
    c.q_lines.extend([
        "c q_delta w 15 +A15 -E19_s -S0d18",
        "c q_delta w 15 +E15 +Ch19s +S0d18",
        "c q_delta w 15 +A15 +E15 +Ch19s -E19_s",
    ])
    if guard_bit25:
        add_e18z_guards_exact(c, AL[14], AL[15], AL[16], AL[17], guard_bit25=True)

    reg_const_word(c, "C_H", H)
    reg_const_word(c, "C_DA16", da16_val)
    c.q_lines.extend([
        "c q_delta w 9 +A9 -S0_9 -S1_9 -dW9_free -Flg31_s9",
        "c q_delta w 16 +W16 -dW9_free",
        "c q_delta w 17 +W17 -C_H",
        "c q_delta w 16 +A16 -C_DA16",
        "c q_delta w 31 +s0_W16 -C_DA16",
        "c q_delta w 32 +s0_W17 +dW9_free",
        "c q_delta w 15 +E15 +S0_11 +Maj_11 -S1_15 -Ch_15",
        "c q_delta D 11 +A15 -S0_15 -Maj_15 +S0_11 +Maj_11 -S1_15 -Ch_15",
        "c q_delta w 20 +E20_s -C_DA16",
    ])

    def sym_A(r: int) -> Optional[str]:
        if r in (11, 17):
            return None
        if r in (8, 18):
            return "C_H"
        if r == 16:
            return "C_DA16"
        return f"A{r}"

    def sym_E(r: int) -> Optional[str]:
        return None if r == 18 else f"E{r}"

    def sym_W(r: int) -> Optional[str]:
        return "W16" if r == 16 else ("C_H" if r == 17 else None)

    def add_qd(kind: str, step: int, terms: Sequence[Tuple[str, Optional[str]]]) -> None:
        toks = [f"{s}{n}" for s, n in terms if n is not None]
        if len(toks) >= 2:
            c.q_lines.append(f"c q_delta {kind} {step} " + " ".join(toks))

    add_qd("7", 12, [("+", "A12"), ("+", "C_H"), ("-", "E12"), ("-", "Maj_12")])
    for t in range(13, 19):
        has_s0 = (t - 1) not in (11, 17)
        add_qd("7", t, [("+", sym_A(t)), ("+", sym_A(t - 4)), ("-", sym_E(t)),
                        ("-", f"S0_{t}" if has_s0 else None), ("-", f"Maj_{t}")])
        if t in (16, 17, 18):
            add_qd("7", t, [("+", sym_E(t)), ("-", sym_A(t - 4)), ("-", sym_E(t - 4)),
                            ("-", f"S1_{t}"), ("-", f"Ch_{t}"), ("-", sym_W(t))])
            add_qd("7", t, [("+", sym_E(t - 4)), ("+", f"S1_{t}"), ("+", f"Ch_{t}"), ("+", sym_W(t)),
                            ("+", f"S0_{t}" if has_s0 else None), ("+", f"Maj_{t}"), ("-", sym_A(t))])

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_p = out_dir / f"{name}_raw.cnf"
    c.write_with_q(raw_p, order=39, state_steps=19)
    comments, nvars, clauses, _ = COMP.parse_cnf(raw_p)
    prop_u = COMP.extract_propositional_xor_units(clauses)
    base_cnf = out_dir / f"{name}.cnf"
    COMP.write_cnf(base_cnf, comments, nvars, clauses + [(u,) for u in prop_u])
    raw_p.unlink()

    if with_bridges:
        nv, nc, nbr = inject_cross4_bridges(base_cnf)
    else:
        nv, nc, nbr = nvars, len(clauses) + len(prop_u), 0

    e11_added_vars = 0
    e11_added_cls = 0
    if eff_hw_e11_max is not None:
        comments2, nv2, cls2, _ = COMP.parse_cnf(base_cnf)
        nv3, cls3, e11_added_cls = _append_xor_diff_hw_max(nv2, cls2, e11L, e11R, eff_hw_e11_max)
        e11_added_vars = nv3 - nv2
        comments2 = list(comments2) + [
            f"c ch18v31_b0b0_wave84 gold_hw_e11_max={eff_hw_e11_max} added_vars={e11_added_vars} added_cls={e11_added_cls}"
        ]
        COMP.write_cnf(base_cnf, comments2, nv3, cls3)
        nv, nc = nv3, len(cls3)

    vmap: Dict[str, Dict[str, List[int]]] = {k: {} for k in ("AL", "AR", "EL", "ER", "WL", "WR")}
    for r in range(8, 18):
        vmap["AL"][str(r)], vmap["AR"][str(r)] = c.q_pos_words[f"A{r}"][:2]
    for r in range(12, 18):
        vmap["EL"][str(r)], vmap["ER"][str(r)] = c.q_pos_words[f"E{r}"][:2]
    for r in (16, 17):
        vmap["WL"][str(r)], vmap["WR"][str(r)] = c.q_pos_words[f"W{r}"][:2]
    vmap["EL"]["11"], vmap["ER"]["11"] = e11L, e11R
    if "e10L" in extra_vars_info:
        vmap["EL"]["10"], vmap["ER"]["10"] = extra_vars_info["e10L"], extra_vars_info["e10R"]

    meta = {
        "builder": "CH18V30_WAVE84",
        "target": name,
        "track": track,
        "dA16": f"0x{da16_val:08x}",
        "xW16": "0x33006000" if track == "zn" else "0x11002000",
        "w16_b13": eff_w16_b13,
        "w16_b14": 1 if track == "zn" else None,
        "znew_9xor": bool(track == "zn" and znew_9xor),
        "znew_9xor_mode": znew_9xor_mode if (track == "zn" and znew_9xor) else None,
        "znew_9xor_clauses": znew_9xor_clauses,
        "xe17_exact": f"0x{xe17_exact:08x}" if xe17_exact is not None else None,
        "de16_exact": f"0x{de16_exact:08x}" if de16_exact is not None else None,
        "xe16_exact": f"0x{xe16_exact:08x}" if xe16_exact is not None else None,
        "xe14_exact": f"0x{xe14_exact:08x}" if xe14_exact is not None else None,
        "de11_b0": de11_b0,
        "de12_b0": de12_b0,
        "odd_de10": odd_de10,
        "gold18": bool(eff_hw_e11_max == 18),
        "hw_e11_max": eff_hw_e11_max,
        "e11_added_vars": e11_added_vars,
        "e11_added_cls": e11_added_cls,
        "hw_a10_set": list(hw_a10_set) if hw_a10_set is not None else None,
        "hw_a14_set": list(hw_a14_set) if hw_a14_set is not None else None,
        "xa14_msb1": xa14_msb1,
        "hw_a15_set": list(hw_a15_set) if hw_a15_set is not None else None,
        "hw_e15_set": list(hw_e15_set) if hw_e15_set is not None else None,
        "hw_e16_set": list(hw_e16_set) if hw_e16_set is not None else None,
        "r13_in_cnf": False,
        "e12_sinz_in_cnf": False,
        "e11_sinz_in_cnf": eff_hw_e11_max is not None,
        "with_e10_word": with_e10_word,
        "cross4_bridges": nbr,
        "nvars": nv,
        "nclauses": nc,
        "vars": vmap,
    }
    meta_p = out_dir / f"{name}.meta.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")
    return base_cnf, meta_p, meta


B0B0_PRESETS: Dict[str, Dict] = {
    # Arm 1: Z_0_B0B0_2200 (< 75g)
    "arm1_z0_4801_x28": dict(
        track="z0", xe17_exact=0x01084801, de16_exact=0xFFFFE200, xe16_exact=0x00002200,
        xe14_exact=0x28, hw_a15_exact=6, hw_e15_exact=2,
        xa10_b13_zero=True, xa10_b22_zero=True, xa14_msb1=True,
        de11_b0=0, de12_b0=0, odd_de10=True, s14_neg_s12=True, w16_b13=None,
    ),
    "arm1_z0_4801_x0428": dict(
        track="z0", xe17_exact=0x01084801, de16_exact=0xFFFFE200, xe16_exact=0x00002200,
        xe14_exact=0x04000028, hw_a15_exact=6, hw_e15_exact=2,
        xa10_b13_zero=True, xa10_b22_zero=True, xa14_msb1=True,
        de11_b0=0, de12_b0=0, odd_de10=True, s14_neg_s12=True, w16_b13=None,
    ),
    "arm1_z0_4841_x28": dict(
        track="z0", xe17_exact=0x01184841, de16_exact=0xFFFFE200, xe16_exact=0x00002200,
        xe14_exact=0x28, hw_a15_exact=6, hw_e15_exact=2,
        xa10_b13_zero=True, xa10_b22_zero=True, xa14_msb1=True,
        de11_b0=0, de12_b0=0, odd_de10=True, s14_neg_s12=True, w16_b13=None,
    ),
    "arm1_z0_4841_x0428": dict(
        track="z0", xe17_exact=0x01184841, de16_exact=0xFFFFE200, xe16_exact=0x00002200,
        xe14_exact=0x04000028, hw_a15_exact=6, hw_e15_exact=2,
        xa10_b13_zero=True, xa10_b22_zero=True, xa14_msb1=True,
        de11_b0=0, de12_b0=0, odd_de10=True, s14_neg_s12=True, w16_b13=None,
    ),
    # Arm 2: Z_NEW_B0B0_4801_E200 (< 70g, 9-XOR-ZC)
    "arm2_zn_4801_e200": dict(
        track="zn", xe17_exact=0x01084801, de16_exact=0xFFFFE200, xe16_exact=0x00002200,
        xe14_exact=0x28, hw_a15_exact=6, hw_e15_exact=2,
        xa10_b13_zero=True, xa10_b22_zero=False, xa14_msb1=True,
        de11_b0=0, de12_b0=0, odd_de10=True, s14_neg_s12=True, w16_b13=0, znew_9xor=True,
    ),
    # Arm 3: Z_NEW_B0B0_7801_FE00 (< 70g, 9-XOR-ZC)
    "arm3_zn_7801_fe00": dict(
        track="zn", xe17_exact=0x01087801, de16_exact=0xFFFFFE00, xe16_exact=0x00000200,
        xe14_exact=0x28, hw_a15_exact=6, hw_e15_exact=2,
        xa10_b13_zero=True, xa10_b22_zero=False, xa14_msb1=True,
        de11_b0=0, de12_b0=0, odd_de10=True, s14_neg_s12=True, w16_b13=0, znew_9xor=True,
    ),
}

WAVE84_PRESETS: Dict[str, Dict] = {
    "z0_7801_x14_b00": dict(
        track="z0", xe17_exact=0x01087801, de16_exact=0xFFFFE202, xe16_exact=None,
        xe14_exact=0x14, de11_b0=0, de12_b0=0, odd_de10=False, gold18=False,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=(7, 8, 9), hw_e15_set=(4,), hw_e16_set=None,
    ),
    "z0_7801_x14_b00_odd10": dict(
        track="z0", xe17_exact=0x01087801, de16_exact=0xFFFFE202, xe16_exact=None,
        xe14_exact=0x14, de11_b0=0, de12_b0=0, odd_de10=True, gold18=False,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=(7, 8, 9), hw_e15_set=(4,), hw_e16_set=None,
    ),
    "z0_7801_x14_b00_gold18": dict(
        track="z0", xe17_exact=0x01087801, de16_exact=0xFFFFE202, xe16_exact=None,
        xe14_exact=0x14, de11_b0=0, de12_b0=0, odd_de10=False, gold18=True,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=(7, 8, 9), hw_e15_set=(4,), hw_e16_set=None,
    ),
    "z0_7801_x14_b00_odd10_gold18": dict(
        track="z0", xe17_exact=0x01087801, de16_exact=0xFFFFE202, xe16_exact=None,
        xe14_exact=0x14, de11_b0=0, de12_b0=0, odd_de10=True, gold18=True,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=(7, 8, 9), hw_e15_set=(4,), hw_e16_set=None,
    ),
    "z0_4801_x14_b00": dict(
        track="z0", xe17_exact=0x01084801, de16_exact=0xFFFFE202, xe16_exact=None,
        xe14_exact=0x14, de11_b0=0, de12_b0=0, odd_de10=False, gold18=False,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=(7, 8, 9), hw_e15_set=(4,), hw_e16_set=None,
    ),
    "z0_4801_x14_b00_odd10_gold18": dict(
        track="z0", xe17_exact=0x01084801, de16_exact=0xFFFFE202, xe16_exact=None,
        xe14_exact=0x14, de11_b0=0, de12_b0=0, odd_de10=True, gold18=True,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=(7, 8, 9), hw_e15_set=(4,), hw_e16_set=None,
    ),
    "zn_7801_x10_9xor": dict(
        track="zn", xe17_exact=0x01087801, de16_exact=0x00000200, xe16_exact=0x00000200,
        xe14_exact=0x10, de11_b0=0, de12_b0=0, odd_de10=False, gold18=False,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=None, hw_e15_set=None, hw_e16_set=None, znew_9xor=True,
    ),
    "zn_7801_x10_no9xor": dict(
        track="zn", xe17_exact=0x01087801, de16_exact=0x00000200, xe16_exact=0x00000200,
        xe14_exact=0x10, de11_b0=0, de12_b0=0, odd_de10=False, gold18=False,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=None, hw_e15_set=None, hw_e16_set=None, znew_9xor=False,
    ),
    "zn_7801_x20_9xor": dict(
        track="zn", xe17_exact=0x01087801, de16_exact=0x00000200, xe16_exact=0x00000200,
        xe14_exact=0x20, de11_b0=1, de12_b0=0, odd_de10=False, gold18=False,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=None, hw_e15_set=None, hw_e16_set=None, znew_9xor=True,
    ),
    "zn_7801_x30_9xor": dict(
        track="zn", xe17_exact=0x01087801, de16_exact=0x00000200, xe16_exact=0x00000200,
        xe14_exact=0x30, de11_b0=1, de12_b0=0, odd_de10=False, gold18=False,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=None, hw_e15_set=None, hw_e16_set=None, znew_9xor=True,
    ),
    "zn_4801_x24_9xor": dict(
        track="zn", xe17_exact=0x01084801, de16_exact=0xFFFFE202, xe16_exact=0x00002202,
        xe14_exact=0x24, de11_b0=1, de12_b0=0, odd_de10=False, gold18=False,
        hw_a10_set=None, hw_a14_set=(1, 2, 3), xa14_msb1=True,
        hw_a15_set=None, hw_e15_set=None, hw_e16_set=None, znew_9xor=True,
    ),
}

ALL_PRESET_NAMES = sorted(set(B0B0_PRESETS.keys()) | set(WAVE84_PRESETS.keys()))


def decode_word(bits: Sequence[int], mp: Dict[int, int]) -> int:
    val = 0
    for b, lit in enumerate(bits):
        v = mp.get(abs(lit), 0)
        if lit < 0:
            v ^= 1
        val |= v << b
    return val & M


def verify_model(meta: Dict, mp: Dict[int, int]) -> Dict:
    vm = meta["vars"]
    AL = {r: decode_word(vm["AL"][str(r)], mp) for r in range(8, 18)}
    AR = {r: decode_word(vm["AR"][str(r)], mp) for r in range(8, 18)}
    EL = {r: decode_word(vm["EL"][str(r)], mp) for r in range(12, 18)}
    ER = {r: decode_word(vm["ER"][str(r)], mp) for r in range(12, 18)}
    W16L = decode_word(vm["WL"]["16"], mp)
    W16R = decode_word(vm["WR"]["16"], mp)
    W17L = decode_word(vm["WL"]["17"], mp)
    W17R = decode_word(vm["WR"]["17"], mp)
    e11L = decode_word(vm["EL"]["11"], mp)
    e11R = decode_word(vm["ER"]["11"], mp)

    t2_11L = T2_u32(AL[10], AL[9], AL[8])
    t2_11R = T2_u32(AR[10], AR[9], AR[8])
    dE11 = (t2_11L - t2_11R) & M
    A7 = (e11L + t2_11L - AL[11]) & M
    dA10 = (AR[10] - AL[10]) & M
    dE14 = (ER[14] - EL[14]) & M
    lhs14 = (dE14 - 2 * dA10 + (S0_u32(AR[9]) - S0_u32(AL[9])) - (S1_u32(ER[13]) - S1_u32(EL[13]))) & M
    rhs14 = (
        (ch32(ER[13], ER[12], e11R) - ch32(EL[13], EL[12], e11L))
        - (maj32(AR[9], AR[8], A7) - maj32(AL[9], AL[8], A7))
    ) & M
    r14_ok = (lhs14 == rhs14) and (((e11R + t2_11R) & M) == ((e11L + t2_11L) & M))
    r15_ok = ((ER[15] - EL[15]) & M) == (
        (dE11 + (S1_u32(ER[14]) - S1_u32(EL[14])) + (ch32(ER[14], ER[13], ER[12]) - ch32(EL[14], EL[13], EL[12]))) & M
    )
    xe10_b0 = (
        (AL[10] ^ AR[10])
        ^ (S0_u32(AL[9]) ^ S0_u32(AR[9]))
        ^ (maj32(AL[9], AL[8], A7) ^ maj32(AR[9], AR[8], A7))
    ) & 1
    dE12 = (ER[12] - EL[12]) & M
    xE12 = EL[12] ^ ER[12]
    xE11 = e11L ^ e11R
    dw16 = (W16R - W16L) & M
    ds0_w17 = (s0_u32(W17R) - s0_u32(W17L)) & M
    ds0_w16 = (s0_u32(W16R) - s0_u32(W16L)) & M
    dA16 = (AR[16] - AL[16]) & M
    dW12 = (0 - (s1_u32(W17R) - s1_u32(W17L))) & M
    s14_neg_s12 = (((W17L >> 1) ^ (W17L >> 22) ^ (W17L >> 24) ^ (W17L >> 29)) & 1) == 1
    ok_9xor = is_znew_9xor_zc(W16L)
    gens = s17_free_gen_count(W16L ^ W16R, EL[17] ^ ER[17], EL[16] ^ ER[16], EL[15] ^ ER[15])
    w14 = [
        AL[14], AR[14], AL[15], AR[15], AL[16], AR[16], AL[17],
        EL[15], ER[15], EL[16], ER[16], EL[17], ER[17], W17L,
    ]
    return {
        "r14_ok": r14_ok,
        "r15_ok": r15_ok,
        "dA16": f"0x{dA16:08x}",
        "ds0_w16": f"0x{ds0_w16:08x}",
        "dw16_ok": dw16 == ((-ds0_w17) & M),
        "xW16": f"0x{W16L ^ W16R:08x}",
        "w16_b13": (W16L >> 13) & 1,
        "w16_b14": (W16L >> 14) & 1,
        "znew_9xor_ok": ok_9xor,
        "dE11_b0": dE11 & 1,
        "dE12_b0": dE12 & 1,
        "dE10_b0": xe10_b0,
        "b0b0": (dE11 & 1) == 0 and (dE12 & 1) == 0,
        "ctz_dE11": ctz32(dE11),
        "ctz_dE12": ctz32(dE12),
        "ctz_xE12": ctz32(xE12),
        "xE14": f"0x{EL[14] ^ ER[14]:08x}",
        "dE16": f"0x{(ER[16] - EL[16]) & M:08x}",
        "xE16": f"0x{EL[16] ^ ER[16]:08x}",
        "xE17": f"0x{EL[17] ^ ER[17]:08x}",
        "xA10_b13": ((AL[10] ^ AR[10]) >> 13) & 1,
        "xA10_b22": ((AL[10] ^ AR[10]) >> 22) & 1,
        "xA14_b31": ((AL[14] ^ AR[14]) >> 31) & 1,
        "s14_neg_s12": s14_neg_s12,
        "dW12": f"0x{dW12:08x}",
        "hwA10": (AL[10] ^ AR[10]).bit_count(),
        "hwA14": (AL[14] ^ AR[14]).bit_count(),
        "hwA15": (AL[15] ^ AR[15]).bit_count(),
        "hwE15": (EL[15] ^ ER[15]).bit_count(),
        "hwE11": xE11.bit_count(),
        "he12": xE12.bit_count(),
        "s17_gens": gens,
        "s17_ge16": (1 << gens) >= 16,
        "s17_star_lb": 1 << gens,
        "AL14": f"0x{AL[14]:08x}",
        "w14_hex": [f"{x:08x}" for x in w14],
    }


def selftest() -> int:
    rng = random.Random(2026122184)
    # 1. Verify compact48 and direct60 match s1(W16L)[j] ^ s1(W16L)[j+1] == 1 on 1,000 cases each.
    for mode in ("compact48", "direct60"):
        c = COMP.CompactQuotient4BPCnf()
        WL16 = c.word("W16L")
        c.add_clause([-WL16[13]])
        c.add_clause([WL16[14]])
        c.eq(WL16[25], -WL16[24])
        c.eq(WL16[29], -WL16[28])
        ncls = add_znew_9xor_zc_clauses(c, WL16, mode=mode)
        sat_cnt = 0
        for t in range(1000):
            w = rng.getrandbits(32)
            w = (w & ~(3 << 13)) | (1 << 14)
            w = (w & ~(1 << 25)) | (((w >> 24) & 1 ^ 1) << 25)
            w = (w & ~(1 << 29)) | (((w >> 28) & 1 ^ 1) << 29)
            if t & 1:
                w = (w & ~(1 << 12)) | (((w >> 11) & 1) << 12)
                w = (w & ~(1 << 16)) | (((w >> 15) & 1) << 16)
                w = (w & ~(1 << 23)) | (((w >> 22) & 1) << 23)
                w = (w & ~(1 << 21)) | (((w >> 20) & 1) << 21)
                w = (w & ~(1 << 17)) | ((((w >> 18) ^ (w >> 26) ^ (w >> 27)) & 1) << 17)
                w = (w & ~(1 << 19)) | ((((w >> 20) ^ (w >> 26) ^ (w >> 27)) & 1) << 19)
                w = (w & ~(1 << 30)) | ((((w >> 21) ^ (w >> 22) ^ (w >> 31)) & 1) << 30)
                w = (w & ~(1 << 0)) | ((((w >> 1) ^ (w >> 2) ^ (w >> 31)) & 1) << 0)
                w = (w & ~(1 << 3)) | ((((w >> 4) ^ (w >> 5) ^ (w >> 6)) & 1) << 3)
            want = is_znew_9xor_zc(w)
            if want:
                sat_cnt += 1
            got = all(
                any((((w >> (abs(lit) - 1)) & 1) ^ (1 if lit < 0 else 0)) == 1 for lit in cl)
                for cl in c.clauses
            )
            if got != want:
                raise AssertionError(f"9xor mismatch mode={mode} w={w:08x} got={got} want={want}")
        print(f"9XOR_CHECK mode={mode} added_clauses={ncls} checked=1000 sat_cases={sat_cnt} PASS")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 2. Proven-UNSAT Z_0 trap guard raises ValueError.
        for trap_e17 in UNSAT_TRAP_XE17:
            try:
                build_wave84("trap", td_p, track="z0", xe17_exact=trap_e17, de16_exact=UNSAT_TRAP_DE16)
            except ValueError:
                pass
            else:
                raise AssertionError(f"trap guard failed to reject xE17=0x{trap_e17:08x}")

        # 3. Verify all B0B0_PRESETS (c q_delta D 14, 0 R13, 0 E12/E11 Sinz, v1v4, fiber headers).
        for pname, kw in B0B0_PRESETS.items():
            cp, _, meta = build_b0b0_cnf(f"st_{pname}", td_p, **kw)
            txt = cp.read_text()
            assert QD14_LINE in txt
            assert "c q_delta w 13 " not in txt
            assert "c q_delta D 13 " not in txt
            assert meta["r13_in_cnf"] is False
            assert meta["e12_sinz_in_cnf"] is False
            assert meta["e11_sinz_in_cnf"] is False
            if meta["track"] == "zn":
                assert meta["dA16"] == "0xfdfe0000"
                assert meta["w16_b13"] == 0 and meta["w16_b14"] == 1
                assert meta["xW16"] == "0x33006000"
                assert meta["znew_9xor"] is True and meta["znew_9xor_clauses"] == 48
            cp_no, _, _ = build_b0b0_cnf(f"st_noq_{pname}", td_p, with_qd14=False, **kw)
            assert QD14_LINE not in cp_no.read_text()
            cp_vf, _, meta_vf = build_b0b0_cnf(
                f"st_vf_{pname}", td_p, with_v1v4=True, with_fiber_headers=True, **kw
            )
            vf_txt = cp_vf.read_text()
            assert meta_vf["v1v4_clauses"] > 0 and meta_vf["nclauses"] >= meta["nclauses"]
            assert "c fiber_trunk AL14 " in vf_txt and "c fiber_trunk WL16 " in vf_txt
            print(
                f"B0B0_OK {pname:22s} track={meta['track']} nv={meta['nvars']:5d} nc={meta['nclauses']:5d} "
                f"9xor_c={meta['znew_9xor_clauses']:2d} br={meta['cross4_bridges']} v1v4_c={meta_vf['v1v4_clauses']}"
            )

        # 4. Verify all CH18V30 WAVE84_PRESETS.
        for pname, kw in WAVE84_PRESETS.items():
            cp, _, meta = build_wave84(f"st_{pname}", td_p, **kw)
            txt = cp.read_text()
            assert QD14_W_LINE in txt
            assert "c q_delta w 13 " not in txt
            assert meta["r13_in_cnf"] is False and meta["e12_sinz_in_cnf"] is False
            if meta["track"] == "zn":
                assert meta["dA16"] == "0xfdfe0000"
                assert meta["w16_b13"] == 0 and meta["w16_b14"] == 1
                assert meta["xW16"] == "0x33006000"
            print(
                f"W84_OK  {pname:28s} track={meta['track']} nv={meta['nvars']:5d} nc={meta['nclauses']:5d} "
                f"9xor_c={meta['znew_9xor_clauses']:2d} gold={str(meta['gold18']):5s} br={meta['cross4_bridges']}"
            )
    print("SELFTEST_CH18V31_B0B0_WAVE84 PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build Wave-84 unified b0b0 highway + CH18V30_Z0/ZN 9-XOR-ZC Stage-A CNFs."
    )
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list-presets", action="store_true")
    ap.add_argument("--preset", choices=ALL_PRESET_NAMES, default="arm1_z0_4801_x28")
    ap.add_argument("--out-dir", type=Path, default=Path("wave84_cnfs"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-qd14", action="store_true")
    ap.add_argument("--with-v1v4", action="store_true")
    ap.add_argument("--with-fiber-headers", action="store_true")
    ap.add_argument("--odd-de10", action="store_true")
    ap.add_argument("--gold18", action="store_true")
    ap.add_argument("--znew-9xor", dest="znew_9xor", action="store_true", default=None)
    ap.add_argument("--no-znew-9xor", dest="znew_9xor", action="store_false")
    ap.add_argument("--znew-9xor-mode", choices=("compact48", "direct60"), default="compact48")
    ap.add_argument("--with-e10-word", action="store_true")
    ap.add_argument("--allow-unsat-trap", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.list_presets:
        print("B0B0 presets:")
        for k in sorted(B0B0_PRESETS):
            print(f"  {k}")
        print("CH18V30 Wave-84 presets:")
        for k in sorted(WAVE84_PRESETS):
            print(f"  {k}")
        return 0

    if args.preset in B0B0_PRESETS:
        kw = dict(B0B0_PRESETS[args.preset])
        if args.znew_9xor is not None:
            kw["znew_9xor"] = args.znew_9xor
        kw["znew_9xor_mode"] = args.znew_9xor_mode
        nm = args.name or args.preset
        cp, _, meta = build_b0b0_cnf(
            nm, args.out_dir,
            with_qd14=not args.no_qd14,
            with_v1v4=args.with_v1v4,
            with_fiber_headers=args.with_fiber_headers,
            **kw,
        )
        print(
            f"BUILT {cp.name} builder=b0b0 track={meta['track']} nv={meta['nvars']} nc={meta['nclauses']} "
            f"9xor={meta['znew_9xor']}({meta['znew_9xor_clauses']}c) qd14={meta['with_qd14']} "
            f"v1v4={meta['v1v4_clauses']} fiber_hdr={meta['with_fiber_headers']}"
        )
    else:
        kw = dict(WAVE84_PRESETS[args.preset])
        if args.odd_de10:
            kw["odd_de10"] = True
        if args.gold18:
            kw["gold18"] = True
        if args.znew_9xor is not None:
            kw["znew_9xor"] = args.znew_9xor
        kw["znew_9xor_mode"] = args.znew_9xor_mode
        kw["with_e10_word"] = args.with_e10_word
        kw["allow_unsat_trap"] = args.allow_unsat_trap
        nm = args.name or f"ch18v30_{args.preset}"
        cp, _, meta = build_wave84(nm, args.out_dir, **kw)
        print(
            f"BUILT {cp.name} builder=ch18v30 track={meta['track']} nv={meta['nvars']} nc={meta['nclauses']} "
            f"9xor={meta['znew_9xor']}({meta['znew_9xor_clauses']}c) "
            f"dE11_b0={meta['de11_b0']} dE12_b0={meta['de12_b0']} odd10={meta['odd_de10']} gold18={meta['gold18']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
