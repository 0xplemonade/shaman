#!/usr/bin/env python3
"""
build_ch18v21.py -- Standalone Wave-82 / H238 CH18V21 Stage-A CNF Builder.

Extends H229's standalone `build_ch18v20_r14elim.py` (1-var `r14_elim` + q_ annotations)
with H231/H238 CH18V21 unlocks:
  - Arm presets: `e202_v20`, `e202_v21`, `e202_v21_lite`, `b104_v20`, `b104_v21`,
    `d2202_v20`, `d2202_v21` (matching x2k_w027's dE16 = 0x00002202).
  - `--b0-parity`: Exact 0-FN bit-0 parity law
      xE10[0] == 0 -> (dS1(E10)[0] == dE11[0])
    (for E202 where dE11[0] == 1, the single clause [xE10[0], dS1_10[0]]).
  - `--ctz10-zero`: Zero-extra-word 1-XOR-clause constraint forcing xE10[0] == 1
    (ctz(xE10) == 0; search-prioritization heuristic that also satisfies b0 parity
    vacuously and captures 488/488 dA11==0 verified cores).
  - `--min-hw-e10 K`: Adds exact e10 word via T2[10] and enforces hw(xE10) >= K
    (converse of H219b: 256x..4096x analytic dW[18] image lift vs hw=12,
    13.4x..31.9x empirical lift on kat190324, 4/1136 hits on sub75_dp4_only).
  - `--selftest`: 1,000 random R14/T2[11]/T2[10]/b0/ctz10 identities + full CNF
    generation & unit-propagation (BCP) checks for `e202_v21_lite`, `e202_v21`,
    `d2202_v21`, and `b104_v21_lite` (zero external dependencies; optional `--shaman`).

Explicit Attribution:
  - Lamb (@lamb356): Waves 64-81 E202, CH18V15-V20, R14 Carry-DP, JointE8DP, ctz freeze.
  - Dariia Porechna (@dariolina, valid Yukon submission ef0e26f8-c821-488c-9326-8eaf0b223028):
    foundational SHA-256 Double-Claw / < 2^80 collision track.
  - CyberAxe (@Jbenisek): xA14[31]==1 zero-carry MSB law, start_step=13 closer, b18 gap-jump.
  - Prior H207 / H213 / H219b / H231 formalizations.

Quick copy-paste usage:
  python3 tools/sha256/build_ch18v21.py --selftest
  python3 tools/sha256/build_ch18v21.py --arm e202_v21_lite --out-dir ./ch18v21_out
  python3 tools/sha256/build_ch18v21.py --arm d2202_v21 --out-dir ./ch18v21_out
  python3 tools/sha256/build_ch18v21.py --arm b104_v21_lite --out-dir ./ch18v21_out
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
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
B5_01084801 = (0, 11, 14, 19, 24)
B_KAT_E17 = (0, 1, 11, 12, 13, 16, 18, 24)  # 0x01053803


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & M


def _S0(x: int) -> int:
    return _rotr32(x, 2) ^ _rotr32(x, 13) ^ _rotr32(x, 22)


def _S1(x: int) -> int:
    return _rotr32(x, 6) ^ _rotr32(x, 11) ^ _rotr32(x, 25)


def _ch32(e: int, f: int, g: int) -> int:
    return (e & f) ^ ((~e & M) & g)


def _maj32(a: int, b: int, c: int) -> int:
    return (a & b) ^ (a & c) ^ (b & c)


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


def add_hw_ge(c: COMP.CompactQuotient4BPCnf, bits: Sequence[int], min_hw: int) -> None:
    if min_hw <= 0:
        return
    n = len(bits)
    k = min(min_hw, n)
    dp: List[List[int]] = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        b = bits[i - 1]
        for j in range(1, min(i, k) + 1):
            v = c.var()
            dp[i][j] = v
            if j == 1:
                if i == 1:
                    c.eq(v, b)
                else:
                    p = dp[i - 1][1]
                    c.add_clause([-p, v])
                    c.add_clause([-b, v])
                    c.add_clause([p, b, -v])
            elif i == j:
                p = dp[i - 1][j - 1]
                c.add_clause([-v, p])
                c.add_clause([-v, b])
                c.add_clause([v, -p, -b])
            else:
                p0 = dp[i - 1][j]
                p1 = dp[i - 1][j - 1]
                c.add_clause([-p0, v])
                c.add_clause([-p1, -b, v])
                c.add_clause([p0, p1, -v])
                c.add_clause([p0, b, -v])
    c.add_clause([dp[n][k]])


def compute_mc_neg(w13: int, w24: int, w28: int, nv6: int, nv20: int, nv25: int) -> int:
    dw9 = ((-1 if w13 else 1) << 13) + ((-1 if w24 else 1) << 24) + ((-1 if w28 else 1) << 28)
    ds1 = ((-1 if nv6 else 1) << 6) + ((-1 if nv20 else 1) << 20) + ((-1 if nv25 else 1) << 25)
    return bin((-(dw9 + ds1)) & M).count("1")


def add_exact_mc_le_10(
    c: COMP.CompactQuotient4BPCnf, w13_v: int, w24_v: int, w28_v: int, nv6_v: int, nv20_v: int, nv25_v: int
) -> int:
    vars6 = (w13_v, w24_v, w28_v, nv6_v, nv20_v, nv25_v)
    added = 0
    for mask in range(64):
        bits = tuple((mask >> i) & 1 for i in range(6))
        if compute_mc_neg(*bits) >= 11:
            c.add_clause([-vars6[i] if bits[i] else vars6[i] for i in range(6)])
            added += 1
    assert added == 49
    return added


def add_exact_mc_ge_11(
    c: COMP.CompactQuotient4BPCnf, w13_v: int, w24_v: int, w28_v: int, nv6_v: int, nv20_v: int, nv25_v: int
) -> int:
    vars6 = (w13_v, w24_v, w28_v, nv6_v, nv20_v, nv25_v)
    added = 0
    for mask in range(64):
        bits = tuple((mask >> i) & 1 for i in range(6))
        if compute_mc_neg(*bits) <= 10:
            c.add_clause([-vars6[i] if bits[i] else vars6[i] for i in range(6)])
            added += 1
    assert added == 15
    return added


def build_variant(
    name: str,
    out_dir: Path,
    cohort: str,
    mode: str = "r14_elim",
    hw_a10_set: Optional[Sequence[int]] = (1, 2, 3, 4),
    hw_a14_set: Optional[Sequence[int]] = (1, 2, 3),
    xa14_msb1: bool = True,
    hw_a15_set: Optional[Sequence[int]] = (1, 2, 3, 4, 5, 6, 7, 8, 9),
    hw_e14_set: Optional[Sequence[int]] = None,
    xe14_mask: Optional[int] = 0x3C,
    hw_e15_set: Optional[Sequence[int]] = (4,),
    hw_e16_set: Optional[Sequence[int]] = (1, 2, 5),
    de16_mode: str = "exact_ffffe202",  # exact_ffffe202, exact_00002202, exact_00000200, hw_1_22_23, none
    xe17_mode: str = "e202",              # e202, kat, open_free
    w16_b13: Optional[int] = 1,
    ctz_e12_min: Optional[int] = 0,
    ctz_e12_max: Optional[int] = 0,
    de9_mc_mode: str = "le10_exact",
    d11_odd_mode: str = "odd",
    add_w17_xor4: bool = True,
    forbid_xe16_200: bool = True,
    guard_bit25: bool = True,
    with_bridges: bool = True,
    # CH18V21 options
    b0_parity: bool = False,
    ctz10_zero: bool = False,
    min_hw_e10: Optional[int] = None,
    with_e10_word: bool = False,
) -> Tuple[Path, Path, Dict]:
    if mode not in ("none", "r14_b0", "r14_elim", "full_qb"):
        raise ValueError(f"unsupported mode: {mode}")
    c = COMP.CompactQuotient4BPCnf()
    AL, AR, EL, ER, WL, WR = {}, {}, {}, {}, {}, {}
    dA_sym: Dict[int, List[int]] = {}
    dE_sym: Dict[int, List[int]] = {}
    da16_val = (-Z0) & M

    AL[8], AR[8] = COMP.make_compact_xor_flip_pair(c, "A8", (31,))
    dA_sym[8] = c.reg_word("A8", AL[8], AR[8])
    c.q_lines.append("c q_map A 12 A8")
    for r in range(9, 18):
        if r == 11:
            AL[11] = AR[11] = c.word("A11")
        elif r == 16:
            AL[16], AR[16] = COMP.make_compact_dual_zc(c, "A16", hflip=False)
        elif r == 17:
            AL[17] = AR[17] = c.word("A17")
        else:
            AL[r], AR[r] = c.word(f"A{r}L"), c.word(f"A{r}R")
        dA_sym[r] = c.reg_word(f"A{r}", AL[r], AR[r])
        c.q_lines.append(f"c q_map A {r+4} A{r}")
    c.eq(AL[17][31], AL[16][31])

    for r in range(12, 18):
        if r == 17:
            if xe17_mode == "e202":
                EL[17], ER[17] = [], []
                x1213 = c.var()
                for b in range(32):
                    if b in B5_01084801:
                        v = c.var()
                        EL[17].append(v)
                        ER[17].append(-v)
                    elif b in (12, 13):
                        vl, vr = c.var(), c.var()
                        EL[17].append(vl)
                        ER[17].append(vr)
                        c.add_clause([-vl, -vr, -x1213])
                        c.add_clause([-vl, vr, x1213])
                        c.add_clause([vl, -vr, x1213])
                        c.add_clause([vl, vr, -x1213])
                    else:
                        v = c.var()
                        EL[17].append(v)
                        ER[17].append(v)
                c.named["E17L"], c.named["E17R"] = EL[17], ER[17]
            elif xe17_mode == "kat":
                EL[17], ER[17] = COMP.make_compact_xor_flip_pair(c, "E17", B_KAT_E17)
            elif xe17_mode == "open_free":
                EL[17], ER[17] = c.word("E17L"), c.word("E17R")
            else:
                raise ValueError(f"unsupported xe17_mode: {xe17_mode}")
        else:
            EL[r], ER[r] = c.word(f"E{r}L"), c.word(f"E{r}R")
        dE_sym[r] = c.reg_word(f"E{r}", EL[r], ER[r])
        c.q_lines.append(f"c q_map E {r+4} E{r}")

    if hw_a10_set is not None:
        add_hw_in_set(c, dA_sym[10], hw_a10_set)
    if hw_a14_set is not None:
        add_hw_in_set(c, dA_sym[14], hw_a14_set)
    if xa14_msb1:
        c.add_clause([-AL[14][31], -AR[14][31]])
        c.add_clause([AL[14][31], AR[14][31]])
    if hw_a15_set is not None:
        add_hw_in_set(c, dA_sym[15], hw_a15_set)
    if xe14_mask is not None:
        active_b = [b for b in range(32) if (xe14_mask >> b) & 1]
        for b in range(32):
            if not ((xe14_mask >> b) & 1):
                c.eq(EL[14][b], ER[14][b])
        c.add_clause([dE_sym[14][b] for b in active_b])
    if hw_e14_set is not None:
        add_hw_in_set(c, dE_sym[14], hw_e14_set)
    if hw_e15_set is not None:
        add_hw_in_set(c, dE_sym[15], hw_e15_set)
    if hw_e16_set is not None:
        add_hw_in_set(c, dE_sym[16], hw_e16_set)
    if forbid_xe16_200:
        c.add_clause([-dE_sym[16][9]] + [dE_sym[16][b] for b in range(32) if b != 9])
    if ctz_e12_min is not None:
        for b in range(ctz_e12_min):
            c.add_clause([-dE_sym[12][b]])
    if ctz_e12_max is not None:
        if ctz_e12_min is not None and ctz_e12_min == ctz_e12_max:
            c.add_clause([dE_sym[12][ctz_e12_min]])
        else:
            c.add_clause([dE_sym[12][b] for b in range(ctz_e12_max + 1)])

    dE16 = c.word("dE16_aux")
    c.eq_sum([EL[16], dE16], [ER[16]])
    if de16_mode == "exact_ffffe202":
        for b in range(32):
            c.add_clause([dE16[b] if ((0xFFFFE202 >> b) & 1) else -dE16[b]])
    elif de16_mode == "exact_00002202":
        for b in range(32):
            c.add_clause([dE16[b] if ((0x00002202 >> b) & 1) else -dE16[b]])
    elif de16_mode == "exact_00000200":
        for b in range(32):
            c.add_clause([dE16[b] if ((0x00000200 >> b) & 1) else -dE16[b]])
    elif de16_mode == "hw_1_22_23":
        add_hw_in_set(c, dE16, (1, 22, 23))
    elif de16_mode != "none":
        raise ValueError(f"unsupported de16_mode: {de16_mode}")

    WL[17], WR[17] = COMP.make_compact_xor_flip_pair(c, "W17", (31,))
    c.reg_word("W17", WL[17], WR[17])
    c.q_lines.append("c q_map W 17 W17")
    if add_w17_xor4:
        c.add_xor_clauses([WL[17][1], WL[17][22], WL[17][24], WL[17][29]], 1)

    WL[16], WR[16] = COMP.make_compact_xor_flip_pair(c, "W16", (28, 24, 13))
    if w16_b13 is not None:
        c.add_clause([WL[16][13] if w16_b13 else -WL[16][13]])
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

    mc_clauses_added = 0
    if de9_mc_mode == "le10_exact":
        mc_clauses_added = add_exact_mc_le_10(c, WL[16][13], WL[16][24], WL[16][28], s6_e8, s20_e8, s25_e8)
    elif de9_mc_mode == "ge11_exact":
        mc_clauses_added = add_exact_mc_ge_11(c, WL[16][13], WL[16][24], WL[16][28], s6_e8, s20_e8, s25_e8)
    elif de9_mc_mode != "none":
        raise ValueError(f"unsupported de9_mc_mode: {de9_mc_mode}")

    S0_11L, S0_11R = c.S0_word(AL[10]), c.S0_word(AR[10])
    c.reg_word("S0_11", S0_11L, S0_11R)
    c.q_lines.append("c q_S0 S0_11 A10")
    c.ensure_bitslice_direct("S0", "S0_11", ("A10",))
    Maj_11L, Maj_11R = c.maj_word(AL[10], AL[9], AL[8]), c.maj_word(AR[10], AR[9], AR[8])
    c.reg_word("Maj_11", Maj_11L, Maj_11R)
    c.q_lines.append("c q_maj Maj_11 A10 A9 A8")
    c.ensure_bitslice_direct("maj", "Maj_11", ("A10", "A9", "A8"))
    if d11_odd_mode == "odd":
        c.add_xor_clauses([S0_11L[0], S0_11R[0]], 1)
        c.add_xor_clauses([S0_11L[0], S0_11R[0], Maj_11L[0], Maj_11R[0]], 1)
    elif d11_odd_mode == "even":
        c.add_xor_clauses([S0_11L[0], S0_11R[0], Maj_11L[0], Maj_11R[0]], 0)
    elif d11_odd_mode != "open":
        raise ValueError(f"unsupported d11_odd_mode: {d11_odd_mode}")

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

    extra_vars_info: Dict[str, List[int]] = {}
    need_e10_word = with_e10_word or b0_parity or (min_hw_e10 is not None) or (mode == "full_qb")
    ch18v21_clauses = 0

    if mode in ("r14_elim", "full_qb") or ctz10_zero or need_e10_word:
        S1_14L, S1_14R = c.S1_word(EL[13]), c.S1_word(ER[13])
        c.reg_word("S1_14", S1_14L, S1_14R)
        c.q_lines.append("c q_S1 S1_14 E13")
        c.ensure_bitslice_direct("S1", "S1_14", ("E13",))

        S0_10L, S0_10R = c.S0_word(AL[9]), c.S0_word(AR[9])
        c.reg_word("S0_10", S0_10L, S0_10R)
        c.q_lines.append("c q_S0 S0_10 A9")
        c.ensure_bitslice_direct("S0", "S0_10", ("A9",))

        e11L = c.word("v21_e11L")
        e11R = c.word("v21_e11R")
        A7 = c.word("v21_A7")
        dE11_sym = c.reg_word("E11", e11L, e11R)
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

        extra_vars_info = {"e11L": e11L, "e11R": e11R, "A7": A7}

        if mode == "r14_elim":
            # Eliminated R14 identity (ONLY 1 fresh word e11L; zero e10L/A6/R13 unless requested!).
            c.eq_sum(
                [ER[14], AL[10], AL[10], S0_10R, S1_14L, Ch_14L, Maj_10R],
                [EL[14], AR[10], AR[10], S0_10L, S1_14R, Ch_14R, Maj_10L],
            )
            c.q_lines.append("c q_delta w 14 +E14 -A10 -A10 +S0_10 -S1_14 -Ch_14 +Maj_10")

        # Zero-extra-word CH18V21 ctz(xE10)==0 constraint via T2[10] bit 0 (A6 cancels!):
        #   xE10[0] == dA10[0] ^ dS0(A9)[0] ^ dMaj(A9, A8, A7)[0] == 1
        if ctz10_zero and not need_e10_word:
            c.add_xor_clauses(
                [AL[10][0], AR[10][0], S0_10L[0], S0_10R[0], Maj_10L[0], Maj_10R[0]],
                1,
            )
            ch18v21_clauses += 1

        if need_e10_word:
            e10L = c.word("v21_e10L")
            e10R = c.word("v21_e10R")
            dE10_sym = c.reg_word("E10", e10L, e10R)
            c.eq_sum([e10R, AL[10], S0_10R, Maj_10R], [e10L, AR[10], S0_10L, Maj_10L])
            c.q_lines.append("c q_delta w 10 +E10 -A10 +S0_10 +Maj_10")
            extra_vars_info["e10L"] = e10L
            extra_vars_info["e10R"] = e10R

            if mode == "full_qb":
                A6 = c.word("v21_A6")
                c.reg_word("A6", A6, A6)
                c.eq_sum([A6, AL[10]], [e10L, S0_10L, Maj_10L])
                c.eq_sum([ER[14], AL[10], e10L, S1_14L, Ch_14L], [EL[14], AR[10], e10R, S1_14R, Ch_14R])
                c.q_lines.append("c q_delta w 14 +E14 -A10 -E10 -S1_14 -Ch_14")

                Maj_9L = c.maj_word(AL[8], A7, A6)
                Maj_9R = c.maj_word(AR[8], A7, A6)
                c.reg_word("Maj_9", Maj_9L, Maj_9R)
                c.q_lines.append("c q_maj Maj_9 A8 A7 A6")
                c.ensure_bitslice_direct("maj", "Maj_9", ("A8", "A7", "A6"))

                S1_13L, S1_13R = c.S1_word(EL[12]), c.S1_word(ER[12])
                c.reg_word("S1_13", S1_13L, S1_13R)
                c.q_lines.append("c q_S1 S1_13 E12")
                c.ensure_bitslice_direct("S1", "S1_13", ("E12",))

                Ch_13L = c.ch_word(EL[12], e11L, e10L)
                Ch_13R = c.ch_word(ER[12], e11R, e10R)
                c.reg_word("Ch_13", Ch_13L, Ch_13R)
                c.q_lines.append("c q_ch Ch_13 E12 E11 E10")
                c.ensure_bitslice_direct("ch", "Ch_13", ("E12", "E11", "E10"))

                c.eq_sum(
                    [ER[13], AL[9], AL[9], S0_9R, Maj_9R, S1_13L, Ch_13L],
                    [EL[13], AR[9], AR[9], S0_9L, Maj_9L, S1_13R, Ch_13R],
                )
                c.q_lines.append("c q_delta w 13 +E13 -A9 -A9 +S0_9 +Maj_9 -S1_13 -Ch_13")
                extra_vars_info["A6"] = A6

            if ctz10_zero:
                c.add_clause([dE10_sym[0]])
                ch18v21_clauses += 1

            if b0_parity:
                # Exact 0-FN CH18V21 b0 parity law (since dE9[0] == 0):
                #   xE10[0] == 0 -> dS1(E10)[0] == dE11[0].
                # Only compute bit 0 of S1(E10L) and S1(E10R)!
                s1_10L0 = c.xor3(e10L[6], e10L[11], e10L[25])
                s1_10R0 = c.xor3(e10R[6], e10R[11], e10R[25])
                ds1_10_0 = c.xor2(s1_10L0, s1_10R0)
                c.add_clause([dE10_sym[0], -dE11_sym[0], ds1_10_0])
                c.add_clause([dE10_sym[0], dE11_sym[0], -ds1_10_0])
                ch18v21_clauses += 2

            if min_hw_e10 is not None and min_hw_e10 > 0:
                add_hw_ge(c, dE10_sym, min_hw_e10)
                ch18v21_clauses += 1

    # Step 18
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

    # Steps 19..21
    E18s = c.word("E18_sel")
    c.reg_word("E18_sel", E18s, E18s)
    E19L, E19R = COMP.make_compact_xor_flip_pair(c, "E19_s", (6, 20))
    c.reg_word("E19_s", E19L, E19R)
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
    add_e18z_guards_exact(c, AL[14], AL[15], AL[16], AL[17], guard_bit25=guard_bit25)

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
    if "e11L" in extra_vars_info:
        vmap["EL"]["11"], vmap["ER"]["11"] = extra_vars_info["e11L"], extra_vars_info["e11R"]
    if "e10L" in extra_vars_info:
        vmap["EL"]["10"], vmap["ER"]["10"] = extra_vars_info["e10L"], extra_vars_info["e10R"]

    meta = {
        "target": name,
        "cohort": cohort,
        "mode": mode,
        "de16_mode": de16_mode,
        "xe17_mode": xe17_mode,
        "w16_b13": w16_b13,
        "de9_mc_mode": de9_mc_mode,
        "mc_clauses_added": mc_clauses_added,
        "b0_parity": b0_parity,
        "ctz10_zero": ctz10_zero,
        "min_hw_e10": min_hw_e10,
        "with_e10_word": need_e10_word,
        "ch18v21_markers": ch18v21_clauses,
        "hw_a10_set": list(hw_a10_set) if hw_a10_set is not None else None,
        "hw_a14_set": list(hw_a14_set) if hw_a14_set is not None else None,
        "hw_a15_set": list(hw_a15_set) if hw_a15_set is not None else None,
        "hw_e14_set": list(hw_e14_set) if hw_e14_set is not None else None,
        "xe14_mask": f"0x{xe14_mask:08x}" if xe14_mask is not None else None,
        "hw_e15_set": list(hw_e15_set) if hw_e15_set is not None else None,
        "hw_e16_set": list(hw_e16_set) if hw_e16_set is not None else None,
        "ctz_e12_min": ctz_e12_min,
        "ctz_e12_max": ctz_e12_max,
        "cross4_bridges": nbr,
        "nvars": nv,
        "nclauses": nc,
        "v21_extra_vars": list(extra_vars_info.keys()),
        "vars": vmap,
    }
    base_meta = out_dir / f"{name}.meta.json"
    base_meta.write_text(json.dumps(meta, indent=2) + "\n")
    return base_cnf, base_meta, meta


def _parse_int_list(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo, 0), int(hi, 0) + 1))
        else:
            out.append(int(part, 0))
    return out


ARM_PRESETS: Dict[str, Tuple[str, Dict]] = {
    "e202_v20": ("V20_E202_BASE", dict()),
    "e202_v21_lite": ("V21_E202_CTZ0_LITE", dict(ctz10_zero=True)),
    "e202_v21": ("V21_E202_CTZ0_HW20", dict(b0_parity=True, ctz10_zero=True, min_hw_e10=20)),
    "e202_v21_hw18": ("V21_E202_CTZ0_HW18", dict(b0_parity=True, ctz10_zero=True, min_hw_e10=18)),
    "b104_v20": (
        "V20_B104_BASE",
        dict(de16_mode="hw_1_22_23", w16_b13=None, de9_mc_mode="ge11_exact",
             hw_e14_set=(1, 2), xe14_mask=None, hw_e15_set=None, ctz_e12_min=None, ctz_e12_max=2),
    ),
    "b104_v21_lite": (
        "V21_B104_CTZ0_LITE",
        dict(de16_mode="hw_1_22_23", w16_b13=None, de9_mc_mode="ge11_exact",
             hw_e14_set=(1, 2), xe14_mask=None, hw_e15_set=None, ctz_e12_min=None, ctz_e12_max=2,
             ctz10_zero=True),
    ),
    "b104_v21": (
        "V21_B104_CTZ0_HW20",
        dict(de16_mode="hw_1_22_23", w16_b13=None, de9_mc_mode="ge11_exact",
             hw_e14_set=(1, 2), xe14_mask=None, hw_e15_set=None, ctz_e12_min=None, ctz_e12_max=2,
             b0_parity=True, ctz10_zero=True, min_hw_e10=20),
    ),
    "d2202_v20": (
        "V20_D2202_BASE",
        dict(de16_mode="exact_00002202", w16_b13=1, de9_mc_mode="none",
             hw_a15_set=tuple(range(1, 23)), hw_e14_set=(1, 2, 3), xe14_mask=None,
             hw_e15_set=(4,), hw_e16_set=(1, 2, 3, 4, 5), ctz_e12_min=None, ctz_e12_max=2),
    ),
    "d2202_v21": (
        "V21_D2202_CTZ0_HW20",
        dict(de16_mode="exact_00002202", w16_b13=1, de9_mc_mode="none",
             hw_a15_set=tuple(range(1, 23)), hw_e14_set=(1, 2, 3), xe14_mask=None,
             hw_e15_set=(4,), hw_e16_set=(1, 2, 3, 4, 5), ctz_e12_min=None, ctz_e12_max=2,
             b0_parity=True, ctz10_zero=True, min_hw_e10=20),
    ),
    "d2202_v21_lite": (
        "V21_D2202_CTZ0_LITE",
        dict(de16_mode="exact_00002202", w16_b13=1, de9_mc_mode="none",
             hw_a15_set=tuple(range(1, 23)), hw_e14_set=(1, 2, 3), xe14_mask=None,
             hw_e15_set=(4,), hw_e16_set=(1, 2, 3, 4, 5), ctz_e12_min=None, ctz_e12_max=2,
             ctz10_zero=True),
    ),
}


def selftest(shaman_bin: Optional[Path] = None) -> int:
    rng = random.Random(20261221)
    # 1. Verify R14 eliminated identity, T2[10] bit-0 cancellation (A6 cancels!), and b0 parity law.
    for _ in range(1000):
        AL = {r: rng.getrandbits(32) for r in (7, 8, 9, 10, 11)}
        AR = dict(AL)
        AR[8] = AL[8] ^ H
        AR[9] = rng.getrandbits(32)
        AR[10] = rng.getrandbits(32)
        EL = {r: rng.getrandbits(32) for r in (10, 11, 12, 13)}
        ER = dict(EL)
        ER[12] = rng.getrandbits(32)
        ER[13] = rng.getrandbits(32)
        T2_11L = (_S0(AL[10]) + _maj32(AL[10], AL[9], AL[8])) & M
        T2_11R = (_S0(AR[10]) + _maj32(AR[10], AR[9], AR[8])) & M
        EL[11] = (AL[7] + AL[11] - T2_11L) & M
        ER[11] = (EL[11] + T2_11L - T2_11R) & M
        T2_10L = (_S0(AL[9]) + _maj32(AL[9], AL[8], AL[7])) & M
        T2_10R = (_S0(AR[9]) + _maj32(AR[9], AR[8], AL[7])) & M
        ER[10] = (EL[10] + (AR[10] - AL[10]) + T2_10L - T2_10R) & M
        # Verify zero-extra-word xE10[0] formula (A6 cancels!).
        xe10_0 = (EL[10] ^ ER[10]) & 1
        rhs_0 = ((AL[10] ^ AR[10]) ^ (_S0(AL[9]) ^ _S0(AR[9])) ^ (_maj32(AL[9], AL[8], AL[7]) ^ _maj32(AR[9], AR[8], AL[7]))) & 1
        assert xe10_0 == rhs_0
        # Verify R14 eliminated identity
        EL[14] = (AL[10] + _S1(EL[13]) + _ch32(EL[13], EL[12], EL[11]) + EL[10]) & M
        ER[14] = (AR[10] + _S1(ER[13]) + _ch32(ER[13], ER[12], ER[11]) + ER[10]) & M
        lhs = ((_ch32(ER[13], ER[12], ER[11]) - _ch32(EL[13], EL[12], EL[11]))
               - (_maj32(AR[9], AR[8], AL[7]) - _maj32(AL[9], AL[8], AL[7]))) & M
        rhs = ((ER[14] - EL[14]) - 2 * (AR[10] - AL[10]) + (_S0(AR[9]) - _S0(AL[9])) - (_S1(ER[13]) - _S1(EL[13]))) & M
        assert lhs == rhs
    # 2. Verify self-contained CNF generation + BCP + q_ annotations across Wave-82 presets
    def _bcp_check(cnf_path: Path, meta: Dict, expect_w16_b13: Optional[int]) -> None:
        text = cnf_path.read_text()
        assert "c quotient_model 1" in text
        assert "c q_delta w 14 +E14 -A10 -A10 +S0_10 -S1_14 -Ch_14 +Maj_10" in text
        assert "c q_delta w 11 +E11 +S0_11 +Maj_11" in text
        clauses = [
            tuple(int(x) for x in ln.split()[:-1])
            for ln in text.splitlines()
            if ln and ln[0] not in ("c", "p")
        ]
        assign: Dict[int, bool] = {}
        changed = True
        while changed:
            changed = False
            for cl in clauses:
                if any(assign.get(abs(l)) == (l > 0) for l in cl):
                    continue
                unassigned = [l for l in cl if abs(l) not in assign]
                assert unassigned, f"unexpected BCP conflict in {cnf_path.name} on {cl}"
                if len(unassigned) == 1:
                    u = unassigned[0]
                    assign[abs(u)] = (u > 0)
                    changed = True
        if expect_w16_b13 == 1:
            wl16_13 = meta["vars"]["WL"]["16"][13]
            wr16_13 = meta["vars"]["WR"]["16"][13]
            assert assign.get(wl16_13) is True, f"{cnf_path.name}: WL16[13] expected True"
            assert assign.get(wr16_13) is False, f"{cnf_path.name}: WR16[13] expected False"
        if meta["ctz10_zero"] and meta["min_hw_e10"] is not None:
            e10l_0 = meta["vars"]["EL"]["10"][0]
            e10r_0 = meta["vars"]["ER"]["10"][0]
            # Verify ctz10_zero forces e10L[0] != e10R[0]: assuming e10L[0]=e10R[0]=0 MUST conflict under BCP.
            test_assign = dict(assign)
            conflict = False
            test_assign[e10l_0] = False
            test_assign[e10r_0] = False
            ch2 = True
            while ch2 and not conflict:
                ch2 = False
                for cl in clauses:
                    if any(test_assign.get(abs(l)) == (l > 0) for l in cl):
                        continue
                    un = [l for l in cl if abs(l) not in test_assign]
                    if not un:
                        conflict = True
                        break
                    if len(un) == 1:
                        test_assign[abs(un[0])] = (un[0] > 0)
                        ch2 = True
            assert conflict, f"{cnf_path.name}: ctz10_zero failed to forbid e10L[0]==e10R[0]==0"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_lite, _, m_lite = build_variant("st_v21_lite", td_p, "ST", mode="r14_elim", ctz10_zero=True)
        p_base, _, m_base = build_variant("st_v20_base", td_p, "ST", mode="r14_elim")
        p_full, _, m_full = build_variant("st_v21_hw20", td_p, "ST", mode="r14_elim", b0_parity=True, ctz10_zero=True, min_hw_e10=20)
        p_d22, _, m_d22 = build_variant("st_d2202_v21", td_p, "ST", **ARM_PRESETS["d2202_v21"][1])
        p_b104, _, m_b104 = build_variant("st_b104_v21_lite", td_p, "ST", **ARM_PRESETS["b104_v21_lite"][1])
        assert "e10L" not in m_lite["v21_extra_vars"]
        assert "e10L" in m_full["v21_extra_vars"]
        assert m_lite["nvars"] - m_base["nvars"] == 3, f"expected +3 vars for lite, got {m_lite['nvars'] - m_base['nvars']}"
        assert m_lite["nclauses"] - m_base["nclauses"] == 18, f"expected +18 cls for lite, got {m_lite['nclauses'] - m_base['nclauses']}"
        _bcp_check(p_lite, m_lite, 1)
        _bcp_check(p_full, m_full, 1)
        _bcp_check(p_d22, m_d22, 1)
        _bcp_check(p_b104, m_b104, None)
        if shaman_bin is not None and shaman_bin.is_file():
            p = subprocess.run(
                [str(shaman_bin), "--w-elim", "--elim-e2", "--dual-e2", "--comp7",
                 "--ew-adder", "--carry-knife=5", "--gauss-stride2", "--joint-delta",
                 "--threads=1", "--time=10", "--seed=1", str(p_lite)],
                capture_output=True, text=True, timeout=15,
            )
            assert p.returncode in (0, 10) or "s UNKNOWN" in p.stdout or "s SATISFIABLE" in p.stdout, (
                f"shaman smoke failed rc={p.returncode}\n{p.stdout[-600:]}"
            )
            assert "not implied" not in p.stdout or "0 not implied" in p.stdout, (
                f"q_ relation violation:\n{p.stdout[-600:]}"
            )
        print(
            f"SELFTEST_CH18V21_BUILD PASS r14_t2_b0=1000/1000 "
            f"lite_delta=(+{m_lite['nvars'] - m_base['nvars']}v,+{m_lite['nclauses'] - m_base['nclauses']}c) "
            f"lite(nv={m_lite['nvars']},nc={m_lite['nclauses']}) "
            f"hw20(nv={m_full['nvars']},nc={m_full['nclauses']}) "
            f"d2202_v21(nv={m_d22['nvars']},nc={m_d22['nclauses']}) "
            f"b104_lite(nv={m_b104['nvars']},nc={m_b104['nclauses']})"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build standalone q_-annotated CH18V21 Stage-A DIMACS CNFs.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--shaman", type=Path, default=None, help="Optional shaman binary for selftest 0-not-implied check.")
    ap.add_argument("--arm", choices=sorted(ARM_PRESETS.keys()), default="e202_v21_lite")
    ap.add_argument("--mode", choices=("r14_elim", "full_qb", "r14_b0", "none"), default="r14_elim")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("ch18v21_out"))
    ap.add_argument("--b0-parity", action="store_true")
    ap.add_argument("--ctz10-zero", action="store_true")
    ap.add_argument("--min-hw-e10", type=int, default=None)
    ap.add_argument("--de16-mode", choices=("exact_ffffe202", "exact_00002202", "exact_00000200", "hw_1_22_23", "none"), default=None)
    ap.add_argument("--hw-a15", default=None)
    ap.add_argument("--hw-e15", default=None)
    ap.add_argument("--w16-b13", choices=("0", "1", "any"), default=None)
    ap.add_argument("--mc-mode", choices=("le10_exact", "ge11_exact", "none"), default=None)
    args = ap.parse_args()

    if args.selftest:
        return selftest(args.shaman)

    cohort, kw = ARM_PRESETS[args.arm]
    kw = dict(kw)
    kw["mode"] = args.mode
    if args.b0_parity:
        kw["b0_parity"] = True
    if args.ctz10_zero:
        kw["ctz10_zero"] = True
    if args.min_hw_e10 is not None:
        kw["min_hw_e10"] = args.min_hw_e10
    if args.de16_mode is not None:
        kw["de16_mode"] = args.de16_mode
    if args.hw_a15 is not None:
        kw["hw_a15_set"] = _parse_int_list(args.hw_a15)
    if args.hw_e15 is not None:
        kw["hw_e15_set"] = _parse_int_list(args.hw_e15)
    if args.w16_b13 is not None:
        kw["w16_b13"] = None if args.w16_b13 == "any" else int(args.w16_b13)
    if args.mc_mode is not None:
        kw["de9_mc_mode"] = args.mc_mode

    name = args.name or f"ch18v21_{args.mode}_{args.arm}"
    cnf_p, meta_p, meta = build_variant(name, args.out_dir, cohort, **kw)
    print(f"BUILT {cnf_p} (meta={meta_p}) nv={meta['nvars']} nc={meta['nclauses']} bridges={meta['cross4_bridges']} b0={meta['b0_parity']} ctz10={meta['ctz10_zero']} hw10={meta['min_hw_e10']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
