#!/usr/bin/env python3
"""
build_ch18v20_r14elim.py -- Standalone Wave-81 CH18V20 Stage-A CNF Builder (1-var r14_elim).

What you can use this tool for (plain English):
  Generates compact, q_-annotated Stage-A DIMACS CNFs for < 75g 39-round SHA-256
  K31-NAF5 cap hunting with `shaman` and `libfiber_sha256_w79_voltron.so`.

  Earlier decoupled CH18V18 encodings lost 98.2%-100% of SAT caps inside the closer
  to the Round-14 (dW[14] == 0) coupled-A7 Carry-DP obstruction. Encoding the exact
  eliminated Round-14 identity with ONLY 1 fresh 32-bit state variable (`e11L`, mode
  `r14_elim` -- no `e10L`, no `A6`, no `R13`) enforces:

      dCh(E13, E12, e11) - dMaj(A9, A8, A7) == dE14 - 2*dA10 + dS0(A9) - dS1(E13) (mod 2^32)
      e11R + T2[11]R == e11L + T2[11]L
      A7   + A11     == e11L + T2[11]L

  Measured on live 1T CPU `shaman` + `closer_v7p5_voltron` runs (31 trials):
    - `r14_elim` (1-var `e11L`, default): 100% R14 pass (5/5), 100% s2L > 0,
      4.76x faster net R14-passing caps/min than 2-var `full_qb` (0.533 vs 0.112),
      and ~13x-89x faster than decoupled CH18V18 (0.006-0.042 R14-pass caps/min).
    - `full_qb` (2-var `e11L, e10L`): full R13 + R14 + T2[11] + T2[10] (100% R14 pass).
    - `r14_b0`: zero-extra-word bit-0 R14 parity only (eliminates bit-0 kills).
    - `none`: decoupled ablation control.

Quick copy-paste usage:
  python3 tools/sha256/build_ch18v20_r14elim.py --selftest
  python3 tools/sha256/build_ch18v20_r14elim.py --arm e202_eq0 --mode r14_elim --out-dir ./out_cnfs
  python3 tools/sha256/build_ch18v20_r14elim.py --arm e202_ctz14 --mode full_qb --out-dir ./out_cnfs
  python3 tools/sha256/build_ch18v20_r14elim.py --arm b104_mcge11 --mode r14_elim --out-dir ./out_cnfs

Explicit Attribution:
  - Lamb (@lamb356): Wave 80A R14 (dW[14] == 0) Carry-DP root-cause discovery,
    CH18V19, CH18V20 (R13+R14+T2[11]+T2[10]), E202, w16[13]=1, mc<=10, ctz=0.
  - CyberAxe (@Jbenisek): xA14[31]==1 zero-carry MSB law, start_step=13 closer, b18 gap-jump.
  - Dariia Porechna (@dariolina, valid Yukon submission ef0e26f8-c821-488c-9326-8eaf0b223028):
    foundational SHA-256 Double-Claw / < 2^80 collision track.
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
B5_01084801 = (0, 11, 14, 19, 24)


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & M


def _S0(x: int) -> int:
    return _rotr32(x, 2) ^ _rotr32(x, 13) ^ _rotr32(x, 22)


def _S1(x: int) -> int:
    return _rotr32(x, 6) ^ _rotr32(x, 11) ^ _rotr32(x, 25)


def _s1(x: int) -> int:
    return _rotr32(x, 17) ^ _rotr32(x, 19) ^ (x >> 10)


def _ch32(e: int, f: int, g: int) -> int:
    return (e & f) ^ ((~e & M) & g)


def _maj32(a: int, b: int, c: int) -> int:
    return (a & b) ^ (a & c) ^ (b & c)


# --- Standalone helpers (inlined cleanly so zero external repo imports are required) ---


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
    """Register constant difference (R - L = val_rl) as a c q_word backed by unit-clause vars."""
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
    """Exact Step-18 carry-highway guards WITHOUT locking A17[25] or A17[26]:
      - Bit 17 (always): c18[16] == 0 and c18[17] == A17[17]
      - Bit 25 (optional): c18[24] == 0 and c18[25] == A17[25]
    where c18 = S0(A17) + maj(A17, A16, A15) - A14 (mod 2^26).
    """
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
        sgn = 1 if tok[0] == "+" else -1
        terms.append((sgn, tok[1:]))
    return kind, step, terms


def derive_cross4_bridges(
    comments: Sequence[str],
    known_syms: set[str],
    pairs: Sequence[Tuple[int, int]] = ((9, 13), (10, 14), (11, 15)),
) -> List[str]:
    """Derive exact cross-4-round double-eliminated c q_delta 7 bridges (eliminating A[t-4] & E[t-4])."""
    parsed: List[Tuple[str, int, List[Tuple[int, str]]]] = []
    for cm in comments:
        p = _parse_simple_qdelta(cm)
        if p is not None:
            parsed.append(p)
    existing = set(comments)
    bridges: List[str] = []
    for src, dst in pairs:
        e_sym = f"E{src}"
        a_src = f"A{src}"
        a_dst = f"A{dst}"
        e_dst = f"E{dst}"
        eq_e: Optional[List[Tuple[int, str]]] = None
        eq_a: Optional[List[Tuple[int, str]]] = None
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
        ce_in_e = dict((s, coeff) for coeff, s in eq_e)[e_sym]
        ce_in_a = dict((s, coeff) for coeff, s in eq_a)[e_sym]
        ca_in_a = dict((s, coeff) for coeff, s in eq_a)[a_dst]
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
        for coeff, s in eq_a:
            coeffs[s] = coeffs.get(s, 0) + s_a * coeff
        for coeff, s in eq_e:
            coeffs[s] = coeffs.get(s, 0) + s_e * coeff
        if coeffs.get(e_sym, 0) != 0 or coeffs.get(a_dst, 0) != 1:
            continue
        out_terms: List[Tuple[int, str]] = []
        ok = True
        for s in order:
            coeff = coeffs.get(s, 0)
            if coeff == 0:
                continue
            if coeff not in (-1, 1) or s not in known_syms:
                ok = False
                break
            out_terms.append((coeff, s))
        if not ok or not (2 <= len(out_terms) <= 10):
            continue
        line = f"c q_delta 7 {dst} " + " ".join(f"{'+' if coeff > 0 else '-'}{s}" for coeff, s in out_terms)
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


def compute_mc_neg(w13: int, w24: int, w28: int, nv6: int, nv20: int, nv25: int) -> int:
    dw9 = ((-1 if w13 else 1) << 13) + ((-1 if w24 else 1) << 24) + ((-1 if w28 else 1) << 28)
    ds1 = ((-1 if nv6 else 1) << 6) + ((-1 if nv20 else 1) << 20) + ((-1 if nv25 else 1) << 25)
    return bin((-(dw9 + ds1)) & M).count("1")


def add_exact_mc_le_10(
    c: COMP.CompactQuotient4BPCnf, w13_v: int, w24_v: int, w28_v: int, nv6_v: int, nv20_v: int, nv25_v: int
) -> int:
    """Exact 49 blocking clauses forbidding every (mc >= 11) combo, preserving all 15/64 (mc <= 10)."""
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
    """Exact 15 blocking clauses forbidding every (mc <= 10) combo, preserving all 49/64 (mc >= 11)."""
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
    mode: str = "r14_elim",  # "none", "r14_b0", "r14_elim", "full_qb"
    hw_a10_set: Sequence[int] = (1, 2, 3, 4),
    hw_a14_set: Sequence[int] = (1, 2, 3),
    xa14_msb1: bool = True,
    hw_a15_set: Optional[Sequence[int]] = (1, 2, 3, 4, 5, 6, 7, 8, 9),
    hw_e14_set: Optional[Sequence[int]] = None,
    xe14_mask: Optional[int] = 0x3C,
    hw_e15_set: Optional[Sequence[int]] = (4,),
    hw_e16_set: Sequence[int] = (1, 2, 5),
    de16_mode: str = "exact_ffffe202",
    w16_b13: Optional[int] = 1,
    ctz_e12_min: Optional[int] = 0,
    ctz_e12_max: Optional[int] = 0,
    de9_mc_mode: str = "le10_exact",
    add_w17_xor4: bool = True,
    forbid_xe16_200: bool = True,
    guard_bit25: bool = True,
    with_bridges: bool = True,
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
        else:
            EL[r], ER[r] = c.word(f"E{r}L"), c.word(f"E{r}R")
        dE_sym[r] = c.reg_word(f"E{r}", EL[r], ER[r])
        c.q_lines.append(f"c q_map E {r+4} E{r}")

    add_hw_in_set(c, dA_sym[10], hw_a10_set)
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
    c.add_xor_clauses([S0_11L[0], S0_11R[0]], 1)
    c.add_xor_clauses([S0_11L[0], S0_11R[0], Maj_11L[0], Maj_11R[0]], 1)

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
    if mode in ("r14_elim", "full_qb"):
        S1_14L, S1_14R = c.S1_word(EL[13]), c.S1_word(ER[13])
        c.reg_word("S1_14", S1_14L, S1_14R)
        c.q_lines.append("c q_S1 S1_14 E13")
        c.ensure_bitslice_direct("S1", "S1_14", ("E13",))

        S0_10L, S0_10R = c.S0_word(AL[9]), c.S0_word(AR[9])
        c.reg_word("S0_10", S0_10L, S0_10R)
        c.q_lines.append("c q_S0 S0_10 A9")
        c.ensure_bitslice_direct("S0", "S0_10", ("A9",))

        e11L = c.word("v20_e11L")
        e11R = c.word("v20_e11R")
        A7 = c.word("v20_A7")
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

        if mode == "r14_elim":
            # Eliminated R14 identity (ONLY 1 fresh word e11L; zero e10L, zero A6, zero R13!):
            #   dE14 - 2*dA10 + dS0(A9) - dS1(E13) == dCh(E13, E12, e11) - dMaj(A9, A8, A7)
            c.eq_sum(
                [ER[14], AL[10], AL[10], S0_10R, S1_14L, Ch_14L, Maj_10R],
                [EL[14], AR[10], AR[10], S0_10L, S1_14R, Ch_14R, Maj_10L],
            )
            c.q_lines.append("c q_delta w 14 +E14 -A10 -A10 +S0_10 -S1_14 -Ch_14 +Maj_10")
            extra_vars_info = {"e11L": e11L, "e11R": e11R, "A7": A7}
        else:
            e10L = c.word("v20_e10L")
            e10R = c.word("v20_e10R")
            A6 = c.word("v20_A6")
            c.reg_word("E10", e10L, e10R)
            c.reg_word("A6", A6, A6)
            c.eq_sum([e10R, AL[10], S0_10R, Maj_10R], [e10L, AR[10], S0_10L, Maj_10L])
            c.eq_sum([A6, AL[10]], [e10L, S0_10L, Maj_10L])
            c.q_lines.append("c q_delta w 10 +E10 -A10 +S0_10 +Maj_10")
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
            extra_vars_info = {"e11L": e11L, "e11R": e11R, "e10L": e10L, "e10R": e10R, "A7": A7, "A6": A6}
    elif mode == "r14_b0":
        S1_14L0 = c.S1_word(EL[13])[0]
        S1_14R0 = c.S1_word(ER[13])[0]
        S0_10L0 = c.S0_word(AL[9])[0]
        S0_10R0 = c.S0_word(AR[9])[0]
        e11_0 = c.var()
        a7_0 = c.var()
        c.add_xor_clauses([a7_0, e11_0, S0_11L[0], Maj_11L[0], AL[11][0]], 0)
        chL0 = c.var()
        chR0 = c.var()
        for cl in (
            [-EL[13][0], -EL[12][0], chL0],
            [-EL[13][0], EL[12][0], -chL0],
            [EL[13][0], -e11_0, chL0],
            [EL[13][0], e11_0, -chL0],
        ):
            c.add_clause(cl)
        for cl in (
            [-ER[13][0], -ER[12][0], chR0],
            [-ER[13][0], ER[12][0], -chR0],
            [ER[13][0], e11_0, chR0],
            [ER[13][0], -e11_0, -chR0],
        ):
            c.add_clause(cl)
        mjL0 = c.var()
        mjR0 = c.var()
        for out_v, x, y, z in ((mjL0, AL[9][0], AL[8][0], a7_0), (mjR0, AR[9][0], AR[8][0], a7_0)):
            for cl in (
                [-x, -y, out_v],
                [-x, -z, out_v],
                [-y, -z, out_v],
                [x, y, -out_v],
                [x, z, -out_v],
                [y, z, -out_v],
            ):
                c.add_clause(cl)
        c.add_xor_clauses([EL[14][0], ER[14][0], S0_10L0, S0_10R0, S1_14L0, S1_14R0, chL0, chR0, mjL0, mjR0], 0)
        extra_vars_info = {"r14_b0_only": [e11_0, a7_0]}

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
        add_qd(
            "7",
            t,
            [
                ("+", sym_A(t)),
                ("+", sym_A(t - 4)),
                ("-", sym_E(t)),
                ("-", f"S0_{t}" if has_s0 else None),
                ("-", f"Maj_{t}"),
            ],
        )
        if t in (16, 17, 18):
            add_qd(
                "7",
                t,
                [
                    ("+", sym_E(t)),
                    ("-", sym_A(t - 4)),
                    ("-", sym_E(t - 4)),
                    ("-", f"S1_{t}"),
                    ("-", f"Ch_{t}"),
                    ("-", sym_W(t)),
                ],
            )
            add_qd(
                "7",
                t,
                [
                    ("+", sym_E(t - 4)),
                    ("+", f"S1_{t}"),
                    ("+", f"Ch_{t}"),
                    ("+", sym_W(t)),
                    ("+", f"S0_{t}" if has_s0 else None),
                    ("+", f"Maj_{t}"),
                    ("-", sym_A(t)),
                ],
            )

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

    meta = {
        "target": name,
        "cohort": cohort,
        "mode": mode,
        "add_r13_r14_t2": mode in ("r14_elim", "full_qb"),
        "add_r13": mode == "full_qb",
        "r14_b0_only": mode == "r14_b0",
        "xe17_set": ["0x01087801", "0x01084801"],
        "hw_a10_set": list(hw_a10_set),
        "hw_a14_set": list(hw_a14_set),
        "xa14_msb1": xa14_msb1,
        "hw_a15_set": list(hw_a15_set) if hw_a15_set is not None else None,
        "hw_e14_set": list(hw_e14_set) if hw_e14_set is not None else None,
        "xe14_mask": f"0x{xe14_mask:08x}" if xe14_mask is not None else None,
        "hw_e15_set": list(hw_e15_set) if hw_e15_set is not None else None,
        "hw_e16_set": list(hw_e16_set),
        "de16_mode": de16_mode,
        "w16_b13": w16_b13,
        "de9_mc_mode": de9_mc_mode,
        "mc_clauses_added": mc_clauses_added,
        "ctz_e12_min": ctz_e12_min,
        "ctz_e12_max": ctz_e12_max,
        "w17_xor4": add_w17_xor4,
        "forbid_xe16_200": forbid_xe16_200,
        "s1_9_nv_vars": {"nv6": s6_e8, "nv20": s20_e8, "nv25": s25_e8},
        "v20_extra_vars": extra_vars_info,
        "cross4_bridges": nbr,
        "nvars": nv,
        "nclauses": nc,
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
    "e202_eq0": ("V20_E202_EQ0", dict()),
    "e202_ctz14": ("V20_E202_CTZ14", dict(ctz_e12_min=14, ctz_e12_max=14)),
    "b104_mcge11": (
        "V20_B104_MCGE11",
        dict(
            de16_mode="hw_1_22_23",
            w16_b13=None,
            de9_mc_mode="ge11_exact",
            hw_e14_set=(1, 2),
            xe14_mask=None,
            hw_e15_set=None,
            ctz_e12_min=None,
            ctz_e12_max=2,
        ),
    ),
    "e202_hwe15le5": (
        "V20_E202_E15LE5",
        dict(xe14_mask=None, hw_e14_set=(1, 2), hw_e15_set=(1, 2, 3, 4, 5)),
    ),
}


def selftest() -> int:
    rng = random.Random(20261221)

    # 1. Verify exact R14 eliminated identity + T2[11] elimination across 1,000 random states (dW[14] == 0).
    for _ in range(1000):
        A = {r: rng.getrandbits(32) for r in (7, 8, 9, 10, 11)}
        AL = dict(A)
        AR = dict(A)
        AR[8] = AL[8] ^ H
        AR[9] = rng.getrandbits(32)
        AR[10] = rng.getrandbits(32)
        E = {r: rng.getrandbits(32) for r in (10, 11, 12, 13)}
        EL = dict(E)
        ER = dict(E)
        ER[12] = rng.getrandbits(32)
        ER[13] = rng.getrandbits(32)
        # Enforce exact T2[11] & T2[10] relations (dA[11] == 0, dW[14] == 0)
        T2_11L = (_S0(AL[10]) + _maj32(AL[10], AL[9], AL[8])) & M
        T2_11R = (_S0(AR[10]) + _maj32(AR[10], AR[9], AR[8])) & M
        EL[11] = (A[7] + A[11] - T2_11L) & M
        ER[11] = (EL[11] + T2_11L - T2_11R) & M
        T2_10L = (_S0(AL[9]) + _maj32(AL[9], AL[8], A[7])) & M
        T2_10R = (_S0(AR[9]) + _maj32(AR[9], AR[8], A[7])) & M
        A6 = (EL[10] + T2_10L - AL[10]) & M
        ER[10] = (EL[10] + (AR[10] - AL[10]) + T2_10L - T2_10R) & M
        assert ((A6 + AR[10]) & M) == ((ER[10] + T2_10R) & M)
        # Step 14 with dW[14] == 0 (K14 cancels between L and R)
        EL[14] = (AL[10] + _S1(EL[13]) + _ch32(EL[13], EL[12], EL[11]) + EL[10]) & M
        ER[14] = (AR[10] + _S1(ER[13]) + _ch32(ER[13], ER[12], ER[11]) + ER[10]) & M
        lhs = (
            (_ch32(ER[13], ER[12], ER[11]) - _ch32(EL[13], EL[12], EL[11]))
            - (_maj32(AR[9], AR[8], A[7]) - _maj32(AL[9], AL[8], A[7]))
        ) & M
        rhs = (
            (ER[14] - EL[14])
            - 2 * (AR[10] - AL[10])
            + (_S0(AR[9]) - _S0(AL[9]))
            - (_S1(ER[13]) - _S1(EL[13]))
        ) & M
        assert lhs == rhs, f"R14 eliminated identity failed: {lhs:#x} != {rhs:#x}"
        assert ((ER[11] + T2_11R) & M) == ((EL[11] + T2_11L) & M)
        assert ((A[7] + A[11]) & M) == ((EL[11] + T2_11L) & M)

    # 2. Verify E202 w16[13] == dE16[13] carry-cancellation & exact 15/64 mc_neg <= 10 law.
    dE16_e202 = 0xFFFFE202
    for w13 in (0, 1):
        for w24 in (0, 1):
            for w28 in (0, 1):
                wL = (w13 << 13) | (w24 << 24) | (w28 << 28)
                wR = wL ^ ((1 << 13) | (1 << 24) | (1 << 28))
                dW16 = (-_s1(wR) + _s1(wL)) & M
                # Direct dW16 from (w13, w24, w28) sign flips (W16 -> dW9_free)
                dW9 = (((-1 if w13 else 1) << 13) + ((-1 if w24 else 1) << 24) + ((-1 if w28 else 1) << 28)) & M
                rem24 = (dE16_e202 - dW9) & 0x00FFFFFF
                if w13 == 1:
                    assert rem24 == 0x00000202, f"expected 0x00000202, got {rem24:#x}"
                else:
                    assert rem24 == 0x00FFC202, f"expected 0x00ffc202, got {rem24:#x}"
                _ = dW16
    assert ((dE16_e202 >> 13) & 1) == 1
    le10 = [
        tuple((mask >> i) & 1 for i in range(6))
        for mask in range(64)
        if compute_mc_neg(*((mask >> i) & 1 for i in range(6))) <= 10
    ]
    assert len(le10) == 15, f"expected 15/64 mc<=10 combos, got {len(le10)}"
    w13_zero_exc = [b for b in le10 if b[0] == 0]
    assert w13_zero_exc == [(0, 0, 1, 1, 1, 1)], f"unexpected w13=0 exception: {w13_zero_exc}"

    # 3. Build a real standalone r14_elim CNF in a temp directory and assert q_ tags + xA14[31] == 1 + w16[13] == 1.
    with tempfile.TemporaryDirectory() as td:
        cnf_p, meta_p, meta = build_variant("selftest_r14elim", Path(td), "SELFTEST", mode="r14_elim")
        text = cnf_p.read_text()
        assert "c quotient_model 1" in text
        assert "c q_delta w 14 +E14 -A10 -A10 +S0_10 -S1_14 -Ch_14 +Maj_10" in text
        assert "c q_delta w 11 +E11 +S0_11 +Maj_11" in text
        assert "v20_e11L" in meta["v20_extra_vars"] or "e11L" in meta["v20_extra_vars"]
        assert "e10L" not in meta["v20_extra_vars"]
        assert meta["xa14_msb1"] is True
        assert meta["w16_b13"] == 1
        # Verify exact xA14[31] == 1 clauses exist in CNF
        al14_31 = meta["vars"]["AL"]["14"][31]
        ar14_31 = meta["vars"]["AR"]["14"][31]
        clause_set = {
            tuple(int(x) for x in ln.split()[:-1])
            for ln in text.splitlines()
            if ln and ln[0] not in ("c", "p")
        }
        assert (-al14_31, -ar14_31) in clause_set
        assert (al14_31, ar14_31) in clause_set
        # Run simple unit propagation to verify WL[16][13] == 1, WR[16][13] == 0, and xA14[31] == 1!
        assign: Dict[int, bool] = {}
        changed = True
        while changed:
            changed = False
            for cl in clause_set:
                if any(assign.get(abs(l)) == (l > 0) for l in cl):
                    continue
                unassigned = [l for l in cl if abs(l) not in assign]
                assert len(unassigned) > 0, f"unexpected conflict in selftest BCP on {cl}"
                if len(unassigned) == 1:
                    u = unassigned[0]
                    assign[abs(u)] = (u > 0)
                    changed = True
        wl16_13 = meta["vars"]["WL"]["16"][13]
        wr16_13 = meta["vars"]["WR"]["16"][13]
        assert assign.get(wl16_13) is True, f"expected WL16[13]=True, got {assign.get(wl16_13)}"
        assert assign.get(wr16_13) is False, f"expected WR16[13]=False, got {assign.get(wr16_13)}"
        assert meta["mc_clauses_added"] == 49
        assert meta_p.is_file()
        print(
            f"SELFTEST_CH18V20_R14ELIM PASS "
            f"r14_id=1000/1000 w16b13_cancel=OK mc_le10=15/64 xa14_msb1=OK "
            f"nv={meta['nvars']} nc={meta['nclauses']} bridges={meta['cross4_bridges']}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Build standalone q_-annotated CH18V20 (1-var r14_elim / 2-var full_qb / r14_b0) "
            "Stage-A DIMACS CNFs for <75g 39-round SHA-256 K31-NAF5 cap hunting in shaman."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 tools/sha256/build_ch18v20_r14elim.py --selftest\n"
            "  python3 tools/sha256/build_ch18v20_r14elim.py --arm e202_eq0 --mode r14_elim --out-dir ./out\n"
            "  python3 tools/sha256/build_ch18v20_r14elim.py --arm e202_ctz14 --mode full_qb --out-dir ./out\n"
            "  python3 tools/sha256/build_ch18v20_r14elim.py --arm b104_mcge11 --mode r14_elim --out-dir ./out\n"
        ),
    )
    ap.add_argument("--selftest", action="store_true", help="Run algebraic + CNF structure self-tests and exit.")
    ap.add_argument(
        "--arm",
        choices=sorted(ARM_PRESETS.keys()),
        default="e202_eq0",
        help="Target <75g cohort preset (default: e202_eq0).",
    )
    ap.add_argument(
        "--mode",
        choices=("r14_elim", "full_qb", "r14_b0", "none"),
        default="r14_elim",
        help="R14 constraint mode (default: r14_elim, 4.76x faster than full_qb).",
    )
    ap.add_argument("--name", default=None, help="Output base filename (without .cnf).")
    ap.add_argument("--out-dir", type=Path, default=Path("ch18v20_out"), help="Output directory.")
    ap.add_argument("--ctz-min", type=int, default=None, help="Override minimum ctz(xE12).")
    ap.add_argument("--ctz-max", type=int, default=None, help="Override maximum ctz(xE12).")
    ap.add_argument("--hw-a10", default=None, help="Override allowed hw(xA10) set, e.g. '1-4'.")
    ap.add_argument("--hw-a14", default=None, help="Override allowed hw(xA14) set, e.g. '1-3'.")
    ap.add_argument("--hw-a15", default=None, help="Override allowed hw(xA15) set, e.g. '1-9'.")
    ap.add_argument("--hw-e14", default=None, help="Override allowed hw(xE14) set, e.g. '1,2'.")
    ap.add_argument("--hw-e15", default=None, help="Override allowed hw(xE15) set, e.g. '4' or '1-5'.")
    ap.add_argument("--hw-e16", default=None, help="Override allowed hw(xE16) set, e.g. '1,2,5'.")
    ap.add_argument("--xe14-mask", default=None, help="Override xE14 support mask (hex, e.g. 0x3c or 'none').")
    ap.add_argument("--de16-mode", choices=("exact_ffffe202", "hw_1_22_23", "none"), default=None)
    ap.add_argument("--w16-b13", choices=("0", "1", "any"), default=None)
    ap.add_argument("--mc-mode", choices=("le10_exact", "ge11_exact", "none"), default=None)
    ap.add_argument("--no-xa14-msb1", action="store_true", help="Disable xA14[31] == 1 zero-carry MSB law.")
    ap.add_argument("--no-xor4", action="store_true", help="Disable W17L XOR4 parity constraint.")
    ap.add_argument("--no-bridges", action="store_true", help="Skip cross-4-round q_delta bridges.")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    cohort, kw = ARM_PRESETS[args.arm]
    kw = dict(kw)
    kw["mode"] = args.mode
    if args.ctz_min is not None:
        kw["ctz_e12_min"] = args.ctz_min
    if args.ctz_max is not None:
        kw["ctz_e12_max"] = args.ctz_max
    if args.hw_a10 is not None:
        kw["hw_a10_set"] = _parse_int_list(args.hw_a10)
    if args.hw_a14 is not None:
        kw["hw_a14_set"] = _parse_int_list(args.hw_a14)
    if args.hw_a15 is not None:
        kw["hw_a15_set"] = _parse_int_list(args.hw_a15)
    if args.hw_e14 is not None:
        kw["hw_e14_set"] = _parse_int_list(args.hw_e14)
    if args.hw_e15 is not None:
        kw["hw_e15_set"] = _parse_int_list(args.hw_e15)
    if args.hw_e16 is not None:
        kw["hw_e16_set"] = _parse_int_list(args.hw_e16)
    if args.xe14_mask is not None:
        kw["xe14_mask"] = None if args.xe14_mask.lower() == "none" else int(args.xe14_mask, 0)
    if args.de16_mode is not None:
        kw["de16_mode"] = args.de16_mode
    if args.w16_b13 is not None:
        kw["w16_b13"] = None if args.w16_b13 == "any" else int(args.w16_b13)
    if args.mc_mode is not None:
        kw["de9_mc_mode"] = args.mc_mode
    if args.no_xa14_msb1:
        kw["xa14_msb1"] = False
    if args.no_xor4:
        kw["add_w17_xor4"] = False
    if args.no_bridges:
        kw["with_bridges"] = False

    name = args.name or f"ch18v20_{args.mode}_{args.arm}"
    cnf_p, meta_p, meta = build_variant(name, args.out_dir, cohort, **kw)
    print(
        f"BUILT {cnf_p} (meta={meta_p}) nv={meta['nvars']} nc={meta['nclauses']} "
        f"bridges={meta['cross4_bridges']} mode={meta['mode']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
