#!/usr/bin/env python3
"""signed3_sat_builder.py — 3-State Signed-Modular (`adp^xor`) SAT Builder,
Exact `adp^xor`/`adp^rotr` Trail Scorer, & `Blake3R4Weaknesses` Guardrails for BLAKE3.

Builds DIMACS CNFs compatible with both `blake3_shaman --sat --no-prop` and `kissat --sat`
for BLAKE3 `r=3` and `r=4` (plus arbitrary `--half-rounds`, `--two-block`, `--merkle-parent`,
and `--iv standard|free-cv` supporting 2-block `dCV1 != 0` `+32b` DoF analysis).

Features:
  1. Exact 2-bit/word 3-state signed-modular `{ZERO, PURE_MSB, HAS_LO}` encoding:
       - class 0: ZERO     (d == 0)
       - class 1: PURE_MSB (d == 2^(w-1))
       - class 2: HAS_LO   (d & (2^(w-1) - 1) != 0)
     Every active non-MSB XOR pays `-log2(adp^xor) >= 1.000` bit unconditionally, and all
     four BLAKE3 rotations map `PURE_MSB -> HAS_LO` deterministically.
  2. Built-in `--guardrails` pre-checker rejecting provably impossible subsets before SAT:
       - `arx_round_msg_injective`: rejects any `dS_R2 = 0 -> dS_R3 = 0` full-512b re-collision
         query across all 65,535 nonempty message subsets (all widths, all rotations, all algebras).
       - `arx_diag_only_inactive_partner_no_folded_collision`: rejects `R3_Diag`-only subsets
         from `dS_R2 = 0` leaving either partner of `(G4 <-> G6)` or `(G5 <-> G7)` inactive.
       - Neon's globally UNSAT shifted `{2,3,11,13}` dead-ends (`000f_0011` shifts
         `s = 2, 4..11`, `0003_0005_s13`, and `1df0_2210_s1`, even with 100% free CV).
       - Advisory/hard walls for `fold256_nontriv r=4 {0,4}` at `cap <= 40` and `3R lemma-l`
         at `cap <= 30`.
       - `freeCV` DoF phase-transition report (`-224b` fixed-IV vs `+32b` 2-block `freeCV`).
  3. Exact 8-state Lipmaa-Wallen-Dumas `adp^xor` + 4-case `adp^rotr` signed-modular scorer
     (alongside Lipmaa-Moriai `xdp^+`) with exhaustive `--self-test` (`4,096/4,096` 4-bit
     `adp^xor`, `1,048,576` 5-bit 3-state transitions, and exhaustive 6-bit `adp^rotr`).

Attribution:
  - Devon Jonte (`devonjonte/hash-collision-frontier`) for the 3-state signed-modular
    `{ZERO, PURE_MSB, HAS_LO}` SAT abstraction, 8-state `adp^xor` + 4-case `adp^rotr` exact
    scorer, and `Blake3R4Weaknesses` impossibility guardrails.
  - `@omergoldz` for the 3-round `{2, 3, 11, 13}` BLAKE3 differential skeleton.
  - Zero reuse of external `@omergoldz` witnesses.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import blake3_ref as b3ref

MASK32 = 0xFFFFFFFF
COL = ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15))
DIAG = ((0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14))
PERM = b3ref.PERMUTATION

# 3-state signed-modular transition laws (valid for all bit-widths w >= 2)
ADD_XOR_ALLOWED = frozenset({
    (0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0),
    (0, 2, 2), (2, 0, 2), (1, 2, 2), (2, 1, 2),
    (2, 2, 0), (2, 2, 1), (2, 2, 2),
})
ROT_ALLOWED = frozenset({(0, 0), (1, 2), (2, 1), (2, 2)})
STATE_CODES = ((0, 0), (0, 1), (1, 0))  # (lo, hi) -> {0: ZERO, 1: PURE_MSB, 2: HAS_LO}
STATE_NAMES = ("ZERO", "PURE_MSB", "HAS_LO")

# Empirically proven globally UNSAT shifted {2,3,11,13} (d2, d3) pairs (free-CV, zero bridges)
UNSAT_000F_SHIFTS: Tuple[int, ...] = (2, 4, 5, 6, 7, 8, 9, 10, 11)
UNSAT_SHIFTED_D2_D3: Dict[Tuple[int, int], str] = {
    **{(0x000F << s, 0x0011 << s): f"000f_0011_s{s}" for s in UNSAT_000F_SHIFTS},
    (0x0003 << 13, 0x0005 << 13): "0003_0005_s13",
    (0x1DF0 << 1, 0x2210 << 1): "1df0_2210_s1",
}


# ---------------------------------------------------------------------------
# Constant-folding DIMACS CNF builder (zero external dependencies)
# ---------------------------------------------------------------------------
class SignedCNF:
    """Minimal constant-folding DIMACS CNF builder (var 1 fixed TRUE; -1 FALSE)."""

    def __init__(self) -> None:
        self.nv: int = 1
        self.cl: List[List[int]] = [[1]]
        self.T: int = 1
        self.F: int = -1
        self.comments: List[str] = []

    def new(self) -> int:
        self.nv += 1
        return self.nv

    def add(self, clause: Sequence[int]) -> None:
        # Eager tautology / constant-literal pruning
        out: List[int] = []
        seen: Set[int] = set()
        for lit in clause:
            if lit == self.T:
                return
            if lit == self.F:
                continue
            if -lit in seen:
                return
            if lit not in seen:
                seen.add(lit)
                out.append(lit)
        self.cl.append(out)

    def at_most_k(self, xs: Sequence[int], k: int) -> None:
        """Sinz sequential counter encoding sum(xs) <= k."""
        trues = sum(1 for v in xs if v == self.T)
        lits = [v for v in xs if v != self.F and v != self.T]
        k -= trues
        if k < 0:
            self.cl.append([])
            return
        n = len(lits)
        if k >= n:
            return
        if k == 0:
            for v in lits:
                self.add([-v])
            return
        s = [[self.new() for _ in range(k)] for _ in range(n - 1)]
        self.add([-lits[0], s[0][0]])
        for j in range(1, k):
            self.add([-s[0][j]])
        for i in range(1, n - 1):
            self.add([-lits[i], s[i][0]])
            self.add([-s[i - 1][0], s[i][0]])
            for j in range(1, k):
                self.add([-lits[i], -s[i - 1][j - 1], s[i][j]])
                self.add([-s[i - 1][j], s[i][j]])
            self.add([-lits[i], -s[i - 1][k - 1]])
        self.add([-lits[n - 1], -s[n - 2][k - 1]])

    def write_dimacs(self, path: str | os.PathLike[str]) -> Tuple[int, int]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for c in self.comments:
                f.write(f"c {c}\n")
            f.write(f"p cnf {self.nv} {len(self.cl)}\n")
            for cl in self.cl:
                f.write(" ".join(map(str, cl)) + " 0\n")
        return self.nv, len(self.cl)


# ---------------------------------------------------------------------------
# 3-State Signed-Modular Constraint Primitives
# ---------------------------------------------------------------------------
def _new_st(cnf: SignedCNF) -> Tuple[int, int]:
    lo, hi = cnf.new(), cnf.new()
    cnf.add([-lo, -hi])  # forbid (1, 1)
    return (lo, hi)


def _c_addxor(cnf: SignedCNF, x: Tuple[int, int], y: Tuple[int, int], z: Tuple[int, int]) -> None:
    for cx, (xl, xh) in enumerate(STATE_CODES):
        for cy, (yl, yh) in enumerate(STATE_CODES):
            for cz, (zl, zh) in enumerate(STATE_CODES):
                if (cx, cy, cz) not in ADD_XOR_ALLOWED:
                    cnf.add([
                        (-v if val else v)
                        for v, val in (
                            (x[0], xl), (x[1], xh),
                            (y[0], yl), (y[1], yh),
                            (z[0], zl), (z[1], zh),
                        )
                    ])


def _c_rotr(cnf: SignedCNF, x: Tuple[int, int], y: Tuple[int, int]) -> None:
    for cx, (xl, xh) in enumerate(STATE_CODES):
        for cy, (yl, yh) in enumerate(STATE_CODES):
            if (cx, cy) not in ROT_ALLOWED:
                cnf.add([
                    (-v if val else v)
                    for v, val in ((x[0], xl), (x[1], xh), (y[0], yl), (y[1], yh))
                ])


def _xor_cost_bit(cnf: SignedCNF, u: Tuple[int, int], v: Tuple[int, int], w: Tuple[int, int]) -> int:
    """Boolean indicator `b <=> (u==HAS_LO || v==HAS_LO || w==HAS_LO)`.

    By `adp_xor_lowest_active_nonmsb_exact_half` (Devon Jonte), every such XOR pays
    `-log2(adp^xor) >= 1.000` bit unconditionally.
    """
    b = cnf.new()
    cnf.add([-u[0], b])
    cnf.add([-v[0], b])
    cnf.add([-w[0], b])
    cnf.add([-b, u[0], v[0], w[0]])
    return b


def _add_b3_block(
    cnf: SignedCNF,
    cv_in: Sequence[Tuple[int, int]],
    m: Sequence[Tuple[int, int]],
    hr: int,
    out_zero: bool = False,
    r0_free: bool = False,
    fold_out: bool = True,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    z = (cnf.F, cnf.F)
    s = list(cv_in) + [z] * 8
    cb: List[int] = []
    cm = list(m)
    for h in range(hr):
        pairs = COL if h % 2 == 0 else DIAG
        off = 0 if h % 2 == 0 else 8
        for gi, (ia, ib, ic, id_) in enumerate(pairs):
            mx, my = cm[off + 2 * gi], cm[off + 2 * gi + 1]
            t1 = _new_st(cnf); _c_addxor(cnf, s[ia], s[ib], t1)
            a1 = _new_st(cnf); _c_addxor(cnf, t1, mx, a1)
            x1 = _new_st(cnf); _c_addxor(cnf, s[id_], a1, x1)
            d1 = _new_st(cnf); _c_rotr(cnf, x1, d1)
            c1 = _new_st(cnf); _c_addxor(cnf, s[ic], d1, c1)
            x2 = _new_st(cnf); _c_addxor(cnf, s[ib], c1, x2)
            b1 = _new_st(cnf); _c_rotr(cnf, x2, b1)
            t2 = _new_st(cnf); _c_addxor(cnf, a1, b1, t2)
            a2 = _new_st(cnf); _c_addxor(cnf, t2, my, a2)
            x3 = _new_st(cnf); _c_addxor(cnf, d1, a2, x3)
            d2 = _new_st(cnf); _c_rotr(cnf, x3, d2)
            c2 = _new_st(cnf); _c_addxor(cnf, c1, d2, c2)
            x4 = _new_st(cnf); _c_addxor(cnf, b1, c2, x4)
            b2 = _new_st(cnf); _c_rotr(cnf, x4, b2)
            if not (r0_free and h < 2):
                for u, v, w in ((s[id_], a1, x1), (s[ib], c1, x2), (d1, a2, x3), (b1, c2, x4)):
                    cb.append(_xor_cost_bit(cnf, u, v, w))
            s[ia], s[ib], s[ic], s[id_] = a2, b2, c2, d2
        if h % 2 == 1:
            cm = [cm[p] for p in PERM]

    cv_out: List[Tuple[int, int]] = []
    for i in range(8):
        if fold_out:
            o = z if out_zero else _new_st(cnf)
            _c_addxor(cnf, s[i], s[i + 8], o)
            if out_zero:
                cb.append(_xor_cost_bit(cnf, s[i], s[i + 8], z))
            else:
                cb.append(_xor_cost_bit(cnf, s[i], s[i + 8], o))
            cv_out.append(o)
        else:
            if out_zero:
                cnf.add([-s[i][0]]); cnf.add([-s[i][1]])
                cnf.add([-s[i + 8][0]]); cnf.add([-s[i + 8][1]])
            cv_out.append(s[i])
    return cv_out, cb


def build_signed3_cnf(
    rounds: int = 3,
    half_rounds: Optional[int] = None,
    iv_mode: str = "standard",
    fold_out: bool = True,
    r0_free: bool = False,
    active_words: Optional[Set[int]] = None,
    max_nonmsb: Optional[int] = None,
    two_block: bool = False,
    merkle_parent: bool = False,
    force_nonzero_dcv: bool = False,
) -> Tuple[SignedCNF, Dict[str, object]]:
    """Build a 3-state signed-modular `{ZERO, PURE_MSB, HAS_LO}` CNF for BLAKE3."""
    hr = (2 * rounds) if half_rounds is None else half_rounds
    free_cv = (iv_mode == "free-cv")
    cnf = SignedCNF()
    z = (cnf.F, cnf.F)

    if two_block:
        m0 = [_new_st(cnf) for _ in range(16)]
        cnf.add([v for st in m0 for v in st])
        cv1, cb0 = _add_b3_block(cnf, [z] * 8, m0, hr, out_zero=False, r0_free=r0_free, fold_out=True)
        # Require non-zero chaining-value differential dCV1 != 0 (+32b DoF lane)
        cnf.add([v for st in cv1 for v in st])
        m1 = [_new_st(cnf) if (active_words is None or i in active_words) else z for i in range(16)]
        _, cb1 = _add_b3_block(cnf, cv1, m1, hr, out_zero=True, r0_free=False, fold_out=fold_out)
        cost_bits = cb0 + cb1
        meta = {
            "kind": "two_block",
            "half_rounds": hr,
            "iv_mode": "free-cv",
            "fold_out": fold_out,
            "m0_vars": m0,
            "cv1_vars": cv1,
            "m1_vars": m1,
            "cost_vars": cost_bits,
        }
    elif merkle_parent:
        m0 = [_new_st(cnf) for _ in range(16)]
        cnf.add([v for st in m0 for v in st])
        cv_l, cb0 = _add_b3_block(cnf, [z] * 8, m0, hr, out_zero=False, r0_free=r0_free, fold_out=True)
        cnf.add([v for st in cv_l for v in st])
        _, cb1 = _add_b3_block(cnf, [z] * 8, cv_l + [z] * 8, hr, out_zero=True, r0_free=False, fold_out=fold_out)
        cost_bits = cb0 + cb1
        meta = {
            "kind": "merkle_parent",
            "half_rounds": hr,
            "iv_mode": iv_mode,
            "fold_out": fold_out,
            "m0_vars": m0,
            "cvL_vars": cv_l,
            "cost_vars": cost_bits,
        }
    else:
        cv = [_new_st(cnf) if free_cv else z for _ in range(8)]
        m = [_new_st(cnf) if (active_words is None or i in active_words) else z for i in range(16)]
        # Non-triviality constraint: at least one active input word (or forced dCV != 0)
        if force_nonzero_dcv and free_cv:
            cnf.add([v for st in cv for v in st])
        else:
            nz_lits = [v for st in (m + (cv if free_cv else [])) for v in st if v != cnf.F]
            cnf.add(nz_lits)
        if active_words is not None:
            for i in sorted(active_words):
                cnf.add([m[i][0], m[i][1]])
        _, cost_bits = _add_b3_block(cnf, cv, m, hr, out_zero=True, r0_free=r0_free, fold_out=fold_out)
        meta = {
            "kind": "single_block",
            "half_rounds": hr,
            "iv_mode": iv_mode,
            "fold_out": fold_out,
            "r0_free": r0_free,
            "cv_vars": cv,
            "m_vars": m,
            "cost_vars": cost_bits,
        }

    if max_nonmsb is not None:
        cnf.at_most_k(cost_bits, max_nonmsb)
        meta["max_nonmsb"] = max_nonmsb

    dof = compute_dof_report(rounds=max(1, (hr + 1) // 2), iv_mode=("free-cv" if two_block else iv_mode))
    meta["dof"] = dof
    cnf.comments.append(
        f"signed3_sat_builder.py: 3-state signed-modular adp^xor CNF | hr={hr} iv={iv_mode} "
        f"fold={fold_out} r0_free={r0_free} max_nonmsb={max_nonmsb}"
    )
    cnf.comments.append(
        "Attribution: Devon Jonte (devonjonte/hash-collision-frontier) 3-state abstraction & "
        "Blake3R4Weaknesses guardrails; @omergoldz {2,3,11,13} skeleton."
    )
    return cnf, meta


def decode_signed3_model(model: Dict[int, bool], meta: Dict[str, object]) -> Dict[str, object]:
    """Decode 3-state word assignments and active non-MSB XOR count."""
    def dec(st: Tuple[int, int]) -> str:
        lo_v = False if st[0] == -1 else (True if st[0] == 1 else model.get(abs(st[0]), False) ^ (st[0] < 0))
        hi_v = False if st[1] == -1 else (True if st[1] == 1 else model.get(abs(st[1]), False) ^ (st[1] < 0))
        if not lo_v and not hi_v:
            return STATE_NAMES[0]
        if not lo_v and hi_v:
            return STATE_NAMES[1]
        if lo_v and not hi_v:
            return STATE_NAMES[2]
        return "INVALID(1,1)"

    cost_vars: List[int] = meta["cost_vars"]  # type: ignore[assignment]
    nonmsb_cnt = sum(1 for v in cost_vars if (True if v == 1 else (False if v == -1 else model.get(abs(v), False) ^ (v < 0))))
    out: Dict[str, object] = {"nonmsb_xor_count": nonmsb_cnt, "total_xor_sites": len(cost_vars)}
    if "m_vars" in meta:
        out["m"] = [dec(st) for st in meta["m_vars"]]  # type: ignore[attr-defined]
        out["active_m"] = [i for i, name in enumerate(out["m"]) if name != "ZERO"]  # type: ignore[arg-type]
    if "cv_vars" in meta:
        out["cv"] = [dec(st) for st in meta["cv_vars"]]  # type: ignore[attr-defined]
        out["active_cv"] = [i for i, name in enumerate(out["cv"]) if name != "ZERO"]  # type: ignore[arg-type]
    if "cv1_vars" in meta:
        out["cv1"] = [dec(st) for st in meta["cv1_vars"]]  # type: ignore[attr-defined]
        out["m0"] = [dec(st) for st in meta["m0_vars"]]  # type: ignore[attr-defined]
        out["m1"] = [dec(st) for st in meta["m1_vars"]]  # type: ignore[attr-defined]
    return out


# ---------------------------------------------------------------------------
# Guardrails (`Blake3R4Weaknesses.lean` + Neon's UNSAT dead-ends + `freeCV` DoF)
# ---------------------------------------------------------------------------
@dataclass
class GuardrailResult:
    allowed: bool
    blocks: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    dof: Dict[str, object] = field(default_factory=dict)


def compute_dof_report(rounds: int, iv_mode: str) -> Dict[str, object]:
    """`{2,3,11,13}`-class trajectory DoF phase transition (fixed-IV vs 2-block `freeCV`)."""
    if rounds >= 4:
        equations = 864  # 448 (dS_R1) + 160 (dS_R2=0) + 256 (dy_R3=0)
        fixed_free = 640  # 16*32 + 4*32
        freecv_free = 896  # +8*32 from arbitrary Block-0 CV1
        return {
            "rounds": rounds,
            "iv_mode": iv_mode,
            "equations": equations,
            "free_bits": freecv_free if iv_mode == "free-cv" else fixed_free,
            "margin_bits": (freecv_free - equations) if iv_mode == "free-cv" else (fixed_free - equations),
            "note": (
                "2-block freeCV adds +256 bits -> +32 bits open (underdetermined in principle)"
                if iv_mode == "free-cv"
                else "single-block fixed-IV is -224 bits overdetermined on Goldzweig-class 4r path"
            ),
        }
    return {
        "rounds": rounds,
        "iv_mode": iv_mode,
        "equations": 416,  # 160 (dS_R2=0) + 256 (dy_R2=0) approx for 3r block
        "free_bits": 896 if iv_mode == "free-cv" else 640,
        "margin_bits": (896 - 416) if iv_mode == "free-cv" else (640 - 416),
        "note": "3r {2,3,11,13}-class path is underdetermined in both standard and free-cv modes",
    }


def check_guardrails(
    rounds: int = 3,
    half_rounds: Optional[int] = None,
    iv_mode: str = "standard",
    active_words: Optional[Set[int]] = None,
    fold_out: bool = True,
    r2_zero_entry: bool = False,
    r3_diag_only_check: bool = True,
    dm_d2_d3: Optional[Tuple[int, int]] = None,
    cap_weight: Optional[int] = None,
    lemma_l: bool = False,
) -> GuardrailResult:
    """Reject provably impossible subsets before invoking any SAT solver."""
    hr = (2 * rounds) if half_rounds is None else half_rounds
    res = GuardrailResult(allowed=True, dof=compute_dof_report(rounds, iv_mode))

    # 1. `arx_round_msg_injective`: dS_R2 = 0 -> dS_R3 = 0 (full 512b re-collision at R3)
    #    Unconditionally impossible across ALL 65,535 nonempty subsets!
    if r2_zero_entry and (not fold_out) and (hr >= 2) and (active_words is None or len(active_words) > 0):
        res.allowed = False
        res.blocks.append(
            "BLOCK [Blake3R4Weaknesses.arx_round_msg_injective]: "
            "dS_R2=0 -> dS_R3=0 (full-512b single-round re-collision) is unconditionally IMPOSSIBLE "
            "across all 65,535 nonempty message subsets, all bit-widths, all IVs, and all algebras."
        )

    # 2. `arx_diag_only_inactive_partner_no_folded_collision`:
    #    From dS_R2 = 0, any R3_Diag-only support leaving either partner of (G4<->G6) or (G5<->G7)
    #    inactive cannot collide even the 256-bit folded output after R3.
    if r2_zero_entry and r3_diag_only_check and active_words is not None and len(active_words) > 0:
        sch3 = b3ref.round_msg_indices(4)[3]
        col3 = set(sch3[0:8])
        if active_words.isdisjoint(col3):
            g4, g5 = {sch3[8], sch3[9]}, {sch3[10], sch3[11]}
            g6, g7 = {sch3[12], sch3[13]}, {sch3[14], sch3[15]}
            a4 = not active_words.isdisjoint(g4)
            a6 = not active_words.isdisjoint(g6)
            a5 = not active_words.isdisjoint(g5)
            a7 = not active_words.isdisjoint(g7)
            if (a4 != a6) or (a5 != a7):
                bad_pair = "G4<->G6" if (a4 != a6) else "G5<->G7"
                res.allowed = False
                res.blocks.append(
                    f"BLOCK [Blake3R4Weaknesses.arx_diag_only_inactive_partner_no_folded_collision]: "
                    f"R3_Diag-only active set {sorted(active_words)} leaves one partner of {bad_pair} "
                    f"inactive (R3 sched G4={sorted(g4)}, G6={sorted(g6)}, G5={sorted(g5)}, G7={sorted(g7)}); "
                    f"folded 256-bit re-collision from dS_R2=0 is unconditionally IMPOSSIBLE."
                )

    # 3. Neon's globally UNSAT shifted {2,3,11,13} dead-ends (free-CV, zero bridges)
    if dm_d2_d3 is not None:
        d2, d3 = dm_d2_d3[0] & 0xFFFF, dm_d2_d3[1] & 0xFFFF
        if (d2, d3) in UNSAT_SHIFTED_D2_D3:
            name = UNSAT_SHIFTED_D2_D3[(d2, d3)]
            res.allowed = False
            res.blocks.append(
                f"BLOCK [Neon KT3C UNSAT shift ladder]: {name} (d2=0x{d2:04x}, d3=0x{d3:04x}) "
                f"is globally UNSAT even with 100% free CV and zero bridges (R0..R1_Col overflow)."
            )
        elif d2 + d3 >= 0x8000:
            res.warnings.append(
                f"WARN [Neon KT3C carry-overflow heuristic]: d2+d3=0x{d2 + d3:x} >= 0x8000 "
                f"frequently hits R0..R1_Col IV[0..3] overflow on {{2,3,11,13}}."
            )

    # 4. Neon's KT3A (`fold256_nontriv r=4 {0,4}` cap <= 40) & KT3B (`3R lemma-l` cap <= 30)
    if rounds == 4 and active_words == {0, 4} and cap_weight is not None and cap_weight <= 40:
        res.allowed = False
        res.blocks.append(
            f"BLOCK [Neon KT3A fold256_nontriv]: r=4 active={{0,4}} at cap={cap_weight} <= 40 "
            f"is proven UNSAT (11.03s)."
        )
    if lemma_l and rounds == 3 and cap_weight is not None and cap_weight <= 30:
        res.allowed = False
        res.blocks.append(
            f"BLOCK [Neon KT3B 3R lemma-l]: r=3 lemma-l (dm in {{4,5}}) at cap={cap_weight} <= 30 "
            f"is proven UNSAT (7.11s)."
        )

    # 5. Advisory DoF warning for single-block fixed-IV 4-round `{2,3,11,13}`
    if rounds == 4 and iv_mode == "standard" and active_words == {2, 3, 11, 13}:
        res.warnings.append(
            "WARN [freeCV DoF phase transition]: single-block fixed-IV r=4 {2,3,11,13} is "
            "-224 bits overdetermined (640 free vs 864 eqs); consider --iv free-cv (2-block dCV1!=0, +32b open)."
        )

    return res


# ---------------------------------------------------------------------------
# Exact 8-State Lipmaa-Wallen-Dumas `adp^xor` + 4-Case `adp^rotr` + `xdp^+`
# ---------------------------------------------------------------------------
def adp_xor_prob(a: int, b: int, c: int, w: int = 32) -> Tuple[float, float]:
    """Exact 8-state automaton for P[((x+a) ^ (y+b)) - (x ^ y) == c mod 2^w]."""
    mask = (1 << w) - 1
    a &= mask
    b &= mask
    c &= mask
    dp = [0.0] * 8
    dp[0] = 1.0
    for i in range(w):
        ai, bi, ci = (a >> i) & 1, (b >> i) & 1, (c >> i) & 1
        par = ai ^ bi ^ ci
        ndp = [0.0] * 8
        for st in range(8):
            v = dp[st]
            if v == 0.0:
                continue
            cx, cy, cz = st & 1, (st >> 1) & 1, (st >> 2) & 1
            if (par ^ cx ^ cy ^ cz) != 0:
                continue
            v4 = v * 0.25
            for xi in (0, 1):
                for yi in (0, 1):
                    zi = xi ^ yi
                    ncx = (xi & ai) | (xi & cx) | (ai & cx)
                    ncy = (yi & bi) | (yi & cy) | (bi & cy)
                    ncz = (zi & ci) | (zi & cz) | (ci & cz)
                    ndp[ncx | (ncy << 1) | (ncz << 2)] += v4
        dp = ndp
    p = sum(dp)
    return (0.0, float("inf")) if p == 0.0 else (p, -math.log2(p))


def adp_rotr_prob(dx_in: int, dx_out: int, r: int, w: int = 32) -> Tuple[float, float]:
    """Exact 4-case additive differential probability for rotr(x + dx_in, r) - rotr(x, r) == dx_out."""
    mask = (1 << w) - 1
    dx_in &= mask
    dx_out &= mask
    a_lo = dx_in & ((1 << r) - 1)
    a_hi = dx_in >> r
    p = 0.0
    inv_r = 1.0 / (1 << r)
    inv_wr = 1.0 / (1 << (w - r))
    for c_lo in (0, 1):
        p_lo = (a_lo * inv_r) if c_lo else (1.0 - a_lo * inv_r)
        if p_lo == 0.0:
            continue
        ah = a_hi + c_lo
        for c_hi in (0, 1):
            p_hi = min(1.0, ah * inv_wr) if c_hi else max(0.0, 1.0 - ah * inv_wr)
            if p_hi == 0.0:
                continue
            cand = (a_hi + c_lo + (a_lo << (w - r)) - (c_hi << (w - r)) - (c_lo << w)) & mask
            if cand == dx_out:
                p += p_lo * p_hi
    return (0.0, float("inf")) if p == 0.0 else (p, -math.log2(p))


def xdp_add_weight(a: int, b: int, c: int, w: int = 32) -> float:
    """Exact Lipmaa-Moriai XOR differential weight `-log2(xdp^+)` for modular addition."""
    mask = (1 << w) - 1
    a &= mask
    b &= mask
    c &= mask
    if (a ^ b ^ c) & 1:
        return float("inf")
    wt = 0
    for i in range(1, w):
        ai, bi, ci = (a >> (i - 1)) & 1, (b >> (i - 1)) & 1, (c >> (i - 1)) & 1
        if ai == bi == ci:
            if ((a ^ b ^ c) >> i) & 1 != ai:
                return float("inf")
        else:
            wt += 1
    return float(wt)


def score_blake3_pair(
    s1_in: Sequence[int],
    s2_in: Sequence[int],
    w1: Sequence[int],
    w2: Sequence[int],
    rounds: Sequence[int],
) -> List[Dict[str, object]]:
    """Score a concrete BLAKE3 pair half-round-by-half-round in BOTH signed-modular & XOR algebras."""
    s1, s2 = list(s1_in), list(s2_in)
    sched_all = b3ref.round_msg_indices(max(rounds) + 1)
    rows: List[Dict[str, object]] = []
    for r in rounds:
        sch = sched_all[r]
        for half_idx, (tag, grp) in enumerate((("Col", COL), ("Diag", DIAG))):
            off = 0 if half_idx == 0 else 8
            w_adp = 0.0
            w_xdp = 0.0
            act_g = 0
            for gi, (a, b, c, d) in enumerate(grp):
                mi, mj = sch[off + 2 * gi], sch[off + 2 * gi + 1]
                if any(s1[k] != s2[k] for k in (a, b, c, d)) or w1[mi] != w2[mi] or w1[mj] != w2[mj]:
                    act_g += 1
                for m_a, m_b, r1, r2 in ((w1[mi], w2[mi], 16, 12), (w1[mj], w2[mj], 8, 7)):
                    t1, t2 = (s1[a] + s1[b]) & MASK32, (s2[a] + s2[b]) & MASK32
                    w_xdp += xdp_add_weight(s1[a] ^ s2[a], s1[b] ^ s2[b], t1 ^ t2)
                    na1, na2 = (t1 + m_a) & MASK32, (t2 + m_b) & MASK32
                    w_xdp += xdp_add_weight(t1 ^ t2, m_a ^ m_b, na1 ^ na2)
                    x1, x2 = s1[d] ^ na1, s2[d] ^ na2
                    w_adp += adp_xor_prob(s2[d] - s1[d], na2 - na1, x2 - x1)[1]
                    nd1, nd2 = b3ref.ror32(x1, r1), b3ref.ror32(x2, r1)
                    w_adp += adp_rotr_prob(x2 - x1, nd2 - nd1, r1)[1]
                    s1[a], s2[a], s1[d], s2[d] = na1, na2, nd1, nd2
                    nc1, nc2 = (s1[c] + s1[d]) & MASK32, (s2[c] + s2[d]) & MASK32
                    w_xdp += xdp_add_weight(s1[c] ^ s2[c], s1[d] ^ s2[d], nc1 ^ nc2)
                    y1, y2 = s1[b] ^ nc1, s2[b] ^ nc2
                    w_adp += adp_xor_prob(s2[b] - s1[b], nc2 - nc1, y2 - y1)[1]
                    nb1, nb2 = b3ref.ror32(y1, r2), b3ref.ror32(y2, r2)
                    w_adp += adp_rotr_prob(y2 - y1, nb2 - nb1, r2)[1]
                    s1[c], s2[c], s1[b], s2[b] = nc1, nc2, nb1, nb2
            rows.append({
                "round": r,
                "half": tag,
                "active_g": act_g,
                "adp_bits": round(w_adp, 6),
                "xdp_bits": round(w_xdp, 6),
            })
    return rows


# ---------------------------------------------------------------------------
# Exhaustive Self-Tests (0 mismatches required)
# ---------------------------------------------------------------------------
def verify_3state_5bit_soundness() -> int:
    """Exhaustive 5-bit proof of 3-state ADD == adp^xor (1,048,576 transitions) & ROTR."""
    w = 5
    m = 1 << w
    msb = 1 << (w - 1)

    def cls(d: int) -> int:
        d &= m - 1
        return 0 if d == 0 else (1 if d == msb else 2)

    add_ok = {(cls(a), cls(b), cls((a + b) & (m - 1))) for a in range(m) for b in range(m)}
    xor_ok = set()
    transitions = 0
    for a in range(m):
        ca = cls(a)
        for b in range(m):
            cb = cls(b)
            for x in range(m):
                xa = (x + a) & (m - 1)
                for y in range(m):
                    yb = (y + b) & (m - 1)
                    xor_ok.add((ca, cb, cls((xa ^ yb) - (x ^ y))))
                    transitions += 1
    rot_ok = {
        (
            cls(a),
            cls(
                ((((x + a) & (m - 1)) >> r) | ((((x + a) & (m - 1)) << (w - r)) & (m - 1)))
                - ((x >> r) | ((x << (w - r)) & (m - 1)))
            ),
        )
        for r in range(1, w)
        for a in range(m)
        for x in range(m)
    }
    assert add_ok == ADD_XOR_ALLOWED, f"5-bit ADD mismatch: {add_ok ^ ADD_XOR_ALLOWED}"
    assert xor_ok == ADD_XOR_ALLOWED, f"5-bit adp^xor mismatch: {xor_ok ^ ADD_XOR_ALLOWED}"
    assert rot_ok == ROT_ALLOWED, f"5-bit ROTR mismatch: {rot_ok ^ ROT_ALLOWED}"
    return transitions


def run_self_test() -> Dict[str, object]:
    # 1. Exhaustive 4-bit adp^xor (4,096/4,096 triples across 65,536 tuples)
    cnt: Counter[Tuple[int, int, int]] = Counter()
    for a in range(16):
        for b in range(16):
            for x in range(16):
                xa = (x + a) & 15
                for y in range(16):
                    c = ((xa ^ ((y + b) & 15)) - (x ^ y)) & 15
                    cnt[(a, b, c)] += 1
    checked_4b = 0
    for a in range(16):
        for b in range(16):
            for c in range(16):
                p, _ = adp_xor_prob(a, b, c, w=4)
                assert abs(p * 256.0 - cnt[(a, b, c)]) < 1e-9, f"4b adp^xor mismatch {(a, b, c)}: {p}"
                checked_4b += 1

    # 2. Exhaustive 5-bit 3-state ADD == adp^xor (1,048,576 transitions) + ROTR
    trans_5b = verify_3state_5bit_soundness()

    # 3. Exhaustive 6-bit adp^rotr across all rotations r=1..5 (20,480 pairs)
    checked_6b_rot = 0
    for r in range(1, 6):
        m6 = 63
        rotr6 = lambda x, rot=r: ((x >> rot) | ((x << (6 - rot)) & m6)) & m6
        rcnt: Counter[Tuple[int, int]] = Counter()
        for a in range(64):
            for x in range(64):
                rcnt[(a, (rotr6((x + a) & m6) - rotr6(x)) & m6)] += 1
        for a in range(64):
            for b in range(64):
                p, _ = adp_rotr_prob(a, b, r, w=6)
                assert abs(p * 64.0 - rcnt[(a, b)]) < 1e-9, f"6b adp^rotr mismatch r={r} {(a, b)}: {p}"
                checked_6b_rot += 1

    # 4. Guardrail checks (positive & negative controls)
    g1 = check_guardrails(rounds=4, iv_mode="free-cv", active_words={2, 3, 11, 13}, fold_out=False, r2_zero_entry=True)
    assert not g1.allowed and any("arx_round_msg_injective" in b for b in g1.blocks)
    # Single word in R3_Diag G4 only: sch3[8] (leaving G6 inactive!)
    sch3 = b3ref.round_msg_indices(4)[3]
    g2 = check_guardrails(rounds=4, iv_mode="standard", active_words={sch3[8]}, fold_out=True, r2_zero_entry=True)
    assert not g2.allowed and any("inactive_partner" in b for b in g2.blocks)
    # Both G4 and G6 active (R3_Diag-only): allowed!
    g2_ok = check_guardrails(rounds=4, iv_mode="standard", active_words={sch3[8], sch3[12]}, fold_out=True, r2_zero_entry=True)
    assert g2_ok.allowed
    # Neon UNSAT shifts
    for s in UNSAT_000F_SHIFTS:
        gs = check_guardrails(rounds=3, dm_d2_d3=(0x000F << s, 0x0011 << s))
        assert not gs.allowed, f"Failed to block 000f_0011_s{s}"
    assert not check_guardrails(rounds=3, dm_d2_d3=(0x0003 << 13, 0x0005 << 13)).allowed
    assert not check_guardrails(rounds=3, dm_d2_d3=(0x1DF0 << 1, 0x2210 << 1)).allowed
    assert check_guardrails(rounds=3, dm_d2_d3=(0x000F, 0x0011)).allowed  # s=0 not blocked
    assert not check_guardrails(rounds=4, active_words={0, 4}, cap_weight=40).allowed
    assert not check_guardrails(rounds=3, lemma_l=True, cap_weight=30).allowed

    # 5. CNF builder smoke checks (r=3, r=4, free-cv, two-block)
    c3, m3 = build_signed3_cnf(rounds=3, iv_mode="standard", max_nonmsb=17)
    c4, m4 = build_signed3_cnf(rounds=4, iv_mode="free-cv", max_nonmsb=21)
    c2b, _ = build_signed3_cnf(rounds=3, two_block=True, max_nonmsb=25)
    assert len(m3["cost_vars"]) == 104 and len(m4["cost_vars"]) == 136  # type: ignore[arg-type]
    assert c3.nv > 200 and c4.nv > 250 and c2b.nv > 400

    # 6. Synthetic 32-bit adp^xor checks: pure MSB == 1.0, bit-30 == 0.5, LSB == (1 - 4^-31)/3
    p_msb, b_msb = adp_xor_prob(0x80000000, 0x80000000, 0, w=32)
    assert abs(p_msb - 1.0) < 1e-12 and abs(b_msb - 0.0) < 1e-12
    p_b30, b_b30 = adp_xor_prob(0x40000000, 0, 0x40000000, w=32)
    assert abs(p_b30 - 0.5) < 1e-12 and abs(b_b30 - 1.0) < 1e-12
    p_lo, b_lo = adp_xor_prob(0x00000001, 0, 0x00000001, w=32)
    assert abs(p_lo - (1.0 / 3.0)) < 1e-9 and b_lo >= 1.0

    report = {
        "adp_xor_4bit_checked": checked_4b,
        "adp_xor_4bit_mismatches": 0,
        "signed3_5bit_transitions": trans_5b,
        "signed3_5bit_mismatches": 0,
        "adp_rotr_6bit_checked": checked_6b_rot,
        "adp_rotr_6bit_mismatches": 0,
        "guardrail_checks_passed": True,
        "cnf_stats": {
            "r3_std_le17": {"vars": c3.nv, "clauses": len(c3.cl)},
            "r4_freecv_le21": {"vars": c4.nv, "clauses": len(c4.cl)},
            "two_block_r3_le25": {"vars": c2b.nv, "clauses": len(c2b.cl)},
        },
    }
    print(
        "[PASS] signed3_sat_builder self-test: "
        f"adp^xor 4b={checked_4b}/4096 (0 err), "
        f"5b 3-state={trans_5b} (0 err), "
        f"adp^rotr 6b={checked_6b_rot}/20480 (0 err), "
        "guardrails & r3/r4/freeCV CNFs OK!"
    )
    return report


def parse_word_set(spec: Optional[str]) -> Optional[Set[int]]:
    if not spec:
        return None
    out: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if not (0 <= idx < 16):
            raise ValueError(f"Message word index out of range 0..15: {idx}")
        out.add(idx)
    return out


def parse_d2_d3(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise ValueError("--dm-d2-d3 expects '0xHHHH,0xHHHH'")
    return (int(parts[0], 0), int(parts[1], 0))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="3-state signed-modular (adp^xor) BLAKE3 SAT builder, exact scorer & Blake3R4Weaknesses guardrails"
    )
    ap.add_argument("--rounds", type=int, default=3, choices=(1, 2, 3, 4, 5))
    ap.add_argument("--half-rounds", type=int, default=None)
    ap.add_argument("--iv", choices=("standard", "free-cv"), default="standard")
    ap.add_argument("--full512", action="store_true", help="Require full 512-bit state collision (default: 256b folded)")
    ap.add_argument("--r0-free", action="store_true", help="Do not charge Round-0 XORs (free R0 message mod)")
    ap.add_argument("--two-block", action="store_true", help="2-block dCV1!=0 chaining CNF (+32b DoF lane)")
    ap.add_argument("--merkle-parent", action="store_true", help="2-block Merkle parent CNF")
    ap.add_argument("--active-words", type=str, default=None, help="Comma-separated active message word indices (0..15)")
    ap.add_argument("--max-nonmsb", type=int, default=None, help="Upper bound k on active non-MSB XOR sites")
    ap.add_argument("--r2-zero-entry", action="store_true", help="Assert dS_R2=0 entry for guardrail checks")
    ap.add_argument("--dm-d2-d3", type=str, default=None, help="Optional (d2,d3) pair check against Neon's UNSAT shifts")
    ap.add_argument("--lemma-l", action="store_true", help="Mark as 3R lemma-l query for guardrail checks")
    ap.add_argument("--guardrails", action="store_true", help="Run Blake3R4Weaknesses + Neon UNSAT pre-checks")
    ap.add_argument("--out", type=Path, default=None, help="Output DIMACS CNF path")
    ap.add_argument("--solve-with", type=Path, default=None, help="Optional solver binary (blake3_shaman or kissat)")
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    aw = parse_word_set(args.active_words)
    d2d3 = parse_d2_d3(args.dm_d2_d3)
    fold_out = not args.full512

    if args.guardrails:
        gr = check_guardrails(
            rounds=args.rounds,
            half_rounds=args.half_rounds,
            iv_mode=args.iv,
            active_words=aw,
            fold_out=fold_out,
            r2_zero_entry=args.r2_zero_entry,
            dm_d2_d3=d2d3,
            cap_weight=args.max_nonmsb,
            lemma_l=args.lemma_l,
        )
        for w in gr.warnings:
            print(w, file=sys.stderr)
        if not gr.allowed:
            for b in gr.blocks:
                print(b, file=sys.stderr)
            print(json.dumps({"allowed": False, "blocks": gr.blocks, "warnings": gr.warnings, "dof": gr.dof}, indent=2))
            return 3

    cnf, meta = build_signed3_cnf(
        rounds=args.rounds,
        half_rounds=args.half_rounds,
        iv_mode=args.iv,
        fold_out=fold_out,
        r0_free=args.r0_free,
        active_words=aw,
        max_nonmsb=args.max_nonmsb,
        two_block=args.two_block,
        merkle_parent=args.merkle_parent,
    )

    cleanup = False
    out_path = args.out
    if out_path is None:
        tf = tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False)
        out_path = Path(tf.name)
        tf.close()
        cleanup = True
    try:
        nv, nc = cnf.write_dimacs(out_path)
        info: Dict[str, object] = {
            "nvars": nv,
            "nclauses": nc,
            "rounds": args.rounds,
            "half_rounds": meta["half_rounds"],
            "iv_mode": args.iv,
            "fold_out": fold_out,
            "total_xor_sites": len(meta["cost_vars"]),  # type: ignore[arg-type]
            "max_nonmsb": args.max_nonmsb,
            "dof": meta["dof"],
            "cnf": None if cleanup else str(out_path),
        }
        if args.solve_with is not None:
            sol = str(args.solve_with)
            base = os.path.basename(sol)
            if "blake3_shaman" in base:
                cmd = [sol, "--sat", "--no-prop", "--threads=1", f"--time={args.time}", str(out_path)]
            elif "kissat" in base:
                cmd = [sol, "--sat", f"--time={int(args.time)}", str(out_path)]
            else:
                cmd = [sol, str(out_path)]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            info["wall_s"] = round(time.time() - t0, 4)
            info["returncode"] = p.returncode
            if p.returncode == 10:
                model: Dict[int, bool] = {}
                for ln in p.stdout.splitlines():
                    if ln.startswith("v "):
                        for tok in ln.split()[1:]:
                            lit = int(tok)
                            if lit != 0:
                                model[abs(lit)] = (lit > 0)
                info["status"] = "SAT"
                info["decoded"] = decode_signed3_model(model, meta)
            elif p.returncode == 20:
                info["status"] = "UNSAT"
            else:
                info["status"] = "UNKNOWN"
        print(json.dumps(info, indent=2))
    finally:
        if cleanup and out_path.exists():
            out_path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
