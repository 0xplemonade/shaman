#!/usr/bin/env python3
"""decoupled_solver.py — Reverse 3-Stage Algebraic SAT Decoupling Driver for BLAKE3.

Ports Devon Jonte's reverse 3-stage decoupling architecture (`blake3_r2r3_decoupled_solver.py`)
directly into `shaman`'s `blake3_shaman --sat` (`ShaProp` carry-pair propagator) and `kissat --sat`,
with strict witness-extraction hygiene and independent unmodified BLAKE3 forward verification.

Architecture (`R2(dS_R1={0,10} -> dS_R2=0) + R3(Folded 256b)` on `{2, 3, 11, 13}`):
  - Stage 1 (most message-constrained active G-calls):
      `R2_Col G2` (entry `dS_R1 = {0,10}`) + `R2_Diag G6` (`dS_R2 = 0`) +
      `R3_Col G2, G3` + `R3_Diag G5, G7` -> 128-bit folded match `y[1,3,4,6] = 0`.
  - Stage 2 (under-constrained inactive G-calls):
      `R3_Diag G4 + G6` -> 128-bit folded match `y[0,2,5,7] = 0` (256 free bits vs 128 targets).
  - Stage 3 (exact boundary polisher):
      Tune untouched message words `m[7, 9, 10, 12]` (128 free bits) to connect `S_R2`
      back to exact 2-word entry state `dS_R1 = {0, 10}`.

Solver safety rules:
  1. Hard-blocks raw `cadical --sat` witness extraction (CaDiCaL 3.1.0 CLI omits BVE-eliminated
     variables from `v` lines and can emit models falsifying thousands of clauses!). Use
     `blake3_shaman --sat` (which reconstructs every variable via `S->val(v)` and runs
     `check_clauses()` before output) or `kissat --sat`. If `--allow-cadical-no-elim` is
     explicitly requested, `--elim=0` is forcibly injected.
  2. Runs an independent unmodified forward BLAKE3 verifier (`blake3_ref.g_call` / `compress`)
     on EVERY extracted witness (`0%` false-positive guarantee).

Attribution:
  - Devon Jonte (`devonjonte/hash-collision-frontier`) for the reverse 3-stage algebraic
    SAT decoupling architecture and the `cadical --sat` BVE `v`-line omission catch.
  - `@omergoldz` for the `{2, 3, 11, 13}` differential skeleton.
  - Zero reuse of external `@omergoldz` witnesses.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import blake3_ref as b3ref
from gen_blake3_cnf import CnfBuilder
from signed3_sat_builder import SignedCNF, check_guardrails

MASK32 = 0xFFFFFFFF
DEFAULT_SUPPORT: Tuple[int, ...] = (2, 3, 11, 13)
SUPPORT_SET: Set[int] = set(DEFAULT_SUPPORT)
SCHED = b3ref.round_msg_indices(4)
G_COL = b3ref.G_SCHEDULE[:4]
G_DIAG = b3ref.G_SCHEDULE[4:]


# ---------------------------------------------------------------------------
# Solver validation (hard-block raw cadical --sat BVE witness omission bug)
# ---------------------------------------------------------------------------
def build_solver_command(
    solver_path: str,
    cnf_path: str,
    has_shaman_meta: bool,
    seed: int = 1,
    time_limit: float = 60.0,
    allow_cadical_no_elim: bool = False,
    use_prop: bool = True,
) -> List[str]:
    base = os.path.basename(solver_path).lower()
    if "cadical" in base and "blake3_shaman" not in base:
        if not allow_cadical_no_elim:
            raise ValueError(
                f"BLOCKED raw `{base}` for witness extraction: CaDiCaL 3.1.0 CLI `--sat` omits "
                "BVE-eliminated variables from `v` lines (producing invalid models). "
                "Use `blake3_shaman --sat` or `kissat --sat`, or pass --allow-cadical-no-elim "
                "to auto-inject `--elim=0`."
            )
        print(
            f"[WARN] `{base}` allowed only with forced `--elim=0` to prevent BVE v-line omission.",
            file=sys.stderr,
        )
        return [solver_path, "--sat", "--elim=0", f"--seed={seed}", "-t", str(int(max(1, time_limit))), cnf_path]
    if "blake3_shaman" in base:
        cmd = [solver_path, "--sat", "--threads=1", f"--seed={seed}", f"--time={time_limit}"]
        if has_shaman_meta and use_prop:
            cmd.extend(["--keep=4", "--no-ww-sparse-msg"])
        else:
            cmd.append("--no-prop")
        cmd.append(cnf_path)
        return cmd
    if "kissat" in base:
        return [solver_path, "--sat", f"--seed={seed}", f"--time={int(max(1, time_limit))}", cnf_path]
    # Generic DIMACS solver fallback
    return [solver_path, cnf_path]


def parse_dimacs_model(stdout: str, expected_nvars: Optional[int] = None) -> Dict[int, bool]:
    """Parse `v ` lines and optionally verify completeness against `p cnf NV NC`."""
    vals: Dict[int, bool] = {}
    for line in stdout.splitlines():
        if line.startswith("v "):
            for tok in line.split()[1:]:
                lit = int(tok)
                if lit != 0:
                    vals[abs(lit)] = (lit > 0)
    if expected_nvars is not None and len(vals) < expected_nvars:
        raise RuntimeError(
            f"Incomplete SAT model: received {len(vals)}/{expected_nvars} variables "
            f"(missing {expected_nvars - len(vals)} vars — likely BVE v-line omission!)"
        )
    return vals


def read_word(bits: Sequence[int], model: Dict[int, bool]) -> int:
    """Decode a little-endian word from a `CnfBuilder` DIMACS model (1-indexed, no constant var 1)."""
    val = 0
    for i, lit in enumerate(bits):
        v = abs(lit)
        bit = model[v] if lit > 0 else (not model[v])
        if bit:
            val |= (1 << i)
    return val


# ---------------------------------------------------------------------------
# Independent Unmodified Official BLAKE3 Forward Verifiers (0% FP guarantee)
# ---------------------------------------------------------------------------
def _inv_g_py(s: List[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    s[b] = b3ref.rol32(s[b], 7) ^ s[c]
    s[c] = (s[c] - s[d]) & MASK32
    s[d] = b3ref.rol32(s[d], 8) ^ s[a]
    s[a] = (s[a] - s[b] - my) & MASK32
    s[b] = b3ref.rol32(s[b], 12) ^ s[c]
    s[c] = (s[c] - s[d]) & MASK32
    s[d] = b3ref.rol32(s[d], 16) ^ s[a]
    s[a] = (s[a] - s[b] - mx) & MASK32


def verify_r2r3_witness(
    s_r1_a: Sequence[int],
    s_r1_b: Sequence[int],
    m_a: Sequence[int],
    m_b: Sequence[int],
    expected_support: Sequence[int] = DEFAULT_SUPPORT,
    expected_entry: Sequence[int] = (0, 10),
) -> Dict[str, object]:
    """Independent forward verification through unmodified BLAKE3 Rounds 2 and 3."""
    active_dm = [i for i in range(16) if (m_a[i] & MASK32) != (m_b[i] & MASK32)]
    active_ds1 = [i for i in range(16) if (s_r1_a[i] & MASK32) != (s_r1_b[i] & MASK32)]
    fa = [x & MASK32 for x in s_r1_a]
    fb = [x & MASK32 for x in s_r1_b]
    ma = [x & MASK32 for x in m_a]
    mb = [x & MASK32 for x in m_b]
    r2_eq = False
    for r in (2, 3):
        sch = SCHED[r]
        for gi, (a, b, c, d) in enumerate(G_COL):
            b3ref.g_call(fa, a, b, c, d, ma[sch[2 * gi]], ma[sch[2 * gi + 1]])
            b3ref.g_call(fb, a, b, c, d, mb[sch[2 * gi]], mb[sch[2 * gi + 1]])
        for gi, (a, b, c, d) in enumerate(G_DIAG):
            b3ref.g_call(fa, a, b, c, d, ma[sch[8 + 2 * gi]], ma[sch[8 + 2 * gi + 1]])
            b3ref.g_call(fb, a, b, c, d, mb[sch[8 + 2 * gi]], mb[sch[8 + 2 * gi + 1]])
        if r == 2:
            r2_eq = (fa == fb)
    ya = [(fa[i] ^ fa[i + 8]) & MASK32 for i in range(8)]
    yb = [(fb[i] ^ fb[i + 8]) & MASK32 for i in range(8)]
    ok = (
        active_dm == sorted(expected_support)
        and active_ds1 == sorted(expected_entry)
        and r2_eq
        and (fa != fb)
        and (ya == yb)
    )
    return {
        "verified": ok,
        "active_dm": active_dm,
        "active_dS_R1": active_ds1,
        "r2_full512_eq": r2_eq,
        "r3_full512_eq": (fa == fb),
        "r3_folded256_eq": (ya == yb),
        "y_hex": [f"{w:08x}" for w in ya],
    }


def verify_full_compress_collision(
    cv_a: Sequence[int],
    cv_b: Sequence[int],
    m_a: Sequence[int],
    m_b: Sequence[int],
    rounds: int,
    flags: int = 0,
) -> Dict[str, object]:
    """Independent forward verification via unmodified `blake3_ref.compress`."""
    nontrivial = (list(cv_a) != list(cv_b)) or (list(m_a) != list(m_b))
    ha = b3ref.compress(cv_a, m_a, 0, 64, flags, rounds)[:8]
    hb = b3ref.compress(cv_b, m_b, 0, 64, flags, rounds)[:8]
    return {
        "verified": bool(nontrivial and ha == hb),
        "nontrivial": nontrivial,
        "dcv_active": [i for i in range(8) if cv_a[i] != cv_b[i]],
        "dm_active": [i for i in range(16) if m_a[i] != m_b[i]],
        "digest_hex": "".join(f"{w:08x}" for w in ha),
    }


# ---------------------------------------------------------------------------
# Concrete-Pair Twin-Instance Builder with `c b3_*` ShaProp Metadata
# ---------------------------------------------------------------------------
class _PairBuilder:
    """Thin helper over `gen_blake3_cnf.CnfBuilder` supporting exact inactive-word collapsing."""

    def __init__(self) -> None:
        self.cb = CnfBuilder()
        self.step = 0

    def new_inactive(self) -> Tuple[bool, List[int]]:
        return (False, self.cb.new_word())

    def const_inactive(self, val: int) -> Tuple[bool, List[int]]:
        w = self.cb.new_word()
        self.cb.fix_word(w, val & MASK32)
        return (False, w)

    def new_active(self, require_diff: bool = False):
        pw = self.cb.new_pair_word()
        if require_diff:
            self.cb.clauses.append(tuple(pw[2]))
        return (True, pw)

    def promote(self, w):
        act, pl = w
        if act:
            return pl
        pw = self.cb.new_pair_word()
        for j in range(32):
            self.cb.add_eq(pw[0][j], pl[j])
            self.cb.add_eq(pw[1][j], pl[j])
            self.cb.fix_var(pw[2][j], 0)
        return pw

    def eq_words(self, x, y) -> None:
        if (not x[0]) and (not y[0]):
            for j in range(32):
                self.cb.add_eq(x[1][j], y[1][j])
        else:
            px, py = self.promote(x), self.promote(y)
            for j in range(32):
                self.cb.add_eq(px[0][j], py[0][j])
                self.cb.add_eq(px[1][j], py[1][j])
                self.cb.add_eq(px[2][j], py[2][j])

    def eq_pair_collided(self, x) -> None:
        if x[0]:
            self.cb.fix_word(x[1][2], 0)
            for j in range(32):
                self.cb.add_eq(x[1][0][j], x[1][1][j])

    def eq_copy(self, x, copy_idx: int, y_inactive_bits: Sequence[int]) -> None:
        bits = x[1][copy_idx] if x[0] else x[1]
        for j in range(32):
            self.cb.add_eq(bits[j], y_inactive_bits[j])

    def eq_folded_zero(self, lo, hi) -> None:
        if (not lo[0]) and (not hi[0]):
            return
        plo, phi = self.promote(lo), self.promote(hi)
        # (lo_A ^ hi_A) == (lo_B ^ hi_B)  <=>  d(lo) == d(hi)
        for j in range(32):
            self.cb.add_eq(plo[2][j], phi[2][j])

    def smart_add3(self, x, y, z):
        acts = [w for w in (x, y, z) if w[0]]
        inacts = [w for w in (x, y, z) if not w[0]]
        if not acts:
            af, _, _ = self.cb.add_word_add3(x[1], y[1], z[1], ripple2=True)
            return (False, af)
        if len(acts) == 1:
            si, _ = self.cb.add_word_add2(inacts[0][1], inacts[1][1])
            pw = self.cb.pair_add2(self.promote((False, si)), acts[0][1], self.step)
            self.step += 1
            return (True, pw)
        pw = self.cb.pair_add3(self.promote(x), self.promote(y), self.promote(z), self.step)
        self.step += 1
        return (True, pw)

    def _ror_inactive(self, w: Sequence[int], r: int) -> List[int]:
        return [w[(j + r) % 32] for j in range(32)]

    def g(self, s: Dict[int, tuple], a: int, b: int, c: int, d: int, mx, my) -> None:
        a1 = self.smart_add3(s[a], s[b], mx)
        if not (s[d][0] or a1[0]):
            d1 = (False, self._ror_inactive(self.cb.add_word_xor(s[d][1], a1[1]), 16))
        else:
            d1 = (True, self.cb.pair_ror(self.cb.pair_xor(self.promote(s[d]), self.promote(a1)), 16))
        if not (s[c][0] or d1[0]):
            c1f, _ = self.cb.add_word_add2(s[c][1], d1[1])
            c1 = (False, c1f)
        else:
            c1 = (True, self.cb.pair_add2(self.promote(s[c]), self.promote(d1), self.step))
            self.step += 1
        if not (s[b][0] or c1[0]):
            b1 = (False, self._ror_inactive(self.cb.add_word_xor(s[b][1], c1[1]), 12))
        else:
            b1 = (True, self.cb.pair_ror(self.cb.pair_xor(self.promote(s[b]), self.promote(c1)), 12))
        a2 = self.smart_add3(a1, b1, my)
        if not (d1[0] or a2[0]):
            d2 = (False, self._ror_inactive(self.cb.add_word_xor(d1[1], a2[1]), 8))
        else:
            d2 = (True, self.cb.pair_ror(self.cb.pair_xor(self.promote(d1), self.promote(a2)), 8))
        if not (c1[0] or d2[0]):
            c2f, _ = self.cb.add_word_add2(c1[1], d2[1])
            c2 = (False, c2f)
        else:
            c2 = (True, self.cb.pair_add2(self.promote(c1), self.promote(d2), self.step))
            self.step += 1
        if not (b1[0] or c2[0]):
            b2 = (False, self._ror_inactive(self.cb.add_word_xor(b1[1], c2[1]), 7))
        else:
            b2 = (True, self.cb.pair_ror(self.cb.pair_xor(self.promote(b1), self.promote(c2)), 7))
        s[a], s[b], s[c], s[d] = a2, b2, c2, d2

    def bits_pair(self, w) -> Tuple[List[int], List[int]]:
        if w[0]:
            return w[1][0], w[1][1]
        return w[1], w[1]


# ---------------------------------------------------------------------------
# Stage Builders (Reverse 3-Stage Decoupling with Full `c b3_*` ShaProp Meta)
# ---------------------------------------------------------------------------
def build_stage1_shaman(support: Set[int] = SUPPORT_SET) -> Tuple[CnfBuilder, Dict[str, object]]:
    """Stage 1: R2_G2 (dS_R1={0,10}) + R2_G6 (dS_R2=0) + R3_G2,G3,G5,G7 -> y[1,3,4,6]=0."""
    pb = _PairBuilder()
    m = [pb.new_active(require_diff=True) if i in support else pb.new_inactive() for i in range(16)]
    # R2_Col G2 entry: ONLY c0 = word 10 differs!
    r2 = {
        2: pb.new_inactive(),
        6: pb.new_inactive(),
        10: pb.new_active(require_diff=True),
        14: pb.new_inactive(),
    }
    pb.g(r2, 2, 6, 10, 14, m[SCHED[2][4]], m[SCHED[2][5]])
    for idx in (6, 10, 14):
        pb.eq_pair_collided(r2[idx])

    # R2_Diag G6 collides all 4 words -> binds sR2[2], sR2[7] into R3
    g6 = {2: r2[2], 7: pb.new_inactive(), 8: pb.new_inactive(), 13: pb.new_inactive()}
    pb.g(g6, 2, 7, 8, 13, m[SCHED[2][12]], m[SCHED[2][13]])
    for idx in (2, 7, 8, 13):
        pb.eq_pair_collided(g6[idx])

    # R3_Col G2, G3 + R3_Diag G5, G7 -> 128b folded match y[1,3,4,6] = 0
    s_r3 = {
        2: (False, g6[2][1][0] if g6[2][0] else g6[2][1]),
        6: pb.new_inactive(), 10: pb.new_inactive(), 14: pb.new_inactive(),
        3: pb.new_inactive(),
        7: (False, g6[7][1][0] if g6[7][0] else g6[7][1]),
        11: pb.new_inactive(), 15: pb.new_inactive(),
    }
    sch3 = SCHED[3]
    for gi, (a, b, c, d) in enumerate(G_COL[2:], start=2):
        pb.g(s_r3, a, b, c, d, m[sch3[2 * gi]], m[sch3[2 * gi + 1]])
    mid = {k: v for k, v in s_r3.items()}
    for idx in (1, 4, 9, 12):
        v = pb.new_inactive()
        s_r3[idx] = mid[idx] = v
    pb.g(s_r3, 1, 6, 11, 12, m[sch3[10]], m[sch3[11]])
    pb.g(s_r3, 3, 4, 9, 14, m[sch3[14]], m[sch3[15]])
    for lo, hi in ((1, 9), (3, 11), (4, 12), (6, 14)):
        pb.eq_folded_zero(s_r3[lo], s_r3[hi])

    return pb.cb, {
        "m": [pb.bits_pair(w) for w in m],
        "mid": {k: pb.bits_pair(v) for k, v in mid.items()},
    }


def build_stage2_shaman(
    mid_a: Dict[int, int],
    mid_b: Dict[int, int],
) -> Tuple[CnfBuilder, Dict[str, object]]:
    """Stage 2: R3_Diag G4 + G6 -> y[0,2,5,7] = 0 (256 free bits vs 128 target bits)."""
    pb = _PairBuilder()
    s: Dict[int, tuple] = {}
    for idx in (2, 7, 10, 15):
        va, vb = mid_a[idx], mid_b[idx]
        if va == vb:
            s[idx] = pb.const_inactive(va)
        else:
            pw = pb.cb.new_pair_word()
            pb.cb.fix_word(pw[0], va)
            pb.cb.fix_word(pw[1], vb)
            pb.cb.fix_word(pw[2], va ^ vb)
            s[idx] = (True, pw)
    free_mid: Dict[int, tuple] = {}
    for idx in (0, 5, 8, 13):
        v = pb.new_inactive()
        free_mid[idx] = v
        s[idx] = v
    m_free = {w: pb.new_inactive() for w in (0, 4, 5, 8)}
    sch3 = SCHED[3]
    pb.g(s, 0, 5, 10, 15, m_free[sch3[8]], m_free[sch3[9]])
    pb.g(s, 2, 7, 8, 13, m_free[sch3[12]], m_free[sch3[13]])
    for lo, hi in ((0, 8), (2, 10), (5, 13), (7, 15)):
        pb.eq_folded_zero(s[lo], s[hi])
    return pb.cb, {
        "m_free": {k: v[1] for k, v in m_free.items()},
        "free_mid": {k: v[1] for k, v in free_mid.items()},
    }


def build_stage3_shaman(
    m_a: Sequence[int],
    m_b: Sequence[int],
    mid_r3: Sequence[int],
    s_r2_half: Sequence[int],
) -> Tuple[CnfBuilder, Dict[str, object]]:
    """Stage 3: tune untouched m[7, 9, 10, 12] (128 free bits) -> exact dS_R1 = {0, 10}."""
    pb = _PairBuilder()
    m_free = {w: pb.new_inactive() for w in (7, 9, 10, 12)}

    def get_m(idx: int):
        if idx in m_free:
            return m_free[idx]
        if m_a[idx] == m_b[idx]:
            return pb.const_inactive(m_a[idx])
        pw = pb.cb.new_pair_word()
        pb.cb.fix_word(pw[0], m_a[idx])
        pb.cb.fix_word(pw[1], m_b[idx])
        pb.cb.fix_word(pw[2], m_a[idx] ^ m_b[idx])
        return (True, pw)

    sch3 = SCHED[3]
    sch2 = SCHED[2]
    s_r2 = {
        i: (pb.const_inactive(s_r2_half[i]) if i in (2, 3, 6, 7, 10, 11, 14, 15) else pb.new_inactive())
        for i in range(16)
    }
    t3 = {i: s_r2[i] for i in (0, 4, 8, 12, 1, 5, 9, 13)}
    pb.g(t3, 0, 4, 8, 12, get_m(sch3[0]), get_m(sch3[1]))
    pb.g(t3, 1, 5, 9, 13, get_m(sch3[2]), get_m(sch3[3]))
    for i in (0, 4, 8, 12, 1, 5, 9, 13):
        pb.eq_words(t3[i], pb.const_inactive(mid_r3[i]))

    mid_r2: Dict[int, tuple] = {i: (pb.new_active() if i == 2 else pb.new_inactive()) for i in range(16)}
    t_a = {i: mid_r2[i] for i in range(16)}
    pb.g(t_a, 0, 5, 10, 15, get_m(sch2[8]), get_m(sch2[9]))
    pb.g(t_a, 1, 6, 11, 12, get_m(sch2[10]), get_m(sch2[11]))
    pb.g(t_a, 2, 7, 8, 13, get_m(sch2[12]), get_m(sch2[13]))
    for i in (0, 5, 10, 15, 1, 6, 11, 12, 2, 7, 8, 13):
        pb.eq_words(t_a[i], s_r2[i])

    # R2_Col G2 entry: ONLY c0 = word 10 differs!
    g2 = {2: pb.new_inactive(), 6: pb.new_inactive(), 10: pb.new_active(require_diff=True), 14: pb.new_inactive()}
    pb.g(g2, 2, 6, 10, 14, get_m(sch2[4]), get_m(sch2[5]))
    for i in (2, 6, 10, 14):
        pb.eq_words(g2[i], mid_r2[i])

    return pb.cb, {"m_free": {k: v[1] for k, v in m_free.items()}}


def build_monolithic_r2r3_shaman(support: Set[int] = SUPPORT_SET) -> Tuple[CnfBuilder, Dict[str, object]]:
    """Monolithic baseline CNF encoding the exact same problem in one shot."""
    pb = _PairBuilder()
    m = [pb.new_active(require_diff=True) if i in support else pb.new_inactive() for i in range(16)]
    s = {i: (pb.new_active(require_diff=True) if i in (0, 10) else pb.new_inactive()) for i in range(16)}
    s_init = dict(s)
    # Full R2
    sch2 = SCHED[2]
    for gi, (a, b, c, d) in enumerate(G_COL):
        pb.g(s, a, b, c, d, m[sch2[2 * gi]], m[sch2[2 * gi + 1]])
    for gi, (a, b, c, d) in enumerate(G_DIAG):
        pb.g(s, a, b, c, d, m[sch2[8 + 2 * gi]], m[sch2[8 + 2 * gi + 1]])
    for i in range(16):
        pb.eq_pair_collided(s[i])
        # Collapse back to inactive copy for R3
        s[i] = (False, s[i][1][0] if s[i][0] else s[i][1])
    # Full R3
    sch3 = SCHED[3]
    for gi, (a, b, c, d) in enumerate(G_COL):
        pb.g(s, a, b, c, d, m[sch3[2 * gi]], m[sch3[2 * gi + 1]])
    for gi, (a, b, c, d) in enumerate(G_DIAG):
        pb.g(s, a, b, c, d, m[sch3[8 + 2 * gi]], m[sch3[8 + 2 * gi + 1]])
    for i in range(8):
        pb.eq_folded_zero(s[i], s[i + 8])
    return pb.cb, {
        "m": [pb.bits_pair(w) for w in m],
        "s_r1": [pb.bits_pair(s_init[i]) for i in range(16)],
    }


def build_freecv_r3_smoke_cnf(
    support: Set[int] = SUPPORT_SET,
    require_dcv: bool = True,
) -> Tuple[CnfBuilder, Dict[str, object]]:
    """Build a 2-block `freeCV` (`dCV1 != 0`) BLAKE3 `r=3` collision CNF with `c b3_*` metadata."""
    pb = _PairBuilder()
    cv = [pb.new_active(require_diff=(require_dcv and i == 0)) for i in range(8)]
    if require_dcv:
        # Ensure at least one CV word differs (word 0 forced active here for fast smoke test)
        pass
    m = [pb.new_active(require_diff=True) if i in support else pb.new_inactive() for i in range(16)]
    s: Dict[int, tuple] = {i: cv[i] for i in range(8)}
    for i, val in enumerate((b3ref.IV[0], b3ref.IV[1], b3ref.IV[2], b3ref.IV[3], 0, 0, 64, 0), start=8):
        s[i] = pb.const_inactive(val)
    for r in range(3):
        sch = SCHED[r]
        for gi, (a, b, c, d) in enumerate(G_COL):
            pb.g(s, a, b, c, d, m[sch[2 * gi]], m[sch[2 * gi + 1]])
        for gi, (a, b, c, d) in enumerate(G_DIAG):
            pb.g(s, a, b, c, d, m[sch[8 + 2 * gi]], m[sch[8 + 2 * gi + 1]])
    for i in range(8):
        pb.eq_folded_zero(s[i], s[i + 8])
    return pb.cb, {
        "cv": [pb.bits_pair(w) for w in cv],
        "m": [pb.bits_pair(w) for w in m],
    }


def _run_cnf(
    cb: CnfBuilder,
    solver_path: str,
    emit_meta: bool,
    seed: int,
    tlim: float,
    allow_cadical_no_elim: bool,
    use_prop: bool,
    td: Path,
    tag: str,
) -> Tuple[int, float, int, int, Optional[Dict[int, bool]]]:
    p = td / f"{tag}.cnf"
    nv, nc = cb.write_dimacs(str(p), emit_shaman_meta=emit_meta)
    cmd = build_solver_command(
        solver_path, str(p),
        has_shaman_meta=emit_meta,
        seed=seed, time_limit=tlim,
        allow_cadical_no_elim=allow_cadical_no_elim,
        use_prop=use_prop,
    )
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt = time.perf_counter() - t0
    if res.returncode == 10:
        model = parse_dimacs_model(res.stdout, expected_nvars=nv)
        return 10, dt, nv, nc, model
    return res.returncode, dt, nv, nc, None


def solve_decoupled_r2r3(
    solver_path: str,
    seed: int = 1,
    tlim_s1: float = 60.0,
    tlim_s2: float = 30.0,
    tlim_s3: float = 30.0,
    use_prop: bool = True,
    allow_cadical_no_elim: bool = False,
) -> Dict[str, object]:
    """Run reverse 3-stage decoupled BLAKE3 `R2({0,10})+R3(Folded)` solver + independent verification."""
    emit_meta = "blake3_shaman" in os.path.basename(solver_path).lower() and use_prop
    with tempfile.TemporaryDirectory(prefix="b3_decoupled_") as tds:
        td = Path(tds)
        # Stage 1
        cb1, h1 = build_stage1_shaman()
        rc1, dt1, nv1, nc1, v1 = _run_cnf(cb1, solver_path, emit_meta, seed, tlim_s1, allow_cadical_no_elim, use_prop, td, "s1")
        out: Dict[str, object] = {
            "mode": "decoupled",
            "solver": os.path.basename(solver_path),
            "use_prop": use_prop,
            "stage1": {"rc": rc1, "wall_s": round(dt1, 4), "nvars": nv1, "nclauses": nc1},
        }
        if rc1 != 10 or v1 is None:
            out["status"] = "UNSAT" if rc1 == 20 else "TIMEOUT"
            out["total_wall_s"] = round(dt1, 4)
            return out

        m_a = [read_word(h1["m"][i][0], v1) for i in range(16)]  # type: ignore[index]
        m_b = [read_word(h1["m"][i][1], v1) for i in range(16)]  # type: ignore[index]
        mid_a = {k: read_word(val[0], v1) for k, val in h1["mid"].items()}  # type: ignore[union-attr]
        mid_b = {k: read_word(val[1], v1) for k, val in h1["mid"].items()}  # type: ignore[union-attr]

        # Stage 2
        cb2, h2 = build_stage2_shaman(mid_a, mid_b)
        rc2, dt2, nv2, nc2, v2 = _run_cnf(cb2, solver_path, emit_meta, seed, tlim_s2, allow_cadical_no_elim, use_prop, td, "s2")
        out["stage2"] = {"rc": rc2, "wall_s": round(dt2, 4), "nvars": nv2, "nclauses": nc2}
        if rc2 != 10 or v2 is None:
            out["status"] = "STAGE2_FAIL"
            out["total_wall_s"] = round(dt1 + dt2, 4)
            return out

        for w in (0, 4, 5, 8):
            m_a[w] = m_b[w] = read_word(h2["m_free"][w], v2)  # type: ignore[index]
        mid_r3 = [0] * 16
        for idx in (1, 2, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15):
            mid_r3[idx] = mid_a[idx]
        for idx in (0, 5, 8, 13):
            mid_r3[idx] = read_word(h2["free_mid"][idx], v2)  # type: ignore[index]

        sch3 = SCHED[3]
        s_r2_half = list(mid_r3)
        for gi, (a, b, c, d) in enumerate(G_COL):
            _inv_g_py(s_r2_half, a, b, c, d, m_a[sch3[2 * gi]], m_a[sch3[2 * gi + 1]])

        # Stage 3
        cb3, h3 = build_stage3_shaman(m_a, m_b, mid_r3, s_r2_half)
        rc3, dt3, nv3, nc3, v3 = _run_cnf(cb3, solver_path, emit_meta, seed, tlim_s3, allow_cadical_no_elim, use_prop, td, "s3")
        out["stage3"] = {"rc": rc3, "wall_s": round(dt3, 4), "nvars": nv3, "nclauses": nc3}
        out["total_wall_s"] = round(dt1 + dt2 + dt3, 4)
        if rc3 != 10 or v3 is None:
            out["status"] = "STAGE3_FAIL"
            return out

        for w in (7, 9, 10, 12):
            m_a[w] = m_b[w] = read_word(h3["m_free"][w], v3)  # type: ignore[index]

        # Reconstruct S_R2 -> S_R1A, S_R1B and verify forward independently!
        s_r2 = list(mid_r3)
        for gi, (a, b, c, d) in enumerate(G_COL):
            _inv_g_py(s_r2, a, b, c, d, m_a[sch3[2 * gi]], m_a[sch3[2 * gi + 1]])
        sch2 = SCHED[2]
        s_r1_a, s_r1_b = list(s_r2), list(s_r2)
        for gi in range(3, -1, -1):
            a, b, c, d = G_DIAG[gi]
            _inv_g_py(s_r1_a, a, b, c, d, m_a[sch2[8 + 2 * gi]], m_a[sch2[8 + 2 * gi + 1]])
            _inv_g_py(s_r1_b, a, b, c, d, m_b[sch2[8 + 2 * gi]], m_b[sch2[8 + 2 * gi + 1]])
        for gi in range(3, -1, -1):
            a, b, c, d = G_COL[gi]
            _inv_g_py(s_r1_a, a, b, c, d, m_a[sch2[2 * gi]], m_a[sch2[2 * gi + 1]])
            _inv_g_py(s_r1_b, a, b, c, d, m_b[sch2[2 * gi]], m_b[sch2[2 * gi + 1]])

        ver = verify_r2r3_witness(s_r1_a, s_r1_b, m_a, m_b)
        if not ver["verified"]:
            raise RuntimeError(f"Decoded witness FAILED independent BLAKE3 forward verification: {ver}")
        out["status"] = "SAT"
        out["verification"] = ver
        out["witness"] = {
            "sR1A": [f"{x:08x}" for x in s_r1_a],
            "sR1B": [f"{x:08x}" for x in s_r1_b],
            "mA": [f"{x:08x}" for x in m_a],
            "mB": [f"{x:08x}" for x in m_b],
        }
        return out


def solve_monolithic_r2r3(
    solver_path: str,
    seed: int = 1,
    tlim: float = 60.0,
    use_prop: bool = True,
    allow_cadical_no_elim: bool = False,
) -> Dict[str, object]:
    """Run monolithic single-shot BLAKE3 `R2({0,10})+R3(Folded)` solver + verification."""
    emit_meta = "blake3_shaman" in os.path.basename(solver_path).lower() and use_prop
    with tempfile.TemporaryDirectory(prefix="b3_mono_") as tds:
        td = Path(tds)
        cb, h = build_monolithic_r2r3_shaman()
        rc, dt, nv, nc, v = _run_cnf(cb, solver_path, emit_meta, seed, tlim, allow_cadical_no_elim, use_prop, td, "mono")
        out: Dict[str, object] = {
            "mode": "monolithic",
            "solver": os.path.basename(solver_path),
            "use_prop": use_prop,
            "rc": rc,
            "total_wall_s": round(dt, 4),
            "nvars": nv,
            "nclauses": nc,
        }
        if rc == 10 and v is not None:
            m_a = [read_word(h["m"][i][0], v) for i in range(16)]  # type: ignore[index]
            m_b = [read_word(h["m"][i][1], v) for i in range(16)]  # type: ignore[index]
            s_a = [read_word(h["s_r1"][i][0], v) for i in range(16)]  # type: ignore[index]
            s_b = [read_word(h["s_r1"][i][1], v) for i in range(16)]  # type: ignore[index]
            ver = verify_r2r3_witness(s_a, s_b, m_a, m_b)
            if not ver["verified"]:
                raise RuntimeError(f"Monolithic witness FAILED independent verification: {ver}")
            out["status"] = "SAT"
            out["verification"] = ver
        elif rc == 20:
            out["status"] = "UNSAT"
        else:
            out["status"] = "TIMEOUT"
        return out


def locate_default_solver(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    kissat = shutil.which("kissat")
    if kissat:
        return kissat
    local_shaman = HERE / "build" / "blake3_shaman"
    if local_shaman.exists():
        return str(local_shaman)
    raise FileNotFoundError("Neither `kissat` nor `blake3/build/blake3_shaman` found; pass --solver PATH")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Reverse 3-stage algebraic SAT decoupling driver for BLAKE3 (`blake3_shaman --sat` / `kissat --sat`)."
    )
    ap.add_argument("--mode", choices=("decoupled", "monolithic", "emit-stages", "selftest"), default="decoupled")
    ap.add_argument("--solver", type=str, default=None, help="Path to blake3_shaman or kissat (raw cadical --sat is blocked)")
    ap.add_argument("--no-prop", action="store_true", help="Disable ShaProp when invoking blake3_shaman")
    ap.add_argument("--allow-cadical-no-elim", action="store_true", help="Override cadical block by forcing --elim=0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tlim", type=float, default=60.0)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "selftest":
        # 1. Verify raw cadical --sat is hard-blocked
        blocked = False
        try:
            build_solver_command("/usr/bin/cadical", "dummy.cnf", has_shaman_meta=False)
        except ValueError:
            blocked = True
        assert blocked, "cadical --sat MUST be blocked by default!"
        # 2. Verify --allow-cadical-no-elim injects --elim=0
        cmd = build_solver_command("/usr/bin/cadical", "dummy.cnf", False, allow_cadical_no_elim=True)
        assert "--elim=0" in cmd
        # 3. Verify Stage 1 CNF builds cleanly with ShaProp metadata
        cb1, _ = build_stage1_shaman()
        assert len(cb1.adders) > 0 and len(cb1.pb_list) > 100
        # 4. Verify guardrails block full-512b R3 re-collision from dS_R2=0
        gr = check_guardrails(rounds=4, iv_mode="free-cv", active_words=SUPPORT_SET, fold_out=False, r2_zero_entry=True)
        assert not gr.allowed
        # 5. Verify incomplete v-line detection raises RuntimeError
        bad_caught = False
        try:
            parse_dimacs_model("v 1 -2 3 0\n", expected_nvars=4)
        except RuntimeError:
            bad_caught = True
        assert bad_caught
        print("[PASS] decoupled_solver selftest OK (cadical block, --elim=0 override, Stage1 ShaProp meta, incomplete v-line trap)")
        return 0

    if args.mode == "emit-stages":
        out_dir = args.out_dir or Path("stages_out")
        out_dir.mkdir(parents=True, exist_ok=True)
        cb1, _ = build_stage1_shaman()
        nv1, nc1 = cb1.write_dimacs(str(out_dir / "stage1_r2r3.cnf"), emit_shaman_meta=True)
        cbm, _ = build_monolithic_r2r3_shaman()
        nvm, ncm = cbm.write_dimacs(str(out_dir / "monolithic_r2r3.cnf"), emit_shaman_meta=True)
        print(json.dumps({
            "stage1": {"nvars": nv1, "nclauses": nc1, "adders": len(cb1.adders)},
            "monolithic": {"nvars": nvm, "nclauses": ncm, "adders": len(cbm.adders)},
        }, indent=2))
        return 0

    solver = locate_default_solver(args.solver)
    if args.mode == "decoupled":
        res = solve_decoupled_r2r3(
            solver, seed=args.seed, tlim_s1=args.tlim, tlim_s2=min(30.0, args.tlim),
            tlim_s3=min(30.0, args.tlim), use_prop=not args.no_prop,
            allow_cadical_no_elim=args.allow_cadical_no_elim,
        )
    else:
        res = solve_monolithic_r2r3(
            solver, seed=args.seed, tlim=args.tlim, use_prop=not args.no_prop,
            allow_cadical_no_elim=args.allow_cadical_no_elim,
        )
    print(json.dumps(res, indent=2))
    return 0 if res.get("status") == "SAT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
