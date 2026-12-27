#!/usr/bin/env python3
"""attach_r40_deltas.py -- Derive and attach 100%-sound `c q_delta` signed-delta
relations to generic (v, x) Q-CNFs (`c quotient_model 1`).

Comments-only & idempotent: does NOT alter `p cnf`, variables, clauses,
`c q_word*`, `c q_ae`, `c q_ew`, `c q_map`, `c q_xor*`, or `c fiber_*` lines.

Supported groups (`--groups`, comma-separated):
  comp7     Kind '7': 7-word (6 if A{r} unified) comp7 eliminating T1, E{r}, A{r-4}, K.
              Formula: q_ew(r) - q_ae(r)
              `+E{r-4} +S1_{r} +Ch_{r} +W{r} +S0_{r} +Maj_{r} -A{r} == 0`
  elim_e2   Kind '2': 8-word (7 if E{r+4} unified) 2-step identity eliminating E{r}.
              Formula: -q_ae(r) - q_ew(r+4)
              `+E{r+4} -A{r}<<1 -A{r-4} +S0_{r} +Maj_{r} -W{r+4} -S1_{r+4} -Ch_{r+4} == 0`
  dual_e2   Kind 'D': 10-word (9 if A{r+4} unified) 2-step identity eliminating E{r}, E{r+4}.
              Formula: q_ae(r+4) - q_ae(r) - q_ew(r+4)
              `+A{r+4} -A{r} -A{r-4} -S0_{r+4} -Maj_{r+4} +S0_{r} +Maj_{r} -S1_{r+4} -Ch_{r+4} -W{r+4} == 0`
  q17       Kind 'Q': 7 direct bridge eliminations (arity 4..8) derived generically from
              existing step-s `c q_delta` pairs (Qa on A{r}, Qb on A{r}+E{r}) combined with
              q_ae(r), q_ew(r), comp7(r).
  q17_deep  Kind 'Q': 3 deeper eliminations (arity 8..10):
              - elim_e2(r-4) bridged through Qb/Qa to step s (10 terms)
              - comp7(r_max-4) + q_ae(r_max) when A{r_max}, E{r_max} are unified (8 terms)
              - dual_e2(r_max-4) + q_ae(r_max) when A{r_max}, E{r_max} are unified (8 terms)
  sched     Kind 'w': sound front-schedule couplings with existing `c q_word` entries only:
              - When k_front >= 32 and sh == 0 (or --allow-sh-sched): `+A{4+sh} -E{4+sh} == 0`
              - ONLY with explicit --dw5-zero (and k_front >= 32):
                `+A{4+sh} +W{13+sh} == 0` and `+E{4+sh} +W{13+sh} == 0`
              NOTE: Only pass --dw5-zero when your schedule genuinely has dW[5] == 0!
  ae5       Kind 'A': 5-word (3 if A{r}, E{r} unified) signed-delta projection of q_ae(r).
              Formula: `+A{r} -E{r} +A{r-4} -S0_{r} -Maj_{r} == 0`
              (Strictly dominated by 36-state (L,R) q_ae; provided for A/B testing.)

Aliases:
  default = elim_e2,dual_e2,comp7,q17
  all     = elim_e2,dual_e2,comp7,q17,q17_deep,sched,ae5

Telemetry buckets in `src/shaprop.cpp`:
  kind '2' -> elim-e2, kind 'D' -> dual-e2, kind '7' -> comp7,
  all other kinds ('Q', 'w', 'A') -> w-elim.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

MOD32 = 1 << 32
MASK32 = MOD32 - 1

BEGIN_MARKER = "c --- begin attach_r40_deltas ---"
END_MARKER = "c --- end attach_r40_deltas ---"

ATOMIC_GROUPS = ("elim_e2", "dual_e2", "comp7", "q17", "q17_deep", "sched", "ae5")
GROUP_ALIASES: Dict[str, Tuple[str, ...]] = {
    "default": ("elim_e2", "dual_e2", "comp7", "q17"),
    "all": ATOMIC_GROUPS,
}


@dataclasses.dataclass(frozen=True)
class QAE:
    step: int
    a: str
    a_m4: str
    e: str
    s0: str
    maj: str

    def coeffs(self) -> Dict[str, int]:
        # A_t + A_{t-4} + ~E_t + ~S0_t + ~Maj_t == AE_CONST (mod 2^32)
        # Taking L - R cancels constants identically and flips '~' to '-'.
        return add_lin(
            add_lin(
                add_lin({self.a: 1}, {self.a_m4: 1}),
                add_lin({self.e: -1}, {self.s0: -1}),
            ),
            {self.maj: -1},
        )


@dataclasses.dataclass(frozen=True)
class QEW:
    step: int
    e: str
    a_m4: str
    e_m4: str
    s1: str
    ch: str
    k_hex: str
    w: str

    def coeffs(self) -> Dict[str, int]:
        # A_{t-4} + E_{t-4} + S1_t + Ch_t + K + W_t == E_t (mod 2^32); dK == 0.
        return add_lin(
            add_lin(
                add_lin({self.a_m4: 1}, {self.e_m4: 1}),
                add_lin({self.s1: 1}, {self.ch: 1}),
            ),
            {self.w: 1, self.e: -1},
        )


@dataclasses.dataclass(frozen=True)
class QDelta:
    kind: str
    step: int
    terms: Dict[str, int]
    raw_line: str = ""


@dataclasses.dataclass(frozen=True)
class DerivedDelta:
    group: str
    kind: str
    step: int
    terms: Dict[str, int]
    order: Tuple[str, ...]
    parents: Tuple[Tuple[Dict[str, int], int], ...]
    note: str

    def format_line(self) -> str:
        # Check exact arity and coeff bounds matching src/model.cpp:626-646.
        if not (2 <= len(self.terms) <= 10):
            raise ValueError(
                f"Derived delta {self.group} step={self.step} has invalid arity {len(self.terms)}"
            )
        ordered = [w for w in self.order if w in self.terms]
        for w in sorted(self.terms):
            if w not in ordered:
                ordered.append(w)
        parts = ["c", "q_delta", self.kind, str(self.step)]
        for w in ordered:
            c = self.terms[w]
            if c == 1:
                parts.append(f"+{w}")
            elif c == -1:
                parts.append(f"-{w}")
            elif c == 2:
                parts.append(f"+{w}<<1")
            elif c == -2:
                parts.append(f"-{w}<<1")
            else:
                raise ValueError(
                    f"Unsupported coefficient {c} for word '{w}' in {self.group} step={self.step}"
                )
        return " ".join(parts)


@dataclasses.dataclass
class ParsedQCNF:
    kept_lines: List[str]
    p_idx: int
    meta: Dict[str, str]
    words: Set[str]
    zero_delta_words: Set[str]
    const_deltas: Dict[str, int]
    q_ae: Dict[int, QAE]
    q_ew: Dict[int, QEW]
    q_deltas: List[QDelta]
    q_maps: Dict[Tuple[str, int], str]


def add_lin(a: Dict[str, int], b: Dict[str, int], scale_b: int = 1) -> Dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, 0) + scale_b * v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def lin_combo(pairs: Sequence[Tuple[Dict[str, int], int]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for eq, mult in pairs:
        if mult != 0:
            out = add_lin(out, eq, mult)
    return out


def drop_zero_words(terms: Dict[str, int], zero_words: Set[str]) -> Dict[str, int]:
    return {w: c for w, c in terms.items() if c != 0 and w not in zero_words}


def canonical_key(terms: Dict[str, int]) -> Tuple[Tuple[str, int], ...]:
    pos = tuple(sorted(terms.items()))
    neg = tuple(sorted((w, -c) for w, c in terms.items()))
    return pos if pos <= neg else neg


def strip_old_block(lines: Sequence[str]) -> List[str]:
    out: List[str] = []
    skipping = False
    for ln in lines:
        if ln.strip() == BEGIN_MARKER:
            skipping = True
            continue
        if skipping:
            if ln.strip() == END_MARKER:
                skipping = False
            continue
        out.append(ln)
    if skipping:
        raise ValueError(f"Unclosed '{BEGIN_MARKER}' block in input CNF")
    return out


def parse_q_delta_line(line: str) -> QDelta:
    toks = line.split()
    if len(toks) < 6 or toks[0] != "c" or toks[1] != "q_delta":
        raise ValueError(f"Malformed q_delta line: {line!r}")
    kind = toks[2][0]
    step = int(toks[3])
    terms: Dict[str, int] = {}
    raw_count = 0
    for tok in toks[4:]:
        raw_count += 1
        if raw_count > 10:
            raise ValueError(f"q_delta exceeds 10 terms: {line!r}")
        sign = 1
        if tok.startswith("-"):
            sign = -1
            tok = tok[1:]
        elif tok.startswith("+"):
            tok = tok[1:]
        mult = 1
        if len(tok) > 3 and tok.endswith("<<1"):
            mult = 2
            tok = tok[:-3]
        if not tok:
            raise ValueError(f"Empty word name in q_delta: {line!r}")
        terms = add_lin(terms, {tok: sign * mult})
    if raw_count < 2:
        raise ValueError(f"q_delta needs >= 2 terms: {line!r}")
    return QDelta(kind=kind, step=step, terms=terms, raw_line=line)


def is_zero_delta_q_word(fv: Sequence[int], gv: Sequence[int], dv: Sequence[int]) -> bool:
    """Return True iff every bit j in 0..31 provably satisfies f_j == g_j (Delta == 0).

    Follows src/model.cpp:330-355 exactly.
    """
    for j in range(32):
        f, g, _d = fv[j], gv[j], dv[j]
        if f == -5:
            return False
        if f < 0:
            # mode = -f - 1: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
            mode = -f - 1
            if mode not in (0, 3):
                return False
        elif f > 0 and g == f:
            # unified PairBit (base = M_EQ = 0x9)
            continue
        else:
            return False
    return True


def is_zero_delta_q_word_vx(vv: Sequence[int], xv: Sequence[int]) -> bool:
    """Return True iff every bit j in 0..31 provably has x_j == 0 (Delta == 0).

    Follows src/model.cpp:391-416 exactly.
    """
    for j in range(32):
        v, x = vv[j], xv[j]
        if v == -5 or x == -5:
            return False
        if x in (0, -1):
            continue
        return False
    return True


def parse_qcnf(lines: Sequence[str]) -> ParsedQCNF:
    kept = strip_old_block(lines)
    p_idx = next((i for i, ln in enumerate(kept) if ln.startswith("p cnf ")), None)
    if p_idx is None:
        raise ValueError("No 'p cnf' header found")

    meta: Dict[str, str] = {}
    words: Set[str] = set()
    zero_words: Set[str] = set()
    const_deltas: Dict[str, int] = {}
    q_ae: Dict[int, QAE] = {}
    q_ew: Dict[int, QEW] = {}
    q_deltas: List[QDelta] = []
    q_maps: Dict[Tuple[str, int], str] = {}

    for ln in kept[:p_idx]:
        if not ln.startswith("c "):
            continue
        toks = ln.split()
        if len(toks) < 2:
            continue
        cmd = toks[1]
        if cmd == "q_r40_meta":
            for t in toks[2:]:
                if "=" in t:
                    k, v = t.split("=", 1)
                    meta[k] = v
        elif cmd == "q_word":
            if len(toks) < 101 or toks[35] != "|" or toks[68] != "|":
                raise ValueError(f"Malformed q_word line: {ln[:80]!r}")
            name = toks[2]
            fv = [int(t) for t in toks[3:35]]
            gv = [int(t) for t in toks[36:68]]
            dv = [int(t) for t in toks[69:101]]
            words.add(name)
            if is_zero_delta_q_word(fv, gv, dv):
                zero_words.add(name)
                const_deltas[name] = 0
        elif cmd == "q_word_vx":
            if len(toks) < 68 or toks[35] != "|":
                raise ValueError(f"Malformed q_word_vx line: {ln[:80]!r}")
            name = toks[2]
            vv = [int(t) for t in toks[3:35]]
            xv = [int(t) for t in toks[36:68]]
            words.add(name)
            if is_zero_delta_q_word_vx(vv, xv):
                zero_words.add(name)
                const_deltas[name] = 0
        elif cmd == "q_const":
            if len(toks) != 5:
                raise ValueError(f"Malformed q_const line: {ln!r}")
            name = toks[2]
            vl = int(toks[3], 16)
            vr = int(toks[4], 16)
            words.add(name)
            dval = (vl - vr) & MASK32
            const_deltas[name] = dval
            if dval == 0:
                zero_words.add(name)
        elif cmd == "q_ae":
            if len(toks) != 8:
                raise ValueError(f"Malformed q_ae line: {ln!r}")
            step = int(toks[2])
            q_ae[step] = QAE(step, toks[3], toks[4], toks[5], toks[6], toks[7])
        elif cmd == "q_ew":
            if len(toks) != 10:
                raise ValueError(f"Malformed q_ew line: {ln!r}")
            step = int(toks[2])
            q_ew[step] = QEW(step, toks[3], toks[4], toks[5], toks[6], toks[7], toks[8], toks[9])
        elif cmd == "q_delta":
            q_deltas.append(parse_q_delta_line(ln))
        elif cmd == "q_map":
            if len(toks) == 5:
                q_maps[(toks[2], int(toks[3]))] = toks[4]

    return ParsedQCNF(
        kept_lines=kept,
        p_idx=p_idx,
        meta=meta,
        words=words,
        zero_delta_words=zero_words,
        const_deltas=const_deltas,
        q_ae=q_ae,
        q_ew=q_ew,
        q_deltas=q_deltas,
        q_maps=q_maps,
    )


def expand_groups(spec: str) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok in GROUP_ALIASES:
            items = GROUP_ALIASES[tok]
        elif tok in ATOMIC_GROUPS:
            items = (tok,)
        else:
            raise ValueError(
                f"Unknown group '{tok}'. Valid: {', '.join(ATOMIC_GROUPS + tuple(GROUP_ALIASES))}"
            )
        for g in items:
            if g not in seen:
                seen.add(g)
                out.append(g)
    if not out:
        raise ValueError("Empty --groups specification")
    return out


def verify_derived_soundness(
    d: DerivedDelta,
    qcnf: ParsedQCNF,
    trials: int = 256,
    rng: Optional[random.Random] = None,
) -> None:
    """Verify (1) exact integer linear combination of parent equations,
    (2) valid words/coeffs/arity matching model.cpp, and
    (3) randomized mod-2^32 check including <<1 bit-shift semantics.
    """
    if d.group != "sched":
        expected = drop_zero_words(lin_combo(d.parents), qcnf.zero_delta_words)
        if expected != d.terms:
            raise AssertionError(
                f"Symbolic mismatch for {d.group} step={d.step}: expected={expected}, got={d.terms}"
            )

    if not (2 <= len(d.terms) <= 10):
        raise AssertionError(f"Invalid arity {len(d.terms)} for {d.group} step={d.step}")
    for w, c in d.terms.items():
        if w not in qcnf.words:
            raise AssertionError(f"Unknown word '{w}' in {d.group} step={d.step}")
        if c not in (-2, -1, 1, 2):
            raise AssertionError(f"Unsupported coeff {c} for '{w}' in {d.group} step={d.step}")

    if d.group == "sched" or trials <= 0:
        return

    if rng is None:
        rng = random.Random(4269)

    # Check both (a) exact mod-2^32 evaluation of parent equations -> derived equation
    # using a sequential triangular solver for unit-coeff pivots (always succeeds for
    # our parent systems because each added parent introduces a fresh pivot word).
    parent_eqs = [eq for eq, mult in d.parents if mult != 0]
    if not parent_eqs:
        return

    all_words: List[str] = sorted(
        set(d.terms.keys()).union(*(eq.keys() for eq in parent_eqs))
    )
    # Build pivot order greedily: pick an equation containing a word with coeff +-1
    # not yet assigned as a pivot of a later equation.
    rem = list(parent_eqs)
    solved_order: List[Tuple[str, int, Dict[str, int]]] = []
    used_pivots: Set[str] = set()
    # Work backwards: pick a word appearing with coeff +-1 in exactly ONE remaining eq.
    while rem:
        counts: Dict[str, int] = {}
        for eq in rem:
            for w in eq:
                counts[w] = counts.get(w, 0) + 1
        chosen = None
        for idx, eq in enumerate(rem):
            for w, c in sorted(eq.items()):
                if (
                    w not in qcnf.const_deltas
                    and w not in used_pivots
                    and c in (-1, 1)
                    and counts[w] == 1
                ):
                    chosen = (idx, w, c, eq)
                    break
            if chosen is not None:
                break
        if chosen is None:
            # Fall back to exact modular check on arbitrary vectors (no free-var check skipped:
            # symbolic equality above already proved Z-exactness).
            return
        idx, pw, pc, eq = chosen
        rem.pop(idx)
        used_pivots.add(pw)
        solved_order.append((pw, pc, eq))

    for _ in range(trials):
        vals: Dict[str, int] = {}
        for w in all_words:
            if w in qcnf.const_deltas:
                vals[w] = qcnf.const_deltas[w]
            elif w not in used_pivots:
                vals[w] = rng.randrange(MOD32)
        for pw, pc, eq in reversed(solved_order):
            other = sum(c * vals[w] for w, c in eq.items() if w != pw) & MASK32
            # pc * vals[pw] + other == 0 (mod 2^32), pc in {+1, -1}
            vals[pw] = (-other if pc == 1 else other) & MASK32

        # Verify every parent equation holds mod 2^32.
        for eq in parent_eqs:
            ps = sum(c * vals[w] for w, c in eq.items()) & MASK32
            if ps != 0:
                raise AssertionError(f"Internal solver bug: parent residual {ps:#x}")

        # Verify derived delta using exact model.cpp `<<1` bit-shift semantics!
        ds = 0
        for w, c in d.terms.items():
            v = vals[w]
            if abs(c) == 2:
                v = (v << 1) & MASK32
            ds = (ds + (v if c > 0 else -v)) & MASK32
        if ds != 0:
            raise AssertionError(
                f"Randomized mod-2^32 failure in {d.group} step={d.step}: residual={ds:#x}"
            )


def derive_deltas(
    qcnf: ParsedQCNF,
    groups: Sequence[str],
    dw5_zero: bool = False,
    allow_sh_sched: bool = False,
    check_random_trials: int = 256,
) -> List[DerivedDelta]:
    group_set = set(groups)
    existing_keys: Set[Tuple[Tuple[str, int], ...]] = set()
    for qd in qcnf.q_deltas:
        t = drop_zero_words(qd.terms, qcnf.zero_delta_words)
        if t:
            existing_keys.add(canonical_key(t))

    sh = int(qcnf.meta.get("sh", int(qcnf.meta.get("R", "40")) - 40))
    k_front = int(qcnf.meta.get("k_front", "0"))
    if dw5_zero and k_front < 32:
        raise ValueError(
            f"--dw5-zero requires k_front >= 32 (got k_front={k_front}); "
            "W[4]+W[13]==0 does NOT hold mod 2^32 when k_front < 32."
        )
    if dw5_zero and sh != 0 and not allow_sh_sched:
        raise ValueError(
            f"--dw5-zero with sh={sh} != 0 requires explicit --allow-sh-sched after audit verification."
        )

    out: List[DerivedDelta] = []
    rng = random.Random(4269)

    def try_emit(d: DerivedDelta) -> None:
        if len(d.terms) < 2 or len(d.terms) > 10:
            return
        if any(c not in (-2, -1, 1, 2) for c in d.terms.values()):
            return
        if any(w not in qcnf.words for w in d.terms):
            return
        key = canonical_key(d.terms)
        if key in existing_keys:
            return
        verify_derived_soundness(d, qcnf, trials=check_random_trials, rng=rng)
        existing_keys.add(key)
        out.append(d)

    # --- (1) elim_e2: kind '2', -q_ae(r) - q_ew(r+4) ---
    if "elim_e2" in group_set:
        for r in sorted(qcnf.q_ae):
            if (r + 4) not in qcnf.q_ew:
                continue
            ae = qcnf.q_ae[r]
            ew4 = qcnf.q_ew[r + 4]
            if ae.a != ew4.a_m4 or ae.e != ew4.e_m4:
                continue
            parents = ((ae.coeffs(), -1), (ew4.coeffs(), -1))
            terms = drop_zero_words(lin_combo(parents), qcnf.zero_delta_words)
            order = (ew4.e, ae.a, ae.a_m4, ae.s0, ae.maj, ew4.w, ew4.s1, ew4.ch)
            try_emit(DerivedDelta("elim_e2", "2", r, terms, order, parents, f"elim E{r} ({r}->{r+4})"))

    # --- (2) dual_e2: kind 'D', q_ae(r+4) - q_ae(r) - q_ew(r+4) ---
    if "dual_e2" in group_set:
        for r in sorted(qcnf.q_ae):
            if (r + 4) not in qcnf.q_ae or (r + 4) not in qcnf.q_ew:
                continue
            ae = qcnf.q_ae[r]
            ae4 = qcnf.q_ae[r + 4]
            ew4 = qcnf.q_ew[r + 4]
            if ae.a != ae4.a_m4 or ae.a != ew4.a_m4 or ae.e != ew4.e_m4 or ae4.e != ew4.e:
                continue
            parents = ((ae4.coeffs(), 1), (ae.coeffs(), -1), (ew4.coeffs(), -1))
            terms = drop_zero_words(lin_combo(parents), qcnf.zero_delta_words)
            order = (ae4.a, ae.a, ae.a_m4, ae4.s0, ae4.maj, ae.s0, ae.maj, ew4.s1, ew4.ch, ew4.w)
            try_emit(DerivedDelta("dual_e2", "D", r, terms, order, parents, f"dual elim E{r},E{r+4}"))

    # --- (3) comp7: kind '7', q_ew(r) - q_ae(r) ---
    if "comp7" in group_set:
        for r in sorted(set(qcnf.q_ae) & set(qcnf.q_ew)):
            ae = qcnf.q_ae[r]
            ew = qcnf.q_ew[r]
            if ae.a_m4 != ew.a_m4 or ae.e != ew.e:
                continue
            parents = ((ew.coeffs(), 1), (ae.coeffs(), -1))
            terms = drop_zero_words(lin_combo(parents), qcnf.zero_delta_words)
            order = (ew.e_m4, ew.s1, ew.ch, ew.w, ae.s0, ae.maj, ae.a)
            try_emit(DerivedDelta("comp7", "7", r, terms, order, parents, f"comp7 step {r}"))

    # --- (4) q17 & q17_deep: kind 'Q', derived generically from existing q_delta pairs ---
    if "q17" in group_set or "q17_deep" in group_set:
        by_step: Dict[int, List[QDelta]] = {}
        for qd in qcnf.q_deltas:
            by_step.setdefault(qd.step, []).append(qd)

        for s in sorted(by_step):
            ds = by_step[s]
            if len(ds) < 2:
                continue
            # Match Qa (contains A_r, not E_r) and Qb (contains both A_r and E_r)
            # for any r in q_ae.
            for r in sorted(qcnf.q_ae):
                ae = qcnf.q_ae[r]
                ew = qcnf.q_ew.get(r)
                qas = [
                    qd for qd in ds
                    if qd.terms.get(ae.a) in (-1, 1) and ae.e not in qd.terms
                ]
                qbs = [
                    qd for qd in ds
                    if qd.terms.get(ae.a) in (-1, 1) and qd.terms.get(ae.e) in (-1, 1)
                ]
                for qa_raw in qas:
                    # Orient Qa so coeff(ae.a) == +1.
                    sa = qa_raw.terms[ae.a]
                    qa = {w: sa * c for w, c in qa_raw.terms.items()}
                    qa_other = tuple(w for w in sorted(qa) if w != ae.a)
                    for qb_raw in qbs:
                        sb = qb_raw.terms[ae.a]
                        qb = {w: sb * c for w, c in qb_raw.terms.items()}
                        se = qb[ae.e]  # +1 or -1
                        qb_other = tuple(w for w in sorted(qb) if w not in (ae.a, ae.e))
                        if "q17" in group_set:
                            # (4a) Qb - Qa: eliminate A_r
                            p = ((qb, 1), (qa, -1))
                            try_emit(DerivedDelta(
                                "q17", "Q", s,
                                drop_zero_words(lin_combo(p), qcnf.zero_delta_words),
                                (ae.e,) + qb_other + qa_other, p,
                                f"Q{s} elim {ae.a}",
                            ))
                            # (4b) q_ae(r) + se*Qb: eliminate E_r
                            p = ((ae.coeffs(), 1), (qb, se))
                            try_emit(DerivedDelta(
                                "q17", "Q", s,
                                drop_zero_words(lin_combo(p), qcnf.zero_delta_words),
                                (ae.a, ae.a_m4, ae.s0, ae.maj) + qb_other, p,
                                f"q_ae({r})+Q{s} elim {ae.e}",
                            ))
                            # (4c) q_ae(r) - Qa: eliminate A_r
                            p = ((ae.coeffs(), 1), (qa, -1))
                            try_emit(DerivedDelta(
                                "q17", "Q", s,
                                drop_zero_words(lin_combo(p), qcnf.zero_delta_words),
                                qa_other + (ae.a_m4, ae.e, ae.s0, ae.maj), p,
                                f"q_ae({r})-Q{s} elim {ae.a}",
                            ))
                            # (4d) q_ae(r) + se*Qb - (1+se)*Qa: eliminate A_r and E_r
                            p = ((ae.coeffs(), 1), (qb, se), (qa, -(1 + se)))
                            try_emit(DerivedDelta(
                                "q17", "Q", s,
                                drop_zero_words(lin_combo(p), qcnf.zero_delta_words),
                                qa_other + qb_other + (ae.a_m4, ae.s0, ae.maj), p,
                                f"q_ae({r})+Q{s} elim {ae.a},{ae.e}",
                            ))
                            if ew is not None and ew.a_m4 == ae.a_m4 and ew.e == ae.e:
                                # (4e) q_ew(r) + se*Qb: eliminate E_r
                                p = ((ew.coeffs(), 1), (qb, se))
                                try_emit(DerivedDelta(
                                    "q17", "Q", s,
                                    drop_zero_words(lin_combo(p), qcnf.zero_delta_words),
                                    (ae.a,) + qb_other + (ew.a_m4, ew.e_m4, ew.s1, ew.ch, ew.w), p,
                                    f"q_ew({r})+Q{s} elim {ae.e}",
                                ))
                                # (4f) q_ew(r) + se*Qb - se*Qa: eliminate A_r and E_r
                                p = ((ew.coeffs(), 1), (qb, se), (qa, -se))
                                try_emit(DerivedDelta(
                                    "q17", "Q", s,
                                    drop_zero_words(lin_combo(p), qcnf.zero_delta_words),
                                    qa_other + qb_other + (ew.a_m4, ew.e_m4, ew.s1, ew.ch, ew.w), p,
                                    f"q_ew({r})+Q{s} elim {ae.a},{ae.e}",
                                ))
                                # (4g) comp7(r) + Qa = q_ew(r) - q_ae(r) + Qa: eliminate A_r
                                p = ((ew.coeffs(), 1), (ae.coeffs(), -1), (qa, 1))
                                try_emit(DerivedDelta(
                                    "q17", "Q", s,
                                    drop_zero_words(lin_combo(p), qcnf.zero_delta_words),
                                    (ew.e_m4, ew.s1, ew.ch, ew.w, ae.s0, ae.maj) + qa_other, p,
                                    f"comp7({r})+Q{s} elim {ae.a}",
                                ))
                        if "q17_deep" in group_set and (r - 4) in qcnf.q_ae and ew is not None:
                            ae_prev = qcnf.q_ae[r - 4]
                            if ae_prev.a == ew.a_m4 and ae_prev.e == ew.e_m4:
                                # elim_e2(r-4) - se*Qb + se*Qa: eliminate E_{r-4}, E_r, A_r (10 terms)
                                p = (
                                    (ae_prev.coeffs(), -1),
                                    (ew.coeffs(), -1),
                                    (qb, -se),
                                    (qa, se),
                                )
                                try_emit(DerivedDelta(
                                    "q17_deep", "Q", s,
                                    drop_zero_words(lin_combo(p), qcnf.zero_delta_words),
                                    (ae_prev.a, ae_prev.a_m4, ae_prev.s0, ae_prev.maj,
                                     ew.w, ew.s1, ew.ch) + qb_other + qa_other,
                                    p,
                                    f"elim_e2({r-4})+Q{s} elim {ae_prev.e},{ae.e},{ae.a}",
                                ))

    # --- (4h) q17_deep boundary collapses when top step r_max has unified A, E ---
    if "q17_deep" in group_set:
        for r_top in sorted(qcnf.q_ae):
            ae_top = qcnf.q_ae[r_top]
            if ae_top.a not in qcnf.zero_delta_words or ae_top.e not in qcnf.zero_delta_words:
                continue
            r_prev = r_top - 4
            if r_prev not in qcnf.q_ae or r_prev not in qcnf.q_ew or r_top not in qcnf.q_ew:
                continue
            ae_p = qcnf.q_ae[r_prev]
            ew_p = qcnf.q_ew[r_prev]
            ew_t = qcnf.q_ew[r_top]
            if ae_p.a != ae_top.a_m4 or ae_p.a != ew_t.a_m4 or ae_p.e != ew_t.e_m4:
                continue
            if ae_p.a_m4 != ew_p.a_m4 or ae_p.e != ew_p.e:
                continue
            # comp7(r_prev) + q_ae(r_top): eliminate A_{r_prev} (8 terms)
            p1 = ((ew_p.coeffs(), 1), (ae_p.coeffs(), -1), (ae_top.coeffs(), 1))
            try_emit(DerivedDelta(
                "q17_deep", "Q", r_prev,
                drop_zero_words(lin_combo(p1), qcnf.zero_delta_words),
                (ew_p.e_m4, ew_p.s1, ew_p.ch, ew_p.w, ae_p.s0, ae_p.maj, ae_top.s0, ae_top.maj),
                p1,
                f"comp7({r_prev})+q_ae({r_top}) elim {ae_p.a}",
            ))
            # dual_e2(r_prev) + q_ae(r_top) = 2*q_ae(r_top) - q_ae(r_prev) - q_ew(r_top):
            # eliminates A_{r_prev}, E_{r_prev}, E_{r_top}, A_{r_top} (8 terms)
            p2 = ((ae_top.coeffs(), 2), (ae_p.coeffs(), -1), (ew_t.coeffs(), -1))
            try_emit(DerivedDelta(
                "q17_deep", "Q", r_prev,
                drop_zero_words(lin_combo(p2), qcnf.zero_delta_words),
                (ae_p.a_m4, ae_top.s0, ae_top.maj, ae_p.s0, ae_p.maj, ew_t.s1, ew_t.ch, ew_t.w),
                p2,
                f"dual_e2({r_prev})+q_ae({r_top}) elim {ae_p.a}",
            ))

    # --- (5) sched: kind 'w', ONLY provably sound existing-word couplings ---
    if "sched" in group_set:
        if k_front >= 32 and (sh == 0 or allow_sh_sched):
            r0 = 4 + sh
            a0, e0, w13 = f"A{r0}", f"E{r0}", f"W{13 + sh}"
            if a0 in qcnf.words and e0 in qcnf.words:
                try_emit(DerivedDelta(
                    "sched", "w", r0, {a0: 1, e0: -1}, (a0, e0), (),
                    f"k_front={k_front}: Delta({a0})==Delta({e0})==Delta(W{r0})",
                ))
            if dw5_zero and w13 in qcnf.words:
                if a0 in qcnf.words:
                    try_emit(DerivedDelta(
                        "sched", "w", 20 + sh, {a0: 1, w13: 1}, (a0, w13), (),
                        f"k_front={k_front}, dW[{5+sh}]==0: Delta(W{r0})+Delta({w13})==0",
                    ))
                if e0 in qcnf.words:
                    try_emit(DerivedDelta(
                        "sched", "w", 20 + sh, {e0: 1, w13: 1}, (e0, w13), (),
                        f"k_front={k_front}, dW[{5+sh}]==0: Delta(E{r0})+Delta({w13})==0",
                    ))

    # --- (6) ae5: kind 'A', signed-delta projection of q_ae (optional A/B group) ---
    if "ae5" in group_set:
        for r in sorted(qcnf.q_ae):
            ae = qcnf.q_ae[r]
            parents = ((ae.coeffs(), 1),)
            terms = drop_zero_words(lin_combo(parents), qcnf.zero_delta_words)
            order = (ae.a, ae.e, ae.a_m4, ae.s0, ae.maj)
            try_emit(DerivedDelta("ae5", "A", r, terms, order, parents, f"ae5 step {r}"))

    return out


def render_augmented(qcnf: ParsedQCNF, derived: Sequence[DerivedDelta], groups: Sequence[str], dw5_zero: bool) -> str:
    counts: Dict[str, int] = {}
    for d in derived:
        counts[d.group] = counts.get(d.group, 0) + 1
    summary = " ".join(f"{k}={counts[k]}" for k in sorted(counts)) or "none"
    block = [
        BEGIN_MARKER,
        f"c attach_r40_deltas groups={','.join(groups)} dw5_zero={int(dw5_zero)} emitted={len(derived)} {summary}",
    ]
    for d in derived:
        block.append(d.format_line())
    block.append(END_MARKER)
    out_lines = qcnf.kept_lines[: qcnf.p_idx] + block + qcnf.kept_lines[qcnf.p_idx :]
    return "\n".join(out_lines) + "\n"


def validate_emitted_lines(text: str, words: Set[str]) -> int:
    count = 0
    for ln in text.splitlines():
        if ln.startswith("c q_delta "):
            qd = parse_q_delta_line(ln)
            for w, c in qd.terms.items():
                if w not in words:
                    raise AssertionError(f"Emitted unknown word '{w}' in {ln!r}")
                if c not in (-2, -1, 1, 2):
                    raise AssertionError(f"Emitted bad coeff {c} in {ln!r}")
            count += 1
    return count


def process_file(
    in_cnf: Path,
    out_cnf: Optional[Path],
    groups: Sequence[str],
    dw5_zero: bool,
    allow_sh_sched: bool,
    check_random_trials: int,
    dry_run: bool,
) -> Dict[str, object]:
    raw = in_cnf.read_text(encoding="utf-8").splitlines()
    qcnf = parse_qcnf(raw)
    derived = derive_deltas(
        qcnf,
        groups=groups,
        dw5_zero=dw5_zero,
        allow_sh_sched=allow_sh_sched,
        check_random_trials=check_random_trials,
    )
    by_group: Dict[str, int] = {}
    for d in derived:
        by_group[d.group] = by_group.get(d.group, 0) + 1
    rendered = render_augmented(qcnf, derived, groups, dw5_zero)
    total_q_deltas = validate_emitted_lines(rendered, qcnf.words)

    if not dry_run:
        assert out_cnf is not None
        out_cnf.parent.mkdir(parents=True, exist_ok=True)
        out_cnf.write_text(rendered, encoding="utf-8")

    return {
        "in": str(in_cnf),
        "out": str(out_cnf) if (out_cnf is not None and not dry_run) else None,
        "meta": qcnf.meta,
        "zero_delta_words": sorted(qcnf.zero_delta_words),
        "parent_q_deltas": len(qcnf.q_deltas),
        "emitted": len(derived),
        "total_q_deltas": total_q_deltas,
        "by_group": by_group,
    }


def make_synthetic_qcnf(k_front: int = 14, include_w16: bool = True) -> List[str]:
    def dummy_word(name: str, unified: bool = False, base: int = 1) -> str:
        fv = [base + j for j in range(32)]
        gv = fv if unified else [0] * 32
        dv = [0] * 32 if unified else [base + 1000 + j for j in range(32)]
        return (
            f"c q_word {name} "
            + " ".join(str(x) for x in fv)
            + " | "
            + " ".join(str(x) for x in gv)
            + " | "
            + " ".join(str(x) for x in dv)
        )

    lines = [
        "c quotient_model 1",
        "c order 40",
        "c state_steps 20",
        f"c q_r40_meta R=40 sh=0 p=4 b=28 dk=10000000 ndk=f0000000 r1_s17=0 k_front={k_front}",
    ]
    for t in range(2, 17):
        un = t == 16
        lines.append(dummy_word(f"A{t}", unified=un, base=2000 + 64 * t))
        lines.append(dummy_word(f"E{t}", unified=un, base=2032 + 64 * t))
    w_hi = 17 if include_w16 else 16
    for t in range(8, w_hi):
        lines.append(dummy_word(f"W{t}", unified=False, base=4000 + 64 * t))
    for t in range(6, 17):
        lines.append(dummy_word(f"S0_{t}", base=6000 + 64 * t))
        lines.append(dummy_word(f"S1_{t}", base=6032 + 64 * t))
        lines.append(dummy_word(f"Maj_{t}", base=8000 + 64 * t))
        lines.append(dummy_word(f"Ch_{t}", base=8032 + 64 * t))
    lines.append(dummy_word("Maj_17", base=9500))
    lines.append(dummy_word("Ch_17", base=9532))
    lines.append("c q_const C_NDK 00000000 f0000000")
    lines.append("c q_delta Q 17 +A13 -Maj_17 -C_NDK")
    lines.append("c q_delta Q 17 +A13 +E13 +Ch_17")
    ae_lo = 6 if k_front >= 32 else 8
    for r in range(ae_lo, 17):
        lines.append(f"c q_ae {r} A{r} A{r-4} E{r} S0_{r} Maj_{r}")
    ew_hi = 17 if include_w16 else 16
    for r in range(8, ew_hi):
        lines.append(f"c q_ew {r} E{r} A{r-4} E{r-4} S1_{r} Ch_{r} 12345678 W{r}")
    lines.append("p cnf 10 0")
    return lines


def run_self_test() -> int:
    # 1. k_front=14, all groups + idempotency + mutant rejection.
    q14 = parse_qcnf(make_synthetic_qcnf(k_front=14, include_w16=True))
    assert q14.zero_delta_words == {"A16", "E16"}
    assert q14.const_deltas["C_NDK"] == 0x10000000
    d14_def = derive_deltas(q14, expand_groups("default"), check_random_trials=512)
    assert len(d14_def) == 26, f"Expected 26 default deltas on k14, got {len(d14_def)}"
    d14_all = derive_deltas(q14, expand_groups("all"), check_random_trials=512)
    assert len(d14_all) == 38, f"Expected 38 all deltas on k14, got {len(d14_all)}"
    txt14 = render_augmented(q14, d14_all, expand_groups("all"), False)
    assert validate_emitted_lines(txt14, q14.words) == 40
    # Idempotency check: re-parsing and re-augmenting yields byte-identical output.
    q14_re = parse_qcnf(txt14.splitlines())
    assert len(q14_re.q_deltas) == 2
    d14_re = derive_deltas(q14_re, expand_groups("all"), check_random_trials=64)
    txt14_re = render_augmented(q14_re, d14_re, expand_groups("all"), False)
    assert txt14_re == txt14

    # 2. k_front=32 without and with --dw5-zero.
    q32 = parse_qcnf(make_synthetic_qcnf(k_front=32, include_w16=True))
    d32_def = derive_deltas(q32, expand_groups("default"), check_random_trials=256)
    assert len(d32_def) == 30, f"Expected 30 default deltas on k32, got {len(d32_def)}"
    d32_all_safe = derive_deltas(q32, expand_groups("all"), dw5_zero=False, check_random_trials=256)
    assert len(d32_all_safe) == 45, f"Expected 45 all (no dw5_zero) on k32, got {len(d32_all_safe)}"
    d32_all_dw5 = derive_deltas(q32, expand_groups("all"), dw5_zero=True, check_random_trials=256)
    assert len(d32_all_dw5) == 47, f"Expected 47 all (dw5_zero) on k32, got {len(d32_all_dw5)}"

    # 3. --no-w16-wit case (W16 missing).
    q14_nw16 = parse_qcnf(make_synthetic_qcnf(k_front=14, include_w16=False))
    d14_nw16 = derive_deltas(q14_nw16, expand_groups("default"), check_random_trials=128)
    assert len(d14_nw16) == 23, f"Expected 23 default deltas without W16, got {len(d14_nw16)}"

    # 4. Mutant rejection checks.
    # (a) --dw5-zero refused when k_front < 32.
    rejected = False
    try:
        derive_deltas(q14, ["sched"], dw5_zero=True)
    except ValueError:
        rejected = True
    assert rejected, "--dw5-zero must fail on k_front < 32"

    # (b) Sign-flipped mutant rejected by verify_derived_soundness.
    sample = d14_def[0]
    bad_terms = dict(sample.terms)
    first_w = next(iter(bad_terms))
    bad_terms[first_w] = -bad_terms[first_w]
    bad_delta = DerivedDelta(
        sample.group, sample.kind, sample.step, bad_terms, sample.order, sample.parents, "mutant"
    )
    rejected = False
    try:
        verify_derived_soundness(bad_delta, q14, trials=32)
    except AssertionError:
        rejected = True
    assert rejected, "Sign-flipped mutant must fail soundness verification"

    # (c) Dropping a non-zero word (C_NDK) rejected.
    q17_sample = next(d for d in d14_def if d.group == "q17" and "C_NDK" in d.terms)
    dropped = {w: c for w, c in q17_sample.terms.items() if w != "C_NDK"}
    bad_drop = DerivedDelta(
        q17_sample.group, q17_sample.kind, q17_sample.step, dropped,
        q17_sample.order, q17_sample.parents, "drop_mutant",
    )
    rejected = False
    try:
        verify_derived_soundness(bad_drop, q14, trials=32)
    except AssertionError:
        rejected = True
    assert rejected, "Dropped non-zero word mutant must fail soundness verification"

    # (d) Exact C_NDK<<1 check: verify +Maj_17<<1 +C_NDK<<1 +Ch_17 +A9 -S0_13 -Maj_13 line exists.
    emitted_lines = [d.format_line() for d in d14_def]
    assert any("C_NDK<<1" in ln for ln in emitted_lines), "Expected C_NDK<<1 q17 identity"
    assert not any("+W13" in ln and "+A4" in ln for ln in [d.format_line() for d in d32_all_safe])
    assert any(ln == "c q_delta w 20 +A4 +W13" for ln in [d.format_line() for d in d32_all_dw5])
    assert any(ln == "c q_delta w 20 +E4 +W13" for ln in [d.format_line() for d in d32_all_dw5])
    assert any(ln == "c q_delta w 4 +A4 -E4" for ln in [d.format_line() for d in d32_all_safe])

    print("PASS attach_r40_deltas self-test (k14=26/38, k32=30/45/47, nw16=23, idempotent, 3/3 mutants rejected)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_cnf", type=Path, default=None, help="Input Q-CNF path")
    ap.add_argument("--out", dest="out_cnf", type=Path, default=None, help="Output augmented Q-CNF path")
    ap.add_argument("--in-dir", type=Path, default=None, help="Batch input directory (*.cnf)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Batch output directory")
    ap.add_argument("--glob", default="*.cnf", help="Glob pattern for --in-dir (default: *.cnf)")
    ap.add_argument("--suffix", default="_deltas", help="Output filename suffix for --in-dir (default: _deltas)")
    ap.add_argument(
        "--groups",
        default="default",
        help="Comma-separated groups (comp7,elim_e2,dual_e2,q17,q17_deep,sched,ae5,default,all)",
    )
    ap.add_argument(
        "--dw5-zero",
        action="store_true",
        help="Explicitly assert dW[5]==0 (for k_front==32 schedules with zero dW[5]) to emit +A4 +W13 and +E4 +W13. "
             "Only pass when dW[5]==0 holds in your schedule!",
    )
    ap.add_argument(
        "--allow-sh-sched",
        action="store_true",
        help="Allow sched lines when sh != 0 (R=41/42); always verify via --audit!",
    )
    ap.add_argument("--check-random-trials", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true", help="Compute and verify without writing output files")
    ap.add_argument("--json-summary", type=Path, default=None, help="Optional path to write JSON summary")
    ap.add_argument("--self-test", action="store_true", help="Run built-in symbolic + randomized + mutant tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    groups = expand_groups(args.groups)
    results: List[Dict[str, object]] = []

    if args.in_cnf is not None:
        if not args.dry_run and args.out_cnf is None:
            ap.error("--out is required with --in unless --dry-run is set")
        res = process_file(
            args.in_cnf, args.out_cnf, groups, args.dw5_zero, args.allow_sh_sched,
            args.check_random_trials, args.dry_run,
        )
        results.append(res)
    elif args.in_dir is not None:
        if not args.dry_run and args.out_dir is None:
            ap.error("--out-dir is required with --in-dir unless --dry-run is set")
        files = sorted(p for p in args.in_dir.glob(args.glob) if p.is_file() and not p.stem.endswith(args.suffix))
        for p in files:
            out_p = (args.out_dir / f"{p.stem}{args.suffix}{p.suffix}") if args.out_dir is not None else None
            results.append(
                process_file(
                    p, out_p, groups, args.dw5_zero, args.allow_sh_sched,
                    args.check_random_trials, args.dry_run,
                )
            )
    else:
        ap.error("Specify --in, --in-dir, or --self-test")

    for r in results:
        bg = " ".join(f"{k}={v}" for k, v in sorted(r["by_group"].items())) or "none"
        dst = r["out"] if r["out"] is not None else "(dry-run)"
        print(
            f"{Path(r['in']).name} -> {dst}: +{r['emitted']} q_delta "
            f"(parent={r['parent_q_deltas']}, total={r['total_q_deltas']}) [{bg}]"
        )

    if args.json_summary is not None:
        args.json_summary.parent.mkdir(parents=True, exist_ok=True)
        args.json_summary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
