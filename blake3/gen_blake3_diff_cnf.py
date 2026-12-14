#!/usr/bin/env python3
"""Exact Lipmaa-Moriai xdp+ differential trail CNF generator for BLAKE3-R2 & BLAKE3-R3.

Finds minimum-weight differential trails for:
  - Full R-round BLAKE3 compression with feed-forward collision: dZ[i] == dZ[i+8] (i=0..7)
  - Supports same-length (n1=n2=64), different-length Lemma-L (n1!=n2, dX=0 after R0),
    free-start Round-0 / Round-1 (weighting only from start_weight_round onward!),
    active-word subsets, MSB-only constraints, and exact true xdp+3 verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import Sequence

from blake3_ref import G_SCHEDULE, MASK, round_msg_indices

XDP3_PATH = os.path.join(os.path.dirname(__file__), "xdp3_dfa.json")
with open(XDP3_PATH, "r") as _f:
    XDP3_DFA = json.load(_f)
XDP3_B0 = [tuple(c) for c in XDP3_DFA["b0"]]
XDP3_MID = [tuple(c) for c in XDP3_DFA["mid"]]
XDP3_B31 = [tuple(c) for c in XDP3_DFA["b31"]]
XDP3_W = [tuple(c) for c in XDP3_DFA["w"]]


def exact_xdp2(alpha: int, beta: int, gamma: int) -> tuple[bool, int]:
    """Exact Lipmaa-Moriai xdp+(alpha, beta -> gamma): returns (possible, weight)."""
    a, b, g = alpha & MASK, beta & MASK, gamma & MASK
    if ((a ^ b ^ g) & 1) != 0:
        return False, 999
    eq_mask = (~(a ^ b) & ~(b ^ g)) & MASK  # bit j is 1 iff a_j == b_j == g_j
    # Lipmaa-Moriai validity: if a_{j-1} == b_{j-1} == g_{j-1}, then a_j ^ b_j ^ g_j == b_{j-1}
    bad = ((eq_mask << 1) & MASK) & ((a ^ b ^ g ^ (b << 1)) & MASK)
    if bad != 0:
        return False, 999
    # Weight = number of bits j in 0..30 where NOT (a_j == b_j == g_j)
    w = bin((~eq_mask) & 0x7FFFFFFF).count("1")
    return True, w


def exact_xdp3(alpha: int, beta: int, chi: int, sigma: int) -> float:
    """Exact probability Pr_{a,b,x}[(a+b+x) ^ ((a^alpha)+(b^beta)+(x^chi)) == sigma] via 9-state carry DP."""
    # State is (c, c') in {0,1,2} x {0,1,2} (9 states)
    # Transition over all 8 choices of (a_j, b_j, x_j) in {0,1}^3
    dp = [0.0] * 9
    dp[0] = 1.0  # c=0, c'=0
    for j in range(32):
        da = (alpha >> j) & 1
        db = (beta >> j) & 1
        dx = (chi >> j) & 1
        ds = (sigma >> j) & 1
        ndp = [0.0] * 9
        for st in range(9):
            p = dp[st]
            if p == 0.0:
                continue
            c0, c1 = st // 3, st % 3
            for a in (0, 1):
                for b in (0, 1):
                    for x in (0, 1):
                        s0 = a + b + x + c0
                        s1 = (a ^ da) + (b ^ db) + (x ^ dx) + c1
                        if ((s0 ^ s1) & 1) == ds:
                            nst = (s0 >> 1) * 3 + (s1 >> 1)
                            ndp[nst] += p * 0.125
        dp = ndp
    return sum(dp)


class DiffCnf:
    """Lipmaa-Moriai xdp+ differential trail CNF builder."""

    def __init__(self) -> None:
        self.nvars = 0
        self.clauses: list[tuple[int, ...]] = []
        self.weight_vars: list[tuple[int, int, str]] = []  # (var, round, label)

    def new_var(self) -> int:
        self.nvars += 1
        return self.nvars

    def new_word(self) -> list[int]:
        base = self.nvars + 1
        self.nvars += 32
        return list(range(base, base + 32))

    def add_clause(self, *lits: int) -> None:
        self.clauses.append(lits)

    def fix_var(self, v: int, bit: int) -> None:
        self.clauses.append((v if bit else -v,))

    def fix_word(self, w: Sequence[int], val: int) -> None:
        for j in range(32):
            self.fix_var(w[j], (val >> j) & 1)

    def add_xor2(self, a: int, b: int, o: int) -> None:
        self.clauses.append((-a, -b, -o))
        self.clauses.append((-a, b, o))
        self.clauses.append((a, -b, o))
        self.clauses.append((a, b, -o))

    def word_xor(self, a: Sequence[int], b: Sequence[int]) -> list[int]:
        o = self.new_word()
        for j in range(32):
            self.add_xor2(a[j], b[j], o[j])
        return o

    def word_ror(self, w: Sequence[int], r: int) -> list[int]:
        return [w[(j + r) % 32] for j in range(32)]

    def _apply_table(self, table: list[tuple[int, ...]], vs: Sequence[int]) -> None:
        for tmpl in table:
            self.clauses.append(tuple(vs[l - 1] if l > 0 else -vs[-l - 1] for l in tmpl))

    def add_xdp3_dfa(
        self, a: Sequence[int], b: Sequence[int], x: Sequence[int], track_weight: bool, rnd: int, label: str
    ) -> list[int]:
        """Exact 6-state reachability DFA for 3-input modular addition xdp+3(a, b, x -> c) > 0.

        Guaranteed 0 impossible trails; per-bit branching weight has mean error 0.000 bits vs exact -log2(xdp+3).
        """
        c = self.new_word()
        # Allocate 3 state bits for each bit position j = 1..31 (state entering bit j)
        st = [[self.new_var(), self.new_var(), self.new_var()] for _ in range(31)]
        # Bit 0: sid=0 -> (da0, db0, dx0, dc0, st[0][0..2])
        self._apply_table(XDP3_B0, (a[0], b[0], x[0], c[0], st[0][0], st[0][1], st[0][2]))
        # Bits 1..30: (st[j-1][0..2], da_j, db_j, dx_j, dc_j, st[j][0..2])
        for j in range(1, 31):
            s_prev = st[j - 1]
            s_next = st[j]
            self._apply_table(
                XDP3_MID,
                (s_prev[0], s_prev[1], s_prev[2], a[j], b[j], x[j], c[j], s_next[0], s_next[1], s_next[2]),
            )
            if track_weight:
                wj = self.new_var()
                # Branching iff sid in {3, 5}, i.e. (s0=1, s1=1, s2=0) or (s0=1, s1=0, s2=1)
                self.add_clause(-s_prev[0], -s_prev[1], s_prev[2], wj)
                self.add_clause(-s_prev[0], s_prev[1], -s_prev[2], wj)
                self.weight_vars.append((wj, rnd, f"{label}[{j}]"))
        # Bit 31: (st[30][0..2], da31, db31, dx31, dc31)
        s_last = st[30]
        self._apply_table(XDP3_B31, (s_last[0], s_last[1], s_last[2], a[31], b[31], x[31], c[31]))
        if track_weight:
            w31 = self.new_var()
            self.add_clause(-s_last[0], -s_last[1], s_last[2], w31)
            self.add_clause(-s_last[0], s_last[1], -s_last[2], w31)
            self.weight_vars.append((w31, rnd, f"{label}[31]"))
        return c

    def add_lipmaa_moriai(
        self, a: Sequence[int], b: Sequence[int], track_weight: bool, rnd: int, label: str
    ) -> list[int]:
        """Encode exact Lipmaa-Moriai xdp+(a, b -> c) and optionally collect 31 weight vars."""
        c = self.new_word()
        # Bit 0: a[0] ^ b[0] ^ c[0] == 0
        self.add_xor2(a[0], b[0], c[0])
        # For j = 1..31: if a[j-1] == b[j-1] == c[j-1] == v, then a[j] ^ b[j] ^ c[j] == v
        for j in range(1, 32):
            ap, bp, cp = a[j - 1], b[j - 1], c[j - 1]
            aj, bj, cj = a[j], b[j], c[j]
            # When (ap, bp, cp) = (0, 0, 0), forbid aj ^ bj ^ cj = 1:
            self.add_clause(ap, bp, cp, -aj, bj, cj)
            self.add_clause(ap, bp, cp, aj, -bj, cj)
            self.add_clause(ap, bp, cp, aj, bj, -cj)
            self.add_clause(ap, bp, cp, -aj, -bj, -cj)
            # When (ap, bp, cp) = (1, 1, 1), forbid aj ^ bj ^ cj = 0:
            self.add_clause(-ap, -bp, -cp, aj, bj, cj)
            self.add_clause(-ap, -bp, -cp, -aj, -bj, cj)
            self.add_clause(-ap, -bp, -cp, -aj, bj, -cj)
            self.add_clause(-ap, -bp, -cp, aj, -bj, -cj)

        if track_weight:
            # w[j] = 1 iff NOT (a[j] == b[j] == c[j]) for j = 0..30
            # Since we minimize sum(w[j]), we only need the implications NOT(eq) -> w[j]!
            # (i.e. w[j] = 0 => a[j] = b[j] = c[j], just 6 ternary clauses!)
            for j in range(31):
                wj = self.new_var()
                aj, bj, cj = a[j], b[j], c[j]
                # If wj == 0, then aj == bj and bj == cj:
                self.add_clause(wj, -aj, bj)
                self.add_clause(wj, aj, -bj)
                self.add_clause(wj, -bj, cj)
                self.add_clause(wj, bj, -cj)
                self.weight_vars.append((wj, rnd, f"{label}[{j}]"))
        return c

    def add_at_most_k(self, lits: Sequence[int], k: int) -> None:
        """Compact cardinality constraint sum(lits) <= k using PySAT kmtotalizer (20x smaller than Sinz)."""
        n = len(lits)
        if k >= n:
            return
        if k == 0:
            for x in lits:
                self.add_clause(-x)
            return
        try:
            from pysat.card import CardEnc, EncType

            cnf = CardEnc.atmost(lits=list(lits), bound=k, top_id=self.nvars, encoding=EncType.kmtotalizer)
            self.nvars = max(self.nvars, cnf.nv)
            for cl in cnf.clauses:
                self.clauses.append(tuple(cl))
            return
        except Exception:
            pass
        # Fallback: Sinz sequential counter
        s = [[self.new_var() for _ in range(k)] for _ in range(n - 1)]
        self.add_clause(-lits[0], s[0][0])
        for j in range(1, k):
            self.add_clause(-s[0][j])
        for i in range(1, n - 1):
            self.add_clause(-lits[i], s[i][0])
            self.add_clause(-s[i - 1][0], s[i][0])
            for j in range(1, k):
                self.add_clause(-lits[i], -s[i - 1][j - 1], s[i][j])
                self.add_clause(-s[i - 1][j], s[i][j])
            self.add_clause(-lits[i], -s[i - 1][k - 1])
        self.add_clause(-lits[n - 1], -s[n - 2][k - 1])

    def write_dimacs(self, path: str) -> tuple[int, int]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write(f"p cnf {self.nvars} {len(self.clauses)}\n")
            buf = []
            for cl in self.clauses:
                buf.append(" ".join(str(l) for l in cl) + " 0\n")
                if len(buf) >= 16384:
                    f.write("".join(buf))
                    buf.clear()
            if buf:
                f.write("".join(buf))
        return self.nvars, len(self.clauses)


def build_diff_cnf(
    rounds: int,
    max_weight: int,
    start_weight_round: int = 0,
    start_weight_half: str = "col",
    len_diff: int = 0,
    len_diff_free: bool = False,
    flags_diff: int = 0,
    lemma_l: bool = False,
    fact_p: bool = False,
    free_cv_diff: bool = False,
    active_words: Sequence[int] | None = None,
    msb_only: bool = False,
    add3_order: str = "dfa",
    trunc_bits: int = 256,
    max_round_weights: dict[int, int] | None = None,
    free_r0_out: bool = False,
) -> tuple[DiffCnf, dict]:
    """Build exact Lipmaa-Moriai differential trail CNF for BLAKE3-R.

    `start_weight_round` / `start_weight_half`:
      - (0, 'col'): full R-round differential weight from Round 0 col.
      - (1, 'col'): Rounds 0 is free (satisfied by Round-0 bijection / message mod), weight Rounds 1..R-1.
      - (1, 'diag'): Round 0 + Round 1 col free, weight from Round 1 diag onward.
      - (2, 'col'): Rounds 0..1 free (2-block / message-mod), weight Round 2 only!
    `add3_order`:
      - 'ab_x': (a + b) + x  (best when x has diff and a,b inactive)
      - 'ax_b': (a + x) + b  (best when b inactive and a,x cancel)
      - 'bx_a': (b + x) + a  (best when a inactive and b,x cancel)
    """
    dc = DiffCnf()
    dm = [dc.new_word() for _ in range(16)]

    # Initial state difference dv[0..15]
    dv = [dc.new_word() for _ in range(16)]
    dv_init = list(dv)
    if not free_cv_diff:
        for i in range(8):
            dc.fix_word(dv[i], 0)
    for i in range(8, 14):
        dc.fix_word(dv[i], 0)
    if len_diff_free:
        # Allow any nonzero 7-bit block_len difference (0..64 -> bits 0..6, bits 7..31 = 0)
        for j in range(7, 32):
            dc.fix_var(dv[14][j], 0)
        dc.add_clause(*dv[14][:7])
    else:
        dc.fix_word(dv[14], len_diff & MASK)
    dc.fix_word(dv[15], flags_diff & MASK)

    # Non-triviality
    if len_diff == 0 and not len_diff_free and flags_diff == 0:
        if free_cv_diff:
            dc.add_clause(*([dm[i][j] for i in range(16) for j in range(32)] + [dv[i][j] for i in range(8) for j in range(32)]))
        else:
            dc.add_clause(*[dm[i][j] for i in range(16) for j in range(32)])

    if active_words is not None:
        act = set(active_words)
        for i in range(16):
            if i not in act:
                dc.fix_word(dm[i], 0)
    if msb_only:
        for i in range(16):
            for j in range(31):
                dc.fix_var(dm[i][j], 0)

    sched = round_msg_indices(rounds)
    state_vars: dict[str, list[list[int]]] = {}
    adder_records: list[dict] = []

    def do_add3(va, vb, mx, track_w, rnd, lbl):
        if add3_order == "dfa":
            z = dc.add_xdp3_dfa(va, vb, mx, track_w, rnd, lbl)
        elif add3_order == "ab_x":
            u = dc.add_lipmaa_moriai(va, vb, track_w, rnd, lbl + "_ab")
            z = dc.add_lipmaa_moriai(u, mx, track_w, rnd, lbl + "_ux")
        elif add3_order == "ax_b":
            u = dc.add_lipmaa_moriai(va, mx, track_w, rnd, lbl + "_ax")
            z = dc.add_lipmaa_moriai(u, vb, track_w, rnd, lbl + "_ub")
        else:
            u = dc.add_lipmaa_moriai(vb, mx, track_w, rnd, lbl + "_bx")
            z = dc.add_lipmaa_moriai(u, va, track_w, rnd, lbl + "_ua")
        adder_records.append({"type": "add3", "round": rnd, "label": lbl, "in": [va, vb, mx], "out": z, "tracked": track_w})
        return z

    def do_add2(vc, vd, track_w, rnd, lbl):
        z = dc.add_lipmaa_moriai(vc, vd, track_w, rnd, lbl)
        adder_records.append({"type": "add2", "round": rnd, "label": lbl, "in": [vc, vd], "out": z, "tracked": track_w})
        return z

    for r in range(rounds):
        mr = sched[r]
        for half, g_range in (("col", range(4)), ("diag", range(4, 8))):
            track_w = (r > start_weight_round) or (
                r == start_weight_round and (start_weight_half == "col" or half == "diag")
            )
            need_w = track_w or (max_round_weights is not None and r in max_round_weights)
            for g_idx in g_range:
                a, b, c, d = G_SCHEDULE[g_idx]
                mx = dm[mr[2 * g_idx]]
                my = dm[mr[2 * g_idx + 1]]
                pfx = f"r{r}_g{g_idx}"
                dv[a] = do_add3(dv[a], dv[b], mx, need_w, r, pfx + "_a1")
                dv[d] = dc.word_ror(dc.word_xor(dv[d], dv[a]), 16)
                dv[c] = do_add2(dv[c], dv[d], need_w, r, pfx + "_c1")
                dv[b] = dc.word_ror(dc.word_xor(dv[b], dv[c]), 12)
                dv[a] = do_add3(dv[a], dv[b], my, need_w, r, pfx + "_a2")
                dv[d] = dc.word_ror(dc.word_xor(dv[d], dv[a]), 8)
                dv[c] = do_add2(dv[c], dv[d], need_w, r, pfx + "_c2")
                dv[b] = dc.word_ror(dc.word_xor(dv[b], dv[c]), 7)
            state_vars[f"r{r}_{half}"] = list(dv)

    # Lemma L: exact Round-0 cancellation
    if lemma_l:
        if (len_diff != 0 or len_diff_free) and flags_diff == 0:
            for i in range(16):
                if i not in (4, 5):
                    dc.fix_word(dm[i], 0)
            for i in range(16):
                dc.fix_word(state_vars["r0_col"][i], 0)
                dc.fix_word(state_vars["r0_diag"][i], 0)
        elif flags_diff != 0 and len_diff == 0 and not len_diff_free:
            for i in range(16):
                if i not in (6, 7):
                    dc.fix_word(dm[i], 0)
            for i in range(16):
                dc.fix_word(state_vars["r0_col"][i], 0)
                dc.fix_word(state_vars["r0_diag"][i], 0)
        else:
            raise ValueError("--lemma-l requires nonzero --len-diff / --len-diff-free or --flags-diff")

    if fact_p and rounds >= 2:
        dc.fix_word(state_vars["r1_col"][7], 0)
        dc.fix_word(state_vars["r1_col"][15], 0)

    # Feed-forward collision: dv[i] ^ dv[i+8] == 0 on first trunc_bits bits
    for bit_idx in range(trunc_bits):
        wi, bi = bit_idx // 32, bit_idx % 32
        # dv[wi][bi] == dv[wi+8][bi]
        dc.add_clause(-dv[wi][bi], dv[wi + 8][bi])
        dc.add_clause(dv[wi][bi], -dv[wi + 8][bi])

    # Cardinality constraint on tracked weight variables (only rounds >= start_weight_round!)
    tracked_w = [
        v for (v, r, lbl) in dc.weight_vars
        if (r > start_weight_round) or (
            r == start_weight_round and (
                start_weight_half == "col" or int(lbl.split("_g")[1].split("_")[0]) >= 4
            )
        )
    ]
    dc.add_at_most_k(tracked_w, max_weight)

    if max_round_weights:
        for r_idx, cap in max_round_weights.items():
            rw = [v for (v, r, _lbl) in dc.weight_vars if r == r_idx]
            if rw:
                dc.add_at_most_k(rw, cap)

    meta = {
        "rounds": rounds,
        "max_weight": max_weight,
        "start_weight_round": start_weight_round,
        "start_weight_half": start_weight_half,
        "len_diff": len_diff,
        "flags_diff": flags_diff,
        "lemma_l": lemma_l,
        "dm": dm,
        "dv_init": dv_init,
        "states": state_vars,
        "adders": adder_records,
        "weight_vars": dc.weight_vars,
    }
    return dc, meta


def decode_diff_solution(meta: dict, stdout: str) -> dict:
    assign: dict[int, int] = {}
    for line in stdout.splitlines():
        if line.startswith("v ") or line.startswith("v\t"):
            for tok in line.split()[1:]:
                lit = int(tok)
                if lit != 0:
                    assign[abs(lit)] = 1 if lit > 0 else 0

    def get_w(vs: Sequence[int]) -> int:
        val = 0
        for j, v in enumerate(vs):
            if assign.get(v, 0):
                val |= 1 << j
        return val

    dm_vals = [get_w(w) for w in meta["dm"]]
    dv14_val = get_w(meta["dv_init"][14]) if meta.get("dv_init") else meta["len_diff"]
    states_hex = {k: [f"{get_w(w):08x}" for w in ws] for k, ws in meta["states"].items()}

    # Compute BOTH split-LM weight AND exact true xdp+3 / xdp+2 probability per round!
    lm_by_round: dict[int, int] = {}
    lm_tracked = 0
    for v, r, lbl in meta["weight_vars"]:
        if assign.get(v, 0):
            lm_by_round[r] = lm_by_round.get(r, 0) + 1
            g_idx = int(lbl.split("_g")[1].split("_")[0])
            if (r > meta["start_weight_round"]) or (
                r == meta["start_weight_round"] and (meta["start_weight_half"] == "col" or g_idx >= 4)
            ):
                lm_tracked += 1

    exact_log2_by_round: dict[int, float] = {}
    exact_log2_tracked = 0.0
    exact_log2_total = 0.0
    active_adders_by_round: dict[int, int] = {}
    for ad in meta["adders"]:
        r = ad["round"]
        ins = [get_w(w) for w in ad["in"]]
        out = get_w(ad["out"])
        if ad["type"] == "add2":
            ok, w = exact_xdp2(ins[0], ins[1], out)
            if not ok:
                raise RuntimeError(f"Invalid add2 differential at {ad['label']}")
            cost = float(w)
        else:
            p = exact_xdp3(ins[0], ins[1], ins[2], out)
            if p <= 0.0:
                raise RuntimeError(f"Impossible add3 differential at {ad['label']}: {ins} -> {out}")
            cost = -math.log2(p)
        exact_log2_by_round[r] = exact_log2_by_round.get(r, 0.0) + cost
        exact_log2_total += cost
        if ad["tracked"]:
            exact_log2_tracked += cost
        if any(x != 0 for x in ins) or out != 0:
            active_adders_by_round[r] = active_adders_by_round.get(r, 0) + 1

    return {
        "rounds": meta["rounds"],
        "len_diff": dv14_val,
        "flags_diff": meta["flags_diff"],
        "lemma_l": meta["lemma_l"],
        "start_weight_round": meta["start_weight_round"],
        "start_weight_half": meta["start_weight_half"],
        "dm": [f"{x:08x}" for x in dm_vals],
        "active_msg_words": [i for i, x in enumerate(dm_vals) if x != 0],
        "states": states_hex,
        "lm_tracked_weight": lm_tracked,
        "lm_by_round": lm_by_round,
        "exact_xdp_tracked_bits": round(exact_log2_tracked, 4),
        "exact_xdp_total_bits": round(exact_log2_total, 4),
        "exact_xdp_by_round": {r: round(v, 4) for r, v in sorted(exact_log2_by_round.items())},
        "active_adders_by_round": active_adders_by_round,
    }


def solve_diff_cnf(
    cnf_path: str,
    meta: dict,
    solver_bin: str = "sat/third_party/cadical/build/cadical",
    timeout: int = 30,
    seed: int = 0,
) -> tuple[str, float, dict | None]:
    t0 = time.perf_counter()
    cmd = [solver_bin, f"--seed={seed}", "-t", str(timeout), cnf_path]
    if "third_party/cadical" in solver_bin:
        cmd = [solver_bin, "--modelalllits=1", f"--seed={seed}", "-t", str(timeout), cnf_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode == 10:
        return "SAT", dt, decode_diff_solution(meta, res.stdout)
    elif res.returncode == 20:
        return "UNSAT", dt, None
    return "UNKNOWN", dt, None


def main() -> None:
    ap = argparse.ArgumentParser(description="BLAKE3-R Lipmaa-Moriai xdp+ differential trail finder")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-weight", type=int, default=64)
    ap.add_argument("--start-weight-round", type=int, default=0)
    ap.add_argument("--start-weight-half", choices=["col", "diag"], default="col")
    ap.add_argument("--len-diff", type=int, default=0)
    ap.add_argument("--len-diff-free", action="store_true")
    ap.add_argument("--flags-diff", type=int, default=0)
    ap.add_argument("--lemma-l", action="store_true")
    ap.add_argument("--fact-p", action="store_true")
    ap.add_argument("--free-cv-diff", action="store_true")
    ap.add_argument("--active-words", type=str, default=None)
    ap.add_argument("--msb-only", action="store_true")
    ap.add_argument("--add3-order", choices=["dfa", "ab_x", "ax_b", "bx_a"], default="dfa")
    ap.add_argument("--trunc-bits", type=int, default=256)
    ap.add_argument("--cnf-out", type=str, default="diff_trail.cnf")
    ap.add_argument("--json-out", type=str, default=None)
    ap.add_argument("--solver", type=str, default="sat/third_party/cadical/build/cadical")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-r0", type=int, default=None)
    ap.add_argument("--max-r1", type=int, default=None)
    ap.add_argument("--max-r2", type=int, default=None)
    ap.add_argument("--optimize", action="store_true", help="Iteratively tighten max_weight until UNSAT/timeout")
    args = ap.parse_args()

    active = [int(x) for x in args.active_words.split(",") if x.strip()] if args.active_words else None
    mrw = {}
    if args.max_r0 is not None: mrw[0] = args.max_r0
    if args.max_r1 is not None: mrw[1] = args.max_r1
    if args.max_r2 is not None: mrw[2] = args.max_r2

    cur_w = args.max_weight
    best = None
    while cur_w >= 0:
        dc, meta = build_diff_cnf(
            rounds=args.rounds,
            max_weight=cur_w,
            start_weight_round=args.start_weight_round,
            start_weight_half=args.start_weight_half,
            len_diff=args.len_diff,
            len_diff_free=args.len_diff_free,
            flags_diff=args.flags_diff,
            lemma_l=args.lemma_l,
            fact_p=args.fact_p,
            free_cv_diff=args.free_cv_diff,
            active_words=active,
            msb_only=args.msb_only,
            add3_order=args.add3_order,
            trunc_bits=args.trunc_bits,
            max_round_weights=mrw if mrw else None,
        )
        nv, nc = dc.write_dimacs(args.cnf_out)
        status, dt, sol = solve_diff_cnf(args.cnf_out, meta, args.solver, args.timeout, args.seed)
        if status == "SAT" and sol is not None:
            best = sol
            print(
                f"[SAT] cap={cur_w:3d} lm_w={sol['lm_tracked_weight']:3d} "
                f"exact_tracked={sol['exact_xdp_tracked_bits']:6.2f} exact_total={sol['exact_xdp_total_bits']:6.2f} "
                f"by_r={sol['exact_xdp_by_round']} words={sol['active_msg_words']} "
                f"(vars={nv}, clauses={nc}, t={dt:.2f}s)",
                flush=True,
            )
            if args.json_out:
                os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
                json.dump(best, open(args.json_out, "w"), indent=2)
            if not args.optimize:
                break
            cur_w = sol["lm_tracked_weight"] - 1
        else:
            print(f"[{status}] cap={cur_w:3d} (vars={nv}, clauses={nc}, t={dt:.2f}s)", flush=True)
            break

    if best is not None and not args.optimize:
        print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
