#!/usr/bin/env python3
"""Bit-exact BLAKE3-R (R=1..7) DIMACS CNF generator & verifier.

Supports:
  1. Single-instance verification CNF (--mode verify):
     Pins a concrete message (or leaves it free) and encodes exact R-round
     BLAKE3 compression (3-input/2-input Espresso-minimized column adders +
     XOR + free bit rotations + final feed-forward h[i] = v[i] ^ v[i+8]).
  2. Twin-instance collision CNF (--mode collide):
     Encodes two complete R-round BLAKE3 compressions (M1, M2) with pair bits
     (f, g, d) where d = f ^ g, emitting `c b3_*` metadata so BOTH stock
     CaDiCaL (`/usr/bin/cadical`, CaDiCaL 3.1.0, CryptoMiniSat5) AND our custom
     IPASIR-UP pair-domain carry-DP solver (`blake3_shaman`) run directly on
     the exact same DIMACS CNF.

All bit-exact constraints match the official BLAKE3 specification (single-chunk, R=1..7 rounds).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import subprocess
import sys
import time
from typing import Iterable, Sequence

from blake3_ref import (
    CHUNK_END,
    CHUNK_START,
    G_SCHEDULE,
    IV,
    MASK,
    PARENT,
    ROOT,
    blake3,
    compress,
    compress_trace,
    lemma_l_partner_words,
    round_msg_indices,
)

TABLES_PATH = os.path.join(os.path.dirname(__file__), "adder_tables.json")
with open(TABLES_PATH, "r") as _f:
    ADDER_TABLES = json.load(_f)

HA_CLAUSES = [tuple(c) for c in ADDER_TABLES["ha"]]       # (a, b, z, t)
FA_CLAUSES = [tuple(c) for c in ADDER_TABLES["fa"]]       # (a, b, c, z, t)
A3_1_CLAUSES = [tuple(c) for c in ADDER_TABLES["a3_1"]]   # (a, b, x, t_prev, z, t, T)
A3_2_CLAUSES = [tuple(c) for c in ADDER_TABLES["a3_2"]]   # (a, b, x, t_prev, T_prev2, z, t, T)

# Exploratory Fact-P advice record from blake3-r2 proof Section 3.2 (optional benchmark pin)
FACT_P_ADVICE = {
    "X3": 0xBF1C5F38,
    "X7": 0xC0E3A0C8,
    "X11": 0xC4036000,
    "X15": 0xC0C5FB02,
    "W4": 0x7FFFFFFA,
    "W13": 0x00074004,
}


class CnfBuilder:
    """Fast DIMACS CNF builder with pair-bit & shaman model metadata."""

    def __init__(self) -> None:
        self.nvars: int = 0
        self.clauses: list[tuple[int, ...]] = []
        self.comments: list[str] = []
        # Metadata for twin-instance shaman::Model reconstruction
        # pb_list[i] = (f, g, d), pb_list[0] = (0, 0, 0) constant zero
        self.pb_list: list[tuple[int, int, int]] = [(0, 0, 0)]
        self.xor_cols: list[tuple[int, int, int]] = []  # (a_pb, b_pb, out_pb)
        self.adders: list[dict] = []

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

    def add_eq(self, a: int, b: int) -> None:
        self.clauses.append((-a, b))
        self.clauses.append((a, -b))

    def _apply_table(self, table: list[tuple[int, ...]], vs: Sequence[int]) -> None:
        for tmpl in table:
            self.clauses.append(tuple(vs[l - 1] if l > 0 else -vs[-l - 1] for l in tmpl))

    def add_word_xor(self, a: Sequence[int], b: Sequence[int]) -> list[int]:
        out = self.new_word()
        for j in range(32):
            self.add_xor2(a[j], b[j], out[j])
        return out

    def add_word_add2(self, a: Sequence[int], b: Sequence[int]) -> tuple[list[int], list[int]]:
        z = self.new_word()
        t = self.new_word()
        self._apply_table(HA_CLAUSES, (a[0], b[0], z[0], t[0]))
        for j in range(1, 32):
            self._apply_table(FA_CLAUSES, (a[j], b[j], t[j - 1], z[j], t[j]))
        return z, t

    def add_word_add3(
        self, a: Sequence[int], b: Sequence[int], x: Sequence[int], ripple2: bool = False
    ) -> tuple[list[int], list[int], list[int] | None]:
        if ripple2:
            ab, _ = self.add_word_add2(a, b)
            z, t = self.add_word_add2(ab, x)
            return z, t, None
        z = self.new_word()
        t = self.new_word()
        T = self.new_word()
        # T[0] is unused (col 0 has only 3 addends -> hasT = 0xFFFFFFFE); pin T[0]=0
        self.fix_var(T[0], 0)
        self._apply_table(FA_CLAUSES, (a[0], b[0], x[0], z[0], t[0]))
        self._apply_table(A3_1_CLAUSES, (a[1], b[1], x[1], t[0], z[1], t[1], T[1]))
        self._apply_table(A3_1_CLAUSES, (a[2], b[2], x[2], t[1], z[2], t[2], T[2]))
        for j in range(3, 32):
            self._apply_table(A3_2_CLAUSES, (a[j], b[j], x[j], t[j - 1], T[j - 2], z[j], t[j], T[j]))
        return z, t, T

    # --- Pair-bit helpers for twin-instance collision CNF ---
    def new_pair_word(self) -> tuple[list[int], list[int], list[int], list[int]]:
        """Allocate (f[32], g[32], d[32], pb_ids[32]) with d = f ^ g."""
        f = self.new_word()
        g = self.new_word()
        d = self.new_word()
        pbs = []
        for j in range(32):
            self.add_xor2(f[j], g[j], d[j])
            pb_id = len(self.pb_list)
            self.pb_list.append((f[j], g[j], d[j]))
            pbs.append(pb_id)
        return f, g, d, pbs

    def pair_xor(
        self,
        wa: tuple[list[int], list[int], list[int], list[int]],
        wb: tuple[list[int], list[int], list[int], list[int]],
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        out = self.new_pair_word()
        for j in range(32):
            self.add_xor2(wa[0][j], wb[0][j], out[0][j])
            self.add_xor2(wa[1][j], wb[1][j], out[1][j])
            # Also add redundant difference XOR clause (helps stock CaDiCaL massively!)
            self.add_xor2(wa[2][j], wb[2][j], out[2][j])
            self.xor_cols.append((wa[3][j], wb[3][j], out[3][j]))
        return out

    def pair_ror(
        self, w: tuple[list[int], list[int], list[int], list[int]], r: int
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """Free bit rotation (zero variables, zero clauses!)."""
        f, g, d, pbs = w
        return (
            [f[(j + r) % 32] for j in range(32)],
            [g[(j + r) % 32] for j in range(32)],
            [d[(j + r) % 32] for j in range(32)],
            [pbs[(j + r) % 32] for j in range(32)],
        )

    def pair_add2(
        self,
        wa: tuple[list[int], list[int], list[int], list[int]],
        wb: tuple[list[int], list[int], list[int], list[int]],
        step_id: int,
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        wz = self.new_pair_word()
        wt = self.new_pair_word()
        for copy in (0, 1):
            a, b, z, t = wa[copy], wb[copy], wz[copy], wt[copy]
            self._apply_table(HA_CLAUSES, (a[0], b[0], z[0], t[0]))
            for j in range(1, 32):
                self._apply_table(FA_CLAUSES, (a[j], b[j], t[j - 1], z[j], t[j]))
        # Redundant XOR-difference linear relation for stock CaDiCaL:
        # d_z[0] = d_a[0] ^ d_b[0]; d_z[j] = d_a[j] ^ d_b[j] ^ d_t[j-1]
        self.add_xor2(wa[2][0], wb[2][0], wz[2][0])
        for j in range(1, 32):
            # 4-var XOR: d_a[j] ^ d_b[j] ^ d_t[j-1] ^ d_z[j] = 0 (8 clauses)
            u, v, c, s = wa[2][j], wb[2][j], wt[2][j - 1], wz[2][j]
            for sgn in (
                (-u, -v, -c, s), (-u, -v, c, -s), (-u, v, -c, -s), (-u, v, c, s),
                (u, -v, -c, -s), (u, -v, c, s), (u, v, -c, s), (u, v, c, -s),
            ):
                self.clauses.append(sgn)
        self.adders.append(
            {
                "kind": "C",
                "step": step_id,
                "n": 2,
                "hasT": 0,
                "ops": [wa[3], wb[3]],
                "z": wz[3],
                "t": wt[3],
                "T": None,
            }
        )
        return wz

    def pair_add3(
        self,
        wa: tuple[list[int], list[int], list[int], list[int]],
        wb: tuple[list[int], list[int], list[int], list[int]],
        wx: tuple[list[int], list[int], list[int], list[int]],
        step_id: int,
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        wz = self.new_pair_word()
        wt = self.new_pair_word()
        wT = self.new_pair_word()
        # Pin unused T[0] to (0, 0, 0)
        self.fix_var(wT[0][0], 0)
        self.fix_var(wT[1][0], 0)
        self.fix_var(wT[2][0], 0)
        for copy in (0, 1):
            a, b, x, z, t, T = wa[copy], wb[copy], wx[copy], wz[copy], wt[copy], wT[copy]
            self._apply_table(FA_CLAUSES, (a[0], b[0], x[0], z[0], t[0]))
            self._apply_table(A3_1_CLAUSES, (a[1], b[1], x[1], t[0], z[1], t[1], T[1]))
            self._apply_table(A3_1_CLAUSES, (a[2], b[2], x[2], t[1], z[2], t[2], T[2]))
            for j in range(3, 32):
                self._apply_table(A3_2_CLAUSES, (a[j], b[j], x[j], t[j - 1], T[j - 2], z[j], t[j], T[j]))
        self.adders.append(
            {
                "kind": "A",
                "step": step_id,
                "n": 3,
                "hasT": 0xFFFFFFFE,
                "ops": [wa[3], wb[3], wx[3]],
                "z": wz[3],
                "t": wt[3],
                "T": wT[3],
            }
        )
        return wz

    def add_at_most_k(self, lits: Sequence[int], k: int) -> None:
        """Sinz sequential counter: sum(lits) <= k."""
        n = len(lits)
        if k >= n:
            return
        if k == 0:
            for x in lits:
                self.add_clause(-x)
            return
        # s[i][j] means sum(lits[0..i]) >= j+1, for i in 0..n-1, j in 0..k-1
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

    def write_dimacs(self, path: str, emit_shaman_meta: bool = False) -> tuple[int, int]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            for c in self.comments:
                f.write(f"c {c}\n")
            if emit_shaman_meta:
                # Compact metadata for blake3_shaman (ignored as comments by stock CaDiCaL)
                f.write(f"c b3_counts {len(self.pb_list) - 1} {len(self.xor_cols)} {len(self.adders)}\n")
                # Emit contiguous 32-bit blocks for pair bits to keep comments tiny
                i = 1
                nb = len(self.pb_list)
                while i < nb:
                    # Check if a 32-bit word block starts at i with stride +1
                    if i + 32 <= nb:
                        f0, g0, d0 = self.pb_list[i]
                        ok = True
                        for j in range(1, 32):
                            fj, gj, dj = self.pb_list[i + j]
                            if fj != f0 + j or gj != g0 + j or dj != d0 + j:
                                ok = False
                                break
                        if ok:
                            f.write(f"c b3_pb32 {i} {f0} {g0} {d0}\n")
                            i += 32
                            continue
                    fi, gi, di = self.pb_list[i]
                    f.write(f"c b3_pb {i} {fi} {gi} {di}\n")
                    i += 1
                for a_pb, b_pb, o_pb in self.xor_cols:
                    f.write(f"c b3_xor {a_pb} {b_pb} {o_pb}\n")
                for ad in self.adders:
                    # Format: c b3_add <kind> <step> <n> <hasT_hex> <ops...> <z> <t> <T or -1>
                    # Note: each word is encoded by its 32 pb IDs (compact if contiguous or rotated!)
                    def enc_w(pbs: Sequence[int]) -> str:
                        if all(pbs[j] == pbs[0] + j for j in range(32)):
                            return f"W{pbs[0]}"
                        # Check if rotated contiguous block
                        m_idx = min(range(32), key=lambda k: pbs[k])
                        base_pb = pbs[m_idx]
                        if all(pbs[(m_idx + j) % 32] == base_pb + j for j in range(32)):
                            r = (32 - m_idx) % 32
                            return f"R{base_pb}:{r}"
                        return "L" + ",".join(str(x) for x in pbs)

                    parts = [
                        "c b3_add",
                        ad["kind"],
                        str(ad["step"]),
                        str(ad["n"]),
                        f"{ad['hasT']:08x}",
                    ]
                    for op in ad["ops"]:
                        parts.append(enc_w(op))
                    parts.append(enc_w(ad["z"]))
                    parts.append(enc_w(ad["t"]))
                    parts.append(enc_w(ad["T"]) if ad["T"] is not None else "NONE")
                    f.write(" ".join(parts) + "\n")
            f.write(f"p cnf {self.nvars} {len(self.clauses)}\n")
            # Write clauses in chunks for speed
            buf = []
            for cl in self.clauses:
                buf.append(" ".join(str(l) for l in cl) + " 0\n")
                if len(buf) >= 16384:
                    f.write("".join(buf))
                    buf.clear()
            if buf:
                f.write("".join(buf))
        return self.nvars, len(self.clauses)


def ror_vars(w: Sequence[int], r: int) -> list[int]:
    return [w[(j + r) % 32] for j in range(32)]


def build_single_cnf(
    rounds: int,
    block_len: int = 64,
    flags: int = CHUNK_START | CHUNK_END | ROOT,
    counter: int = 0,
    cv: Sequence[int] = IV,
    pin_words: Sequence[int] | None = None,
    ripple2: bool = False,
) -> tuple[CnfBuilder, dict]:
    """Encode single-instance R-round BLAKE3 compression."""
    cb = CnfBuilder()
    cb.comments.append(f"b3_mode verify rounds={rounds} block_len={block_len} flags={flags} counter={counter}")

    m = [cb.new_word() for _ in range(16)]
    if pin_words is not None:
        for i in range(16):
            cb.fix_word(m[i], pin_words[i])
    else:
        # Enforce zero padding for bytes block_len..63
        for byte_idx in range(block_len, 64):
            wi, bi = byte_idx // 4, (byte_idx % 4) * 8
            for bit in range(8):
                cb.fix_var(m[wi][bi + bit], 0)

    init_vals = list(cv) + list(IV[:4]) + [counter & MASK, (counter >> 32) & MASK, block_len & MASK, flags & MASK]
    v = [cb.new_word() for _ in range(16)]
    for i in range(16):
        cb.fix_word(v[i], init_vals[i])

    sched = round_msg_indices(rounds)
    for r in range(rounds):
        mr = sched[r]
        for g_idx, (a, b, c, d) in enumerate(G_SCHEDULE):
            mx = m[mr[2 * g_idx]]
            my = m[mr[2 * g_idx + 1]]
            v[a], _, _ = cb.add_word_add3(v[a], v[b], mx, ripple2=ripple2)
            v[d] = ror_vars(cb.add_word_xor(v[d], v[a]), 16)
            v[c], _ = cb.add_word_add2(v[c], v[d])
            v[b] = ror_vars(cb.add_word_xor(v[b], v[c]), 12)
            v[a], _, _ = cb.add_word_add3(v[a], v[b], my, ripple2=ripple2)
            v[d] = ror_vars(cb.add_word_xor(v[d], v[a]), 8)
            v[c], _ = cb.add_word_add2(v[c], v[d])
            v[b] = ror_vars(cb.add_word_xor(v[b], v[c]), 7)

    out = [cb.add_word_xor(v[i], v[i + 8]) for i in range(8)]
    meta = {
        "mode": "verify",
        "rounds": rounds,
        "block_len": block_len,
        "flags": flags,
        "counter": counter,
        "cv": list(cv),
        "msg_vars": [w[0] for w in m],
        "out_vars": [w[0] for w in out],
    }
    cb.comments.append("b3_json " + json.dumps(meta, separators=(",", ":")))
    return cb, meta


def build_collision_cnf(
    rounds: int,
    len1: int = 64,
    len2: int = 64,
    flags1: int = CHUNK_START | CHUNK_END | ROOT,
    flags2: int = CHUNK_START | CHUNK_END | ROOT,
    counter1: int | None = 0,
    counter2: int | None = 0,
    free_counter: bool = False,
    free_cv: bool = False,
    trunc_bits: int = 256,
    extra_resid_bits: int | None = None,
    lemma_l: bool = False,
    fact_p: bool = False,
    pin_c3_advice: bool = False,
    active_words: Sequence[int] | None = None,
    fixed_word_diffs: dict[int, int] | None = None,
    msb_only: bool = False,
    max_active_words: int | None = None,
    max_msg_diff_hw: int | None = None,
    trail: dict | None = None,
    trail_rounds: int | None = None,
    trail_only_msg: bool = False,
    pin_words1: Sequence[int] | None = None,
    pin_words2: Sequence[int] | None = None,
    pin_cv: Sequence[int] | None = None,
) -> tuple[CnfBuilder, dict]:
    """Build twin-instance BLAKE3-R collision CNF (both stock CaDiCaL and blake3_shaman compatible)."""
    cb = CnfBuilder()
    cb.comments.append(
        f"b3_mode collide rounds={rounds} len1={len1} len2={len2} flags1={flags1} flags2={flags2} "
        f"trunc={trunc_bits} lemma_l={int(lemma_l)} fact_p={int(fact_p)}"
    )

    # Message words (16 pair words)
    m = [cb.new_pair_word() for _ in range(16)]

    # Zero-padding constraints for bytes len1..63 (copy 0) and len2..63 (copy 1)
    for byte_idx in range(len1, 64):
        wi, bi = byte_idx // 4, (byte_idx % 4) * 8
        for bit in range(8):
            cb.fix_var(m[wi][0][bi + bit], 0)
    for byte_idx in range(len2, 64):
        wi, bi = byte_idx // 4, (byte_idx % 4) * 8
        for bit in range(8):
            cb.fix_var(m[wi][1][bi + bit], 0)

    if pin_words1 is not None:
        for i in range(16):
            cb.fix_word(m[i][0], pin_words1[i])
    if pin_words2 is not None:
        for i in range(16):
            cb.fix_word(m[i][1], pin_words2[i])

    # Initial state v[0..15]
    v = [cb.new_pair_word() for _ in range(16)]
    init_v = list(v)
    cv_vals = list(pin_cv) if pin_cv is not None else list(IV)
    if free_cv:
        # Shared free chaining value (e.g., block 1 of a 2-block chunk, same block 0)
        for i in range(8):
            cb.fix_word(v[i][2], 0)
    else:
        for i in range(8):
            cb.fix_word(v[i][0], cv_vals[i])
            cb.fix_word(v[i][1], cv_vals[i])
            cb.fix_word(v[i][2], 0)
    # v[8..11] = IV[0..3]
    for i in range(4):
        cb.fix_word(v[8 + i][0], IV[i])
        cb.fix_word(v[8 + i][1], IV[i])
        cb.fix_word(v[8 + i][2], 0)
    # v[12], v[13] = counter
    if free_counter:
        # Shared free 32-bit chunk counter t >= 1 (v[13] = 0), same counter for both messages
        cb.fix_word(v[12][2], 0)
        cb.add_clause(*v[12][0])  # counter != 0
        cb.fix_word(v[13][0], 0)
        cb.fix_word(v[13][1], 0)
        cb.fix_word(v[13][2], 0)
    else:
        c1 = 0 if counter1 is None else counter1
        c2 = 0 if counter2 is None else counter2
        cb.fix_word(v[12][0], c1 & MASK)
        cb.fix_word(v[12][1], c2 & MASK)
        cb.fix_word(v[12][2], (c1 ^ c2) & MASK)
        cb.fix_word(v[13][0], (c1 >> 32) & MASK)
        cb.fix_word(v[13][1], (c2 >> 32) & MASK)
        cb.fix_word(v[13][2], ((c1 >> 32) ^ (c2 >> 32)) & MASK)
    # v[14] = block_len
    cb.fix_word(v[14][0], len1 & MASK)
    cb.fix_word(v[14][1], len2 & MASK)
    cb.fix_word(v[14][2], (len1 ^ len2) & MASK)
    # v[15] = flags
    cb.fix_word(v[15][0], flags1 & MASK)
    cb.fix_word(v[15][1], flags2 & MASK)
    cb.fix_word(v[15][2], (flags1 ^ flags2) & MASK)

    # Execute R rounds
    sched = round_msg_indices(rounds)
    state_snapshots: dict[str, list[tuple[list[int], list[int], list[int], list[int]]]] = {}
    step_id = 0
    for r in range(rounds):
        mr = sched[r]
        for half, g_range in (("col", range(4)), ("diag", range(4, 8))):
            for g_idx in g_range:
                a, b, c, d = G_SCHEDULE[g_idx]
                mx = m[mr[2 * g_idx]]
                my = m[mr[2 * g_idx + 1]]
                v[a] = cb.pair_add3(v[a], v[b], mx, step_id); step_id += 1
                v[d] = cb.pair_ror(cb.pair_xor(v[d], v[a]), 16)
                v[c] = cb.pair_add2(v[c], v[d], step_id); step_id += 1
                v[b] = cb.pair_ror(cb.pair_xor(v[b], v[c]), 12)
                v[a] = cb.pair_add3(v[a], v[b], my, step_id); step_id += 1
                v[d] = cb.pair_ror(cb.pair_xor(v[d], v[a]), 8)
                v[c] = cb.pair_add2(v[c], v[d], step_id); step_id += 1
                v[b] = cb.pair_ror(cb.pair_xor(v[b], v[c]), 7)
            state_snapshots[f"r{r}_{half}"] = list(v)

    # Feed-forward: out[i] = v[i] ^ v[i+8] for i = 0..7
    out = [cb.pair_xor(v[i], v[i + 8]) for i in range(8)]

    # Collision constraint on first `trunc_bits` bits of the 256-bit digest
    for bit_idx in range(trunc_bits):
        wi, bi = bit_idx // 32, bit_idx % 32
        cb.fix_var(out[wi][2][bi], 0)
    # Optional Lemma-H residual constraint: fix free half (o[0,2,5,7] = 128 bits) + K residual bits of (o[1,3,4,6])
    if extra_resid_bits is not None:
        for wi in (0, 2, 5, 7):
            cb.fix_word(out[wi][2], 0)
        resid_words = (1, 3, 4, 6)
        for k in range(extra_resid_bits):
            wi, bi = resid_words[k // 32], k % 32
            cb.fix_var(out[wi][2][bi], 0)

    # Non-triviality: M1 != M2 (automatic if len1 != len2 or flags1 != flags2)
    if len1 == len2 and flags1 == flags2 and counter1 == counter2:
        all_msg_d = [m[i][2][j] for i in range(16) for j in range(32)]
        cb.add_clause(*all_msg_d)

    # Optional Lemma L: exact Round-0 cancellation for len1 != len2 (or cross-domain flags1 != flags2)
    if lemma_l:
        if len1 != len2 and flags1 == flags2:
            # Only w4 and w5 may differ; all of r0_col and r0_diag have d = 0
            for i in range(16):
                if i not in (4, 5):
                    cb.fix_word(m[i][2], 0)
            for i in range(16):
                cb.fix_word(state_snapshots["r0_col"][i][2], 0)
                cb.fix_word(state_snapshots["r0_diag"][i][2], 0)
        elif flags1 != flags2 and len1 == len2:
            # Cross-domain K3 cancellation: only w6 and w7 may differ
            for i in range(16):
                if i not in (6, 7):
                    cb.fix_word(m[i][2], 0)
            for i in range(16):
                cb.fix_word(state_snapshots["r0_col"][i][2], 0)
                cb.fix_word(state_snapshots["r0_diag"][i][2], 0)
        else:
            raise ValueError("--lemma-l requires len1 != len2 or flags1 != flags2")

    # Optional Fact P: zero difference on Y[7] and Y[15] after r1_col (for 2-round Lemma L)
    if fact_p:
        if rounds < 2:
            raise ValueError("--fact-p requires rounds >= 2")
        cb.fix_word(state_snapshots["r1_col"][7][2], 0)
        cb.fix_word(state_snapshots["r1_col"][15][2], 0)

    if pin_c3_advice:
        X = state_snapshots["r0_diag"]
        cb.fix_word(X[3][0], FACT_P_ADVICE["X3"])
        cb.fix_word(X[7][0], FACT_P_ADVICE["X7"])
        cb.fix_word(X[11][0], FACT_P_ADVICE["X11"])
        cb.fix_word(X[15][0], FACT_P_ADVICE["X15"])
        cb.fix_word(m[4][0], FACT_P_ADVICE["W4"])
        cb.fix_word(m[13][0], FACT_P_ADVICE["W13"])

    # Optional message-word difference constraints
    if active_words is not None:
        act_set = set(active_words)
        for i in range(16):
            if i not in act_set:
                cb.fix_word(m[i][2], 0)
    if fixed_word_diffs:
        for i, diff_val in fixed_word_diffs.items():
            cb.fix_word(m[i][2], diff_val)
    if msb_only:
        for i in range(16):
            for j in range(31):
                cb.fix_var(m[i][2][j], 0)
    if max_active_words is not None:
        word_act = []
        for i in range(16):
            a_i = cb.new_var()
            # a_i = OR_j m[i][2][j]
            for j in range(32):
                cb.add_clause(-m[i][2][j], a_i)
            cb.add_clause(-a_i, *m[i][2])
            word_act.append(a_i)
        cb.add_at_most_k(word_act, max_active_words)
    if max_msg_diff_hw is not None:
        all_msg_d = [m[i][2][j] for i in range(16) for j in range(32)]
        cb.add_at_most_k(all_msg_d, max_msg_diff_hw)

    # Optional differential trail pinning
    if trail is not None:
        if "dm" in trail:
            for i, dv in enumerate(trail["dm"]):
                if dv is not None:
                    cb.fix_word(m[i][2], int(dv, 16) if isinstance(dv, str) else int(dv))
        if not trail_only_msg and "states" in trail:
            for key, words_d in trail["states"].items():
                if key not in state_snapshots:
                    continue
                if trail_rounds is not None:
                    r_idx = int(key[1])
                    if r_idx >= trail_rounds:
                        continue
                for i, dv in enumerate(words_d):
                    if dv is not None:
                        cb.fix_word(
                            state_snapshots[key][i][2],
                            int(dv, 16) if isinstance(dv, str) else int(dv),
                        )

    meta = {
        "mode": "collide",
        "rounds": rounds,
        "len1": len1,
        "len2": len2,
        "flags1": flags1,
        "flags2": flags2,
        "counter1": counter1,
        "counter2": counter2,
        "free_counter": free_counter,
        "free_cv": free_cv,
        "trunc_bits": trunc_bits,
        "msg1_vars": [w[0][0] for w in m],
        "msg2_vars": [w[1][0] for w in m],
        "cv1_vars": [init_v[i][0][0] for i in range(8)],
        "ctr1_vars": init_v[12][0][0],
        "out1_vars": [w[0][0] for w in out],
        "out2_vars": [w[1][0] for w in out],
    }
    cb.comments.append("b3_json " + json.dumps(meta, separators=(",", ":")))
    return cb, meta


def parse_cadical_model(text: str) -> dict[int, int]:
    """Parse `v ...` lines from CaDiCaL / CryptoMiniSat / blake3_shaman stdout."""
    assign: dict[int, int] = {}
    for line in text.splitlines():
        if line.startswith("v ") or line.startswith("v\t"):
            for tok in line.split()[1:]:
                lit = int(tok)
                if lit == 0:
                    continue
                assign[abs(lit)] = 1 if lit > 0 else 0
    return assign


def extract_word(assign: dict[int, int], base_var: int) -> int:
    val = 0
    for j in range(32):
        if assign.get(base_var + j, 0):
            val |= 1 << j
    return val


def load_meta_from_cnf(cnf_path: str) -> dict:
    with open(cnf_path, "r") as f:
        for line in f:
            if line.startswith("c b3_json "):
                return json.loads(line[len("c b3_json "):])
            if line.startswith("p cnf"):
                break
    raise ValueError(f"No c b3_json metadata found in {cnf_path}")


def verify_model_against_ref(cnf_path: str, solver_stdout: str) -> dict:
    """Decode SAT model and verify bit-exact against official BLAKE3-R reference."""
    meta = load_meta_from_cnf(cnf_path)
    assign = parse_cadical_model(solver_stdout)
    if not assign:
        raise ValueError("No variable assignment found in solver output")

    rounds = meta["rounds"]
    if meta["mode"] == "verify":
        words = [extract_word(assign, b) for b in meta["msg_vars"]]
        sat_out = [extract_word(assign, b) for b in meta["out_vars"]]
        ref_out = list(compress(meta["cv"], words, meta["counter"], meta["block_len"], meta["flags"], rounds)[:8])
        ok = sat_out == ref_out
        return {
            "ok": ok,
            "mode": "verify",
            "rounds": rounds,
            "words": [f"{w:08x}" for w in words],
            "sat_digest": struct.pack("<8I", *sat_out).hex(),
            "ref_digest": struct.pack("<8I", *ref_out).hex(),
        }

    # Collision mode
    w1 = [extract_word(assign, b) for b in meta["msg1_vars"]]
    w2 = [extract_word(assign, b) for b in meta["msg2_vars"]]
    cv = [extract_word(assign, b) for b in meta["cv1_vars"]]
    ctr1 = extract_word(assign, meta["ctr1_vars"]) if meta["free_counter"] else (meta["counter1"] or 0)
    ctr2 = ctr1 if meta["free_counter"] else (meta["counter2"] or 0)
    sat_o1 = [extract_word(assign, b) for b in meta["out1_vars"]]
    sat_o2 = [extract_word(assign, b) for b in meta["out2_vars"]]

    ref_o1 = list(compress(cv, w1, ctr1, meta["len1"], meta["flags1"], rounds)[:8])
    ref_o2 = list(compress(cv, w2, ctr2, meta["len2"], meta["flags2"], rounds)[:8])
    assert sat_o1 == ref_o1, f"CNF/Ref mismatch on copy 1: {sat_o1} != {ref_o1}"
    assert sat_o2 == ref_o2, f"CNF/Ref mismatch on copy 2: {sat_o2} != {ref_o2}"

    # Count matching digest bits
    xor_bits = 0
    first_diff_bit = 256
    for i in range(8):
        diff = ref_o1[i] ^ ref_o2[i]
        for j in range(32):
            if (diff >> j) & 1:
                xor_bits += 1
                if first_diff_bit == 256:
                    first_diff_bit = 32 * i + j

    msg1_bytes = struct.pack("<16I", *w1)[: meta["len1"]]
    msg2_bytes = struct.pack("<16I", *w2)[: meta["len2"]]
    distinct = msg1_bytes != msg2_bytes

    full_hash_match = False
    h1_hex = h2_hex = None
    if (
        not meta["free_cv"]
        and not meta["free_counter"]
        and meta["flags1"] == (CHUNK_START | CHUNK_END | ROOT)
        and meta["flags2"] == (CHUNK_START | CHUNK_END | ROOT)
        and ctr1 == 0
        and ctr2 == 0
    ):
        h1 = blake3(msg1_bytes, rounds=rounds)
        h2 = blake3(msg2_bytes, rounds=rounds)
        h1_hex, h2_hex = h1.hex(), h2.hex()
        full_hash_match = (h1 == h2) and distinct

    return {
        "ok": (first_diff_bit >= meta["trunc_bits"]) and distinct,
        "full_256_collision": (xor_bits == 0) and distinct,
        "full_hash_match": full_hash_match,
        "distinct": distinct,
        "rounds": rounds,
        "trunc_bits": meta["trunc_bits"],
        "matching_prefix_bits": first_diff_bit,
        "diff_bits": xor_bits,
        "len1": meta["len1"],
        "len2": meta["len2"],
        "counter1": ctr1,
        "counter2": ctr2,
        "cv": [f"{x:08x}" for x in cv],
        "msg1_hex": msg1_bytes.hex(),
        "msg2_hex": msg2_bytes.hex(),
        "w1": [f"{x:08x}" for x in w1],
        "w2": [f"{x:08x}" for x in w2],
        "dw": [f"{(a ^ b):08x}" for a, b in zip(w1, w2)],
        "digest1": struct.pack("<8I", *ref_o1).hex(),
        "digest2": struct.pack("<8I", *ref_o2).hex(),
        "full_blake3_h1": h1_hex,
        "full_blake3_h2": h2_hex,
    }


def unit_test(solver_bin: str = "/usr/bin/cadical") -> None:
    """Pin random messages for R=1, 2, 3, solve with CaDiCaL, verify bit-exact match."""
    rng = random.Random(20261205)
    tmp_dir = os.path.join(os.path.dirname(__file__), "cnf")
    os.makedirs(tmp_dir, exist_ok=True)

    for rounds in (1, 2, 3):
        for block_len in (64, 55, 62):
            raw = bytes(rng.getrandbits(8) for _ in range(block_len))
            words = list(struct.unpack("<16I", raw.ljust(64, b"\0")))
            cnf_path = os.path.join(tmp_dir, f"_ut_r{rounds}_len{block_len}.cnf")
            cb, _ = build_single_cnf(rounds=rounds, block_len=block_len, pin_words=words)
            nvars, nclauses = cb.write_dimacs(cnf_path)
            t0 = time.perf_counter()
            res = subprocess.run([solver_bin, cnf_path], capture_output=True, text=True)
            dt = time.perf_counter() - t0
            assert res.returncode == 10, f"Expected SAT (10), got {res.returncode}"
            v = verify_model_against_ref(cnf_path, res.stdout)
            ref_full = blake3(raw, rounds=rounds).hex()
            assert v["ok"] and v["sat_digest"] == ref_full, f"Digest mismatch: {v} vs {ref_full}"
            print(
                f"[PASS] Single CNF R={rounds} len={block_len:2d}: vars={nvars:5d} clauses={nclauses:6d} "
                f"solve={dt*1000:5.1f}ms digest={v['sat_digest'][:16]}..."
            )
            os.remove(cnf_path)

    # Also test Twin-instance collision CNF consistency on 2 pinned random blocks + Lemma L!
    raw1 = bytes(rng.getrandbits(8) for _ in range(62))
    w1 = list(struct.unpack("<16I", raw1.ljust(64, b"\0")))
    w2 = list(w1)
    w2[4], w2[5] = lemma_l_partner_words(w1[4], w1[5], 62, 63)
    cnf_path = os.path.join(tmp_dir, "_ut_twin_r2.cnf")
    cb, _ = build_collision_cnf(
        rounds=2, len1=62, len2=63, trunc_bits=0, lemma_l=True, pin_words1=w1, pin_words2=w2
    )
    nvars, nclauses = cb.write_dimacs(cnf_path, emit_shaman_meta=True)
    t0 = time.perf_counter()
    res = subprocess.run([solver_bin, cnf_path], capture_output=True, text=True)
    dt = time.perf_counter() - t0
    assert res.returncode == 10, f"Twin CNF expected SAT (10), got {res.returncode}"
    v = verify_model_against_ref(cnf_path, res.stdout)
    assert v["ok"], f"Twin CNF verification failed: {v}"
    print(
        f"[PASS] Twin CNF R=2 Lemma-L consistency: vars={nvars:5d} clauses={nclauses:6d} "
        f"solve={dt*1000:5.1f}ms h1={v['digest1'][:16]}... h2={v['digest2'][:16]}..."
    )
    os.remove(cnf_path)


def parse_diff_words(spec: str | None) -> dict[int, int]:
    if not spec:
        return {}
    out: dict[int, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split(":")
        out[int(k)] = int(v, 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="BLAKE3-R DIMACS CNF generator & verifier")
    ap.add_argument("--mode", choices=["verify", "collide", "test"], default="test")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", type=str, default="cnf/blake3.cnf")
    ap.add_argument("--len1", type=int, default=64)
    ap.add_argument("--len2", type=int, default=64)
    ap.add_argument("--flags1", type=int, default=CHUNK_START | CHUNK_END | ROOT)
    ap.add_argument("--flags2", type=int, default=CHUNK_START | CHUNK_END | ROOT)
    ap.add_argument("--counter1", type=int, default=0)
    ap.add_argument("--counter2", type=int, default=0)
    ap.add_argument("--free-counter", action="store_true")
    ap.add_argument("--free-cv", action="store_true")
    ap.add_argument("--trunc-bits", type=int, default=256)
    ap.add_argument("--extra-resid-bits", type=int, default=None, help="Lemma-H mode: 128 free bits + K bits of o[1,3,4,6]")
    ap.add_argument("--lemma-l", action="store_true")
    ap.add_argument("--fact-p", action="store_true")
    ap.add_argument("--pin-c3-advice", action="store_true")
    ap.add_argument("--active-words", type=str, default=None, help="Comma-separated active word indices")
    ap.add_argument("--diff-words", type=str, default=None, help="e.g. 4:0x80000000,5:0x80000000")
    ap.add_argument("--msb-only", action="store_true")
    ap.add_argument("--max-active-words", type=int, default=None)
    ap.add_argument("--max-msg-diff-hw", type=int, default=None)
    ap.add_argument("--trail", type=str, default=None)
    ap.add_argument("--trail-rounds", type=int, default=None)
    ap.add_argument("--trail-only-msg", action="store_true")
    ap.add_argument("--ripple2", action="store_true")
    ap.add_argument("--solver", type=str, default="/usr/bin/cadical")
    ap.add_argument("--verify-output", type=str, default=None, help="Verify solver output file against --out CNF")
    args = ap.parse_args()

    if args.verify_output:
        txt = open(args.verify_output).read()
        res = verify_model_against_ref(args.out, txt)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["ok"] else 1)

    if args.mode == "test":
        unit_test(args.solver)
        return

    if args.mode == "verify":
        cb, _ = build_single_cnf(
            rounds=args.rounds, block_len=args.len1, flags=args.flags1, counter=args.counter1, ripple2=args.ripple2
        )
        nv, nc = cb.write_dimacs(args.out)
        print(f"Wrote single-instance CNF {args.out}: vars={nv}, clauses={nc}")
        return

    active_words = [int(x) for x in args.active_words.split(",") if x.strip()] if args.active_words else None
    fixed_diffs = parse_diff_words(args.diff_words)
    trail = json.load(open(args.trail)) if args.trail else None
    cb, _ = build_collision_cnf(
        rounds=args.rounds,
        len1=args.len1,
        len2=args.len2,
        flags1=args.flags1,
        flags2=args.flags2,
        counter1=args.counter1,
        counter2=args.counter2,
        free_counter=args.free_counter,
        free_cv=args.free_cv,
        trunc_bits=args.trunc_bits,
        extra_resid_bits=args.extra_resid_bits,
        lemma_l=args.lemma_l,
        fact_p=args.fact_p,
        pin_c3_advice=args.pin_c3_advice,
        active_words=active_words,
        fixed_word_diffs=fixed_diffs,
        msb_only=args.msb_only,
        max_active_words=args.max_active_words,
        max_msg_diff_hw=args.max_msg_diff_hw,
        trail=trail,
        trail_rounds=args.trail_rounds,
        trail_only_msg=args.trail_only_msg,
    )
    nv, nc = cb.write_dimacs(args.out, emit_shaman_meta=True)
    print(f"Wrote collision CNF {args.out}: vars={nv}, clauses={nc} (pbs={len(cb.pb_list)-1}, xors={len(cb.xor_cols)}, adders={len(cb.adders)})")


if __name__ == "__main__":
    main()
