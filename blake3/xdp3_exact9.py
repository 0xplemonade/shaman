#!/usr/bin/env python3
"""Exact 9-state (c0, c1) in {0,1,2}^2 xdp3+ transition table, SAT/CNF builder,
and BLAKE3 R=3/R=4 triangle-motif support scanner.

Why exact 9-state matters:
  Tracking only the carry difference dc = c1 - c0 in {-2, -1, 0, +1, +2} is sound
  (0 false negatives) but admits false positives (~3.75% over random 4-bit words)
  because (c0, c1) = (0, 0) cannot produce c0' = 2, whereas (1, 1) and (2, 2) can.
  Encoding the full 9-state carry pair (c0, c1) in {0, 1, 2}^2 (with witness bits
  (x, y, m) in {0, 1}^3) yields 0 FN and 0 FP against exhaustive brute force and
  eliminates 2-step split phantoms on 3-input modular addition.

Pure Python standard library only (zero external SAT/PySAT dependencies).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import blake3_ref as b3ref  # noqa: E402

MASK32 = 0xFFFFFFFF
PERM = b3ref.PERMUTATION

# Column and diagonal G-calls: (a, b, c, d, mx_slot, my_slot)
G_COLS: Tuple[Tuple[int, int, int, int, int, int], ...] = (
    (0, 4, 8, 12, 0, 1),
    (1, 5, 9, 13, 2, 3),
    (2, 6, 10, 14, 4, 5),
    (3, 7, 11, 15, 6, 7),
)
G_DIAGS: Tuple[Tuple[int, int, int, int, int, int], ...] = (
    (0, 5, 10, 15, 8, 9),
    (1, 6, 11, 12, 10, 11),
    (2, 7, 8, 13, 12, 13),
    (3, 4, 9, 14, 14, 15),
)

CarryPair = Tuple[int, int]
TransKey = Tuple[int, int, int, int, int, int]  # (c0, c1, bx, by, bm, bz)


def build_xdp3_exact9_table() -> Tuple[Dict[TransKey, Dict[CarryPair, int]], Dict[TransKey, FrozenSet[CarryPair]]]:
    """Build exact 9-state (c0, c1) in {0, 1, 2}^2 transition counts and adjacency sets.

    For each carry pair (c0, c1) in {0, 1, 2}^2 and XOR-difference nibble
    (bx, by, bm, bz) in {0, 1}^4, enumerates all 8 concrete input triples
    (x, y, m) in {0, 1}^3 where:
        t0 = x + y + m + c0
        t1 = (x ^ bx) + (y ^ by) + (m ^ bm) + c1
        ((t0 ^ t1) & 1) == bz
    and records next carry pair (t0 >> 1, t1 >> 1) in {0, 1, 2}^2.
    """
    counts: Dict[TransKey, Dict[CarryPair, int]] = {}
    adj: Dict[TransKey, FrozenSet[CarryPair]] = {}
    for c0 in (0, 1, 2):
        for c1 in (0, 1, 2):
            for bx in (0, 1):
                for by in (0, 1):
                    for bm in (0, 1):
                        for bz in (0, 1):
                            nxt: Dict[CarryPair, int] = {}
                            for x in (0, 1):
                                xp = x ^ bx
                                s0x = x + c0
                                for y in (0, 1):
                                    yp = y ^ by
                                    s0xy = s0x + y
                                    for m in (0, 1):
                                        t0 = s0xy + m
                                        t1 = xp + yp + (m ^ bm) + c1
                                        if ((t0 ^ t1) & 1) != bz:
                                            continue
                                        k = (t0 >> 1, t1 >> 1)
                                        nxt[k] = nxt.get(k, 0) + 1
                            key = (c0, c1, bx, by, bm, bz)
                            counts[key] = nxt
                            adj[key] = frozenset(nxt.keys())
    return counts, adj


XDP3_TRANS_COUNTS, XDP3_TRANS_SET = build_xdp3_exact9_table()


def exact_xdp2_wt(dx: int, dy: int, dz: int, nbits: int = 32) -> Optional[int]:
    """Exact Lipmaa-Moriai XOR-differential weight for 2-input modular addition."""
    mask = (1 << nbits) - 1
    dx &= mask
    dy &= mask
    dz &= mask
    if (dx ^ dy ^ dz) & 1:
        return None
    wt = 0
    for i in range(nbits - 1):
        a = (dx >> i) & 1
        b = (dy >> i) & 1
        c = (dz >> i) & 1
        if a == b == c:
            if (((dx ^ dy ^ dz) >> (i + 1)) & 1) != a:
                return None
        else:
            wt += 1
    return wt


def exact_xdp3_count(dx: int, dy: int, dm: int, dz: int, nbits: int = 32) -> int:
    """Exact number of input triples (x, y, m) in [0, 2^nbits)^3 realizing (dx, dy, dm) -> dz."""
    mask = (1 << nbits) - 1
    dx &= mask
    dy &= mask
    dm &= mask
    dz &= mask
    states: Dict[CarryPair, int] = {(0, 0): 1}
    for i in range(nbits):
        bx = (dx >> i) & 1
        by = (dy >> i) & 1
        bm = (dm >> i) & 1
        bz = (dz >> i) & 1
        nxt: Dict[CarryPair, int] = {}
        for (c0, c1), cnt in states.items():
            for st_next, mult in XDP3_TRANS_COUNTS[(c0, c1, bx, by, bm, bz)].items():
                nxt[st_next] = nxt.get(st_next, 0) + cnt * mult
        if not nxt:
            return 0
        states = nxt
    return sum(states.values())


def exact_xdp3_log2(dx: int, dy: int, dm: int, dz: int, nbits: int = 32) -> Optional[float]:
    """Exact -log2(xdp3+(dx, dy, dm -> dz)) over `nbits`, or None if impossible."""
    tot = exact_xdp3_count(dx, dy, dm, dz, nbits=nbits)
    return (3 * nbits - math.log2(tot)) if tot else None


def exact_xdp3_feasible(dx: int, dy: int, dm: int, dz: int, nbits: int = 32) -> bool:
    """Boolean feasibility check using the precomputed exact 9-state transition table."""
    mask = (1 << nbits) - 1
    dx &= mask
    dy &= mask
    dm &= mask
    dz &= mask
    states: Set[CarryPair] = {(0, 0)}
    for i in range(nbits):
        bx = (dx >> i) & 1
        by = (dy >> i) & 1
        bm = (dm >> i) & 1
        bz = (dz >> i) & 1
        nxt: Set[CarryPair] = set()
        for c0, c1 in states:
            nxt.update(XDP3_TRANS_SET[(c0, c1, bx, by, bm, bz)])
        if not nxt:
            return False
        states = nxt
    return True


def naive_dc_xdp3_feasible(dx: int, dy: int, dm: int, dz: int, nbits: int = 32) -> bool:
    """Naive carry-difference dc = c1 - c0 in {-2..+2} feasibility (sound, ~3.75% FP)."""
    mask = (1 << nbits) - 1
    dx &= mask
    dy &= mask
    dm &= mask
    dz &= mask
    dcs: Set[int] = {0}
    for i in range(nbits):
        bx = (dx >> i) & 1
        by = (dy >> i) & 1
        bm = (dm >> i) & 1
        bz = (dz >> i) & 1
        sxs = (-1, 1) if bx else (0,)
        sys_ = (-1, 1) if by else (0,)
        sms = (-1, 1) if bm else (0,)
        szs = (-1, 1) if bz else (0,)
        ndcs: Set[int] = set()
        for dc in dcs:
            for sx in sxs:
                for sy in sys_:
                    for sm in sms:
                        rhs = sx + sy + sm + dc
                        for sz in szs:
                            num = rhs - sz
                            if (num & 1) == 0 and -2 <= (num >> 1) <= 2:
                                ndcs.add(num >> 1)
        if not ndcs:
            return False
        dcs = ndcs
    return True


def brute_xdp3_count(dx: int, dy: int, dm: int, dz: int, nbits: int) -> int:
    """Exhaustive brute-force counter for small `nbits` (verification only)."""
    mask = (1 << nbits) - 1
    dx &= mask
    dy &= mask
    dm &= mask
    dz &= mask
    size = 1 << nbits
    cnt = 0
    for x in range(size):
        xp = x ^ dx
        for y in range(size):
            yp = y ^ dy
            for m in range(size):
                s0 = (x + y + m) & mask
                s1 = (xp + yp + (m ^ dm)) & mask
                if (s0 ^ s1) == dz:
                    cnt += 1
    return cnt


def transition_table_summary() -> Dict[str, object]:
    """Return compact structural summary of the 9-state xdp3+ transition table."""
    total_keys = len(XDP3_TRANS_SET)
    nonempty = sum(1 for v in XDP3_TRANS_SET.values() if v)
    edges = sum(len(v) for v in XDP3_TRANS_SET.values())
    witness_sum = sum(sum(d.values()) for d in XDP3_TRANS_COUNTS.values())
    # Example gap where naive dc={-2..+2} fails relative to exact (c0, c1):
    # From (0, 0) with (0, 0, 0, 0), c0'=2 is unreachable.
    assert (2, 2) not in XDP3_TRANS_SET[(0, 0, 0, 0, 0, 0)]
    assert (2, 2) in XDP3_TRANS_SET[(2, 2, 0, 0, 0, 0)]
    return {
        "states": 9,
        "keys": total_keys,
        "nonempty_keys": nonempty,
        "edges": edges,
        "witness_tuples": witness_sum,
    }


def check_dc_vs_exact9(samples: int = 2000, nbits: int = 4, seed: int = 4269) -> Dict[str, object]:
    """Compare exact 9-state vs naive dc in {-2..+2} over random `nbits` samples."""
    rng = random.Random(seed)
    hi = 1 << nbits
    fn = fp = 0
    first_fp: Optional[Tuple[int, int, int, int]] = None
    for _ in range(samples):
        dx = rng.randrange(hi)
        dy = rng.randrange(hi)
        dm = rng.randrange(hi)
        dz = rng.randrange(hi)
        f_ex = exact_xdp3_feasible(dx, dy, dm, dz, nbits=nbits)
        f_dc = naive_dc_xdp3_feasible(dx, dy, dm, dz, nbits=nbits)
        if f_ex and not f_dc:
            fn += 1
        elif not f_ex and f_dc:
            fp += 1
            if first_fp is None:
                first_fp = (dx, dy, dm, dz)
    return {
        "samples": samples,
        "nbits": nbits,
        "seed": seed,
        "dc_fn": fn,
        "dc_fp": fp,
        "dc_fp_rate": fp / samples if samples else 0.0,
        "first_fp": first_fp,
    }


# ---------------------------------------------------------------------------
# Pure-Python DIMACS CNF container with Sinz sequential counters
# ---------------------------------------------------------------------------
class Exact9CNF:
    """Minimal DIMACS CNF container (zero external dependencies)."""

    def __init__(self) -> None:
        self.nvars: int = 0
        self.clauses: List[List[int]] = []

    def nv(self) -> int:
        self.nvars += 1
        return self.nvars

    def append(self, clause: Sequence[int]) -> None:
        self.clauses.append(list(clause))

    def extend(self, clauses: Sequence[Sequence[int]]) -> None:
        for cl in clauses:
            self.clauses.append(list(cl))

    def add_at_most_k(self, lits: Sequence[int], bound: int) -> None:
        """Sinz sequential counter encoding sum(lits) <= bound."""
        xs = list(lits)
        n = len(xs)
        if bound >= n:
            return
        if bound < 0:
            self.append([])
            return
        if bound == 0:
            for x in xs:
                self.append([-x])
            return
        # s[i][j] for i in 0..n-2, j in 0..bound-1: at least j+1 of xs[0..i] are True
        s = [[self.nv() for _ in range(bound)] for _ in range(n - 1)]
        self.append([-xs[0], s[0][0]])
        for j in range(1, bound):
            self.append([-s[0][j]])
        for i in range(1, n - 1):
            self.append([-xs[i], s[i][0]])
            self.append([-s[i - 1][0], s[i][0]])
            for j in range(1, bound):
                self.append([-xs[i], -s[i - 1][j - 1], s[i][j]])
                self.append([-s[i - 1][j], s[i][j]])
            self.append([-xs[i], -s[i - 1][bound - 1]])
        self.append([-xs[n - 1], -s[n - 2][bound - 1]])

    def add_at_least_k(self, lits: Sequence[int], bound: int) -> None:
        """Encode sum(lits) >= bound via sum(-lits) <= len(lits) - bound."""
        xs = list(lits)
        if bound <= 0:
            return
        if bound > len(xs):
            self.append([])
            return
        self.add_at_most_k([-x for x in xs], len(xs) - bound)

    def write_dimacs(self, path: str | Path, comments: Sequence[str] = ()) -> Tuple[int, int]:
        out = Path(path)
        with out.open("w", encoding="ascii") as fh:
            for c in comments:
                fh.write(f"c {c}\n")
            fh.write(f"p cnf {self.nvars} {len(self.clauses)}\n")
            for cl in self.clauses:
                fh.write(" ".join(map(str, cl)) + " 0\n")
        return self.nvars, len(self.clauses)


class Exact9StateXdp3Builder:
    """Witness-backed exact 9-state (c0, c1) in {0, 1, 2}^2 xdp3+ SAT/CNF builder.

    Every satisfying assignment has strictly 0 invalid 2-input or 3-input modular
    addition transitions under exact_xdp2_wt, exact_xdp3_log2, and XDP3_TRANS_SET.
    """

    def __init__(
        self,
        rounds: int,
        free_cv: bool = False,
        fold256: bool = True,
        hw_min: int = 1,
        hw_max: int = 4,
        fixed_support: Optional[Sequence[int]] = None,
        free_r0: bool = False,
        obj_from_hr: int = 0,
        require_nonzero_dcv: bool = False,
        nbits: int = 32,
    ) -> None:
        self.rounds = rounds
        self.free_cv = free_cv
        self.fold256 = fold256
        self.hw_min = hw_min
        self.hw_max = hw_max
        self.fixed_support = set(fixed_support) if fixed_support is not None else None
        self.free_r0 = free_r0
        self.obj_from_hr = obj_from_hr
        self.require_nonzero_dcv = require_nonzero_dcv
        self.nbits = nbits

        self.cnf = Exact9CNF()
        self.wt_lits_obj: List[int] = []
        self.m_words: List[List[int]] = []
        self.cv_words: List[List[int]] = []
        self.add_records: List[Dict[str, object]] = []
        self.ms = b3ref.round_msg_indices(rounds)
        self._build()

    @property
    def nvars(self) -> int:
        return self.cnf.nvars

    def nv(self) -> int:
        return self.cnf.nv()

    def new_word(self) -> List[int]:
        return [self.nv() for _ in range(32)]

    def fix_zero(self, w: Sequence[int]) -> None:
        for v in w:
            self.cnf.append([-v])

    def xor2_bit(self, a: int, b: int, c: int) -> None:
        self.cnf.extend(([-a, -b, -c], [-a, b, c], [a, -b, c], [a, b, -c]))

    def eq3_var(self, a: int, b: int, c: int) -> int:
        e = self.nv()
        self.cnf.extend(([-e, -a, b], [-e, a, -b], [-e, -a, c], [-e, a, -c]))
        self.cnf.extend(([a, b, c, e], [-a, -b, -c, e]))
        return e

    def add_exact_modadd2(self, dx: Sequence[int], dy: Sequence[int], dz: Sequence[int], hr: int) -> None:
        self.cnf.extend((
            [-dx[0], -dy[0], -dz[0]],
            [-dx[0], dy[0], dz[0]],
            [dx[0], -dy[0], dz[0]],
            [dx[0], dy[0], -dz[0]],
        ))
        eqs = [self.eq3_var(dx[i], dy[i], dz[i]) for i in range(self.nbits - 1)]
        for i in range(1, self.nbits):
            ant = -eqs[i - 1]
            ref = dx[i - 1]
            a, b, c = dx[i], dy[i], dz[i]
            for pa in (0, 1):
                for pb in (0, 1):
                    for pc in (0, 1):
                        for pr in (0, 1):
                            if (pa ^ pb ^ pc) != pr:
                                self.cnf.append([
                                    ant,
                                    -a if pa else a,
                                    -b if pb else b,
                                    -c if pc else c,
                                    -ref if pr else ref,
                                ])
        if hr >= self.obj_from_hr and not (self.free_r0 and hr < 2):
            self.wt_lits_obj.extend(-e for e in eqs)
        self.add_records.append({"kind": "add2", "hr": hr, "dx": list(dx), "dy": list(dy), "dz": list(dz)})

    def _encode_sum3(
        self,
        a: int,
        b: int,
        m_: int,
        c_prev: Optional[Tuple[int, int]],
        c_next: Optional[Tuple[int, int]],
        z_out: int,
    ) -> None:
        if c_prev is None:
            for va in (0, 1):
                for vb in (0, 1):
                    for vm in (0, 1):
                        t = va + vb + vm
                        zv, cv = t & 1, t >> 1
                        ant = [-a if va else a, -b if vb else b, -m_ if vm else m_]
                        self.cnf.append(ant + [z_out if zv else -z_out])
                        if c_next is not None:
                            self.cnf.append(ant + [c_next[0] if (cv & 1) else -c_next[0]])
                            self.cnf.append(ant + [c_next[1] if (cv & 2) else -c_next[1]])
        else:
            ca, cb = c_prev
            for va in (0, 1):
                for vb in (0, 1):
                    for vm in (0, 1):
                        for vc in (0, 1, 2):
                            t = va + vb + vm + vc
                            zv, cv = t & 1, t >> 1
                            ant = [
                                -a if va else a,
                                -b if vb else b,
                                -m_ if vm else m_,
                                -ca if (vc & 1) else ca,
                                -cb if (vc & 2) else cb,
                            ]
                            self.cnf.append(ant + [z_out if zv else -z_out])
                            if c_next is not None:
                                self.cnf.append(ant + [c_next[0] if (cv & 1) else -c_next[0]])
                                self.cnf.append(ant + [c_next[1] if (cv & 2) else -c_next[1]])
            # Explicitly forbid invalid carry encoding 3 (1, 1)
            self.cnf.append([-ca, -cb])

    def add_exact_modadd3(
        self,
        dx: Sequence[int],
        dy: Sequence[int],
        dm: Sequence[int],
        dz: Sequence[int],
        hr: int,
    ) -> None:
        c0_prev: Optional[Tuple[int, int]] = None
        c1_prev: Optional[Tuple[int, int]] = None
        w_lits: List[int] = []
        for i in range(self.nbits):
            bx, by, bm, bz = dx[i], dy[i], dm[i], dz[i]
            x, y, m_ = self.nv(), self.nv(), self.nv()
            xp, yp, mp = self.nv(), self.nv(), self.nv()
            self.xor2_bit(x, bx, xp)
            self.xor2_bit(y, by, yp)
            self.xor2_bit(m_, bm, mp)
            z0, z1 = self.nv(), self.nv()
            self.xor2_bit(z0, z1, bz)
            c0_next = (self.nv(), self.nv()) if i < self.nbits - 1 else None
            c1_next = (self.nv(), self.nv()) if i < self.nbits - 1 else None
            self._encode_sum3(x, y, m_, c0_prev, c0_next, z0)
            self._encode_sum3(xp, yp, mp, c1_prev, c1_next, z1)
            if i < self.nbits - 1 and hr >= self.obj_from_hr and not (self.free_r0 and hr < 2):
                w = self.nv()
                if c0_prev is not None and c1_prev is not None:
                    ea, eb = self.nv(), self.nv()
                    self.xor2_bit(c0_prev[0], c1_prev[0], ea)
                    self.xor2_bit(c0_prev[1], c1_prev[1], eb)
                    self.cnf.extend(([-ea, w], [-eb, w]))
                self.cnf.extend(([-bx, -by, w], [-bx, -bm, w], [-by, -bm, w]))
                w_lits.append(w)
            c0_prev, c1_prev = c0_next, c1_next
        self.wt_lits_obj.extend(w_lits)
        self.add_records.append({
            "kind": "add3",
            "hr": hr,
            "dx": list(dx),
            "dy": list(dy),
            "dm": list(dm),
            "dz": list(dz),
        })

    def _build(self) -> None:
        self.m_words = [self.new_word() for _ in range(16)]
        m_act: List[int] = []
        for i in range(16):
            if self.fixed_support is not None and i not in self.fixed_support:
                self.fix_zero(self.m_words[i])
                continue
            a = self.nv()
            for bit in self.m_words[i]:
                self.cnf.append([-bit, a])
            self.cnf.append([-a] + self.m_words[i])
            if self.fixed_support is not None:
                self.cnf.append([a])
            m_act.append(a)
        if self.fixed_support is None:
            self.cnf.add_at_least_k(m_act, self.hw_min)
            self.cnf.add_at_most_k(m_act, self.hw_max)

        self.cv_words = [self.new_word() for _ in range(8)]
        s = list(self.cv_words) + [self.new_word() for _ in range(8)]
        if not self.free_cv:
            for i in range(8):
                self.fix_zero(s[i])
        elif self.require_nonzero_dcv:
            self.cnf.append([v for w in self.cv_words for v in w])
        for i in range(8, 16):
            self.fix_zero(s[i])

        for r in range(self.rounds):
            for grp_idx, grp in enumerate((G_COLS, G_DIAGS)):
                hr = 2 * r + grp_idx
                for a, b, c, d, ix, iy in grp:
                    mx = self.m_words[self.ms[r][ix]]
                    my = self.m_words[self.ms[r][iy]]

                    a1 = self.new_word()
                    self.add_exact_modadd3(s[a], s[b], mx, a1, hr)
                    d_x1 = [self.nv() for _ in range(32)]
                    for k in range(32):
                        self.xor2_bit(s[d][k], a1[k], d_x1[k])
                    d1 = d_x1[16:] + d_x1[:16]

                    c1 = self.new_word()
                    self.add_exact_modadd2(s[c], d1, c1, hr)
                    b_x1 = [self.nv() for _ in range(32)]
                    for k in range(32):
                        self.xor2_bit(s[b][k], c1[k], b_x1[k])
                    b1 = b_x1[12:] + b_x1[:12]

                    a2 = self.new_word()
                    self.add_exact_modadd3(a1, b1, my, a2, hr)
                    d_x2 = [self.nv() for _ in range(32)]
                    for k in range(32):
                        self.xor2_bit(d1[k], a2[k], d_x2[k])
                    d2 = d_x2[8:] + d_x2[:8]

                    c2 = self.new_word()
                    self.add_exact_modadd2(c1, d2, c2, hr)
                    b_x2 = [self.nv() for _ in range(32)]
                    for k in range(32):
                        self.xor2_bit(b1[k], c2[k], b_x2[k])
                    b2 = b_x2[7:] + b_x2[:7]

                    s[a], s[b], s[c], s[d] = a2, b2, c2, d2

        if self.fold256:
            for i in range(8):
                for k in range(32):
                    self.cnf.extend(([-s[i][k], s[i + 8][k]], [s[i][k], -s[i + 8][k]]))
        else:
            for i in range(16):
                self.fix_zero(s[i])

    def write_cnf(self, path: str | Path, weight_cap: Optional[int] = None) -> Tuple[int, int]:
        """Write DIMACS CNF (optionally adding Sinz sum(wt_lits_obj) <= weight_cap)."""
        if weight_cap is None:
            return self.cnf.write_dimacs(path, comments=(f"xdp3_exact9 rounds={self.rounds}",))
        # Copy-free cap append onto a temporary clause list so builder stays reusable
        tmp = Exact9CNF()
        tmp.nvars = self.cnf.nvars
        tmp.clauses = list(self.cnf.clauses)
        tmp.add_at_most_k(self.wt_lits_obj, weight_cap)
        return tmp.write_dimacs(path, comments=(f"xdp3_exact9 rounds={self.rounds} cap={weight_cap}",))

    def verify_model(self, model_lits: Sequence[int]) -> Dict[str, object]:
        """Verify a DIMACS literal assignment against every exact 2-in/3-in adder."""
        pos = {lit for lit in model_lits if lit > 0}

        def dw(w: Sequence[int]) -> int:
            return sum((1 << k) for k, v in enumerate(w) if v in pos)

        dm = [dw(w) for w in self.m_words]
        dcv = [dw(w) for w in self.cv_words]
        tot = r1p = hr3 = 0.0
        by_hr = [0.0] * (2 * self.rounds)
        bad = act = 0
        for rec in self.add_records:
            hr = int(rec["hr"])  # type: ignore[arg-type]
            if rec["kind"] == "add2":
                dx = dw(rec["dx"])  # type: ignore[arg-type]
                dy = dw(rec["dy"])  # type: ignore[arg-type]
                dz = dw(rec["dz"])  # type: ignore[arg-type]
                if dx or dy or dz:
                    act += 1
                w = exact_xdp2_wt(dx, dy, dz, nbits=self.nbits)
            else:
                dx = dw(rec["dx"])  # type: ignore[arg-type]
                dy = dw(rec["dy"])  # type: ignore[arg-type]
                dm_ = dw(rec["dm"])  # type: ignore[arg-type]
                dz = dw(rec["dz"])  # type: ignore[arg-type]
                if dx or dy or dm_ or dz:
                    act += 1
                w = exact_xdp3_log2(dx, dy, dm_, dz, nbits=self.nbits)
            if w is None:
                bad += 1
            else:
                tot += w
                by_hr[hr] += w
                if hr >= 2:
                    r1p += w
                if hr >= 3:
                    hr3 += w
        if bad != 0:
            raise AssertionError(f"Exact 9-state invariant violated: bad_adds={bad}")
        return {
            "rounds": self.rounds,
            "free_cv": self.free_cv,
            "fold256": self.fold256,
            "support": [i for i in range(16) if dm[i]],
            "dm": {str(i): f"0x{dm[i]:08x}" for i in range(16) if dm[i]},
            "dcv": {str(i): f"0x{dcv[i]:08x}" for i in range(8) if dcv[i]},
            "exact_ok": True,
            "bad_adds": 0,
            "exact_wt_total": round(tot, 3),
            "exact_wt_r1p": round(r1p, 3),
            "exact_wt_hr3": round(hr3, 3),
            "exact_wt_by_hr": [round(x, 2) for x in by_hr],
            "act_add": act,
        }


# ---------------------------------------------------------------------------
# Triangle-motif & looser <=3 G-call support scanner (R=3, R=4, ...)
# ---------------------------------------------------------------------------
def _apply_perm(sup: Sequence[int], steps: int) -> List[int]:
    cur = list(range(16))
    for _ in range(steps):
        cur = [cur[i] for i in PERM]
    return sorted(cur[i] for i in sup)


def _round_g_activity(
    ms: Sequence[Sequence[int]], sup: Set[int], r: int
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    cols = [
        (gi, ms[r][ix], ms[r][iy])
        for gi, (_, _, _, _, ix, iy) in enumerate(G_COLS)
        if ms[r][ix] in sup or ms[r][iy] in sup
    ]
    diags = [
        (gi, ms[r][ix], ms[r][iy])
        for gi, (_, _, _, _, ix, iy) in enumerate(G_DIAGS)
        if ms[r][ix] in sup or ms[r][iy] in sup
    ]
    return cols, diags


def scan_triangle_motifs(rounds: int = 3) -> List[Dict[str, object]]:
    """Enumerate all C(16, 4) = 1,820 4-word supports matching the final-round triangle motif.

    In final round `rounds - 1`:
      - Exactly 2 active column G-calls: one pair (both mx and my active) and one single (mx only).
      - Exactly 1 active diagonal G-call: single (mx only).
    Ranked with 3-way state-word triangles first, then fewest active diagonal calls in r_last - 1,
    fewest active G-calls in rounds 1..rounds-1, and fewest total active G-calls.
    """
    if rounds < 2:
        raise ValueError("rounds must be >= 2")
    ms = b3ref.round_msg_indices(rounds)
    r_last = rounds - 1
    r_prev = r_last - 1
    col_state = [set(g[:4]) for g in G_COLS]
    diag_state = [set(g[:4]) for g in G_DIAGS]
    ref_shift1 = _apply_perm((2, 3, 11, 13), 1)

    matches: List[Dict[str, object]] = []
    for sup in itertools.combinations(range(16), 4):
        s = set(sup)
        c_act = [
            (gi, ms[r_last][ix] in s, ms[r_last][iy] in s)
            for gi, (_, _, _, _, ix, iy) in enumerate(G_COLS)
            if ms[r_last][ix] in s or ms[r_last][iy] in s
        ]
        d_act = [
            (gi, ms[r_last][ix] in s, ms[r_last][iy] in s)
            for gi, (_, _, _, _, ix, iy) in enumerate(G_DIAGS)
            if ms[r_last][ix] in s or ms[r_last][iy] in s
        ]
        if len(c_act) != 2 or len(d_act) != 1:
            continue
        c_pair = [x[0] for x in c_act if x[1] and x[2]]
        c_sng = [x[0] for x in c_act if x[1] and not x[2]]
        d_sng = [x[0] for x in d_act if x[1] and not x[2]]
        if len(c_pair) != 1 or len(c_sng) != 1 or len(d_sng) != 1:
            continue
        p_c, p_d = _round_g_activity(ms, s, r_prev)
        r0_c, r0_d = _round_g_activity(ms, s, 0)
        shares_pair = bool(diag_state[d_sng[0]] & col_state[c_pair[0]])
        shares_sng = bool(diag_state[d_sng[0]] & col_state[c_sng[0]])
        tot_g = sum(len(a) + len(b) for r in range(rounds) for a, b in (_round_g_activity(ms, s, r),))
        r1p_g = sum(len(a) + len(b) for r in range(1, rounds) for a, b in (_round_g_activity(ms, s, r),))
        sup_list = list(sup)
        matches.append({
            "sup": sup_list,
            "c_pair": c_pair[0],
            "c_sng": c_sng[0],
            "d_sng": d_sng[0],
            "shares_pair": shares_pair,
            "shares_sng": shares_sng,
            "r_prev_cg": len(p_c),
            "r_prev_dg": len(p_d),
            "r0_cg": len(r0_c),
            "r0_dg": len(r0_d),
            "r1p_g": r1p_g,
            "tot_g": tot_g,
            "is_refc2": sup_list == [2, 3, 11, 13],
            "is_alt": sup_list == [4, 7, 10, 12],
            "is_perm1_refc2": sup_list == ref_shift1,
        })
    matches.sort(
        key=lambda d: (
            -(bool(d["shares_pair"]) and bool(d["shares_sng"])),
            d["r1p_g"],
            d["tot_g"],
            d["r_prev_dg"],
            d["sup"],
        )
    )
    return matches


def scan_looser_supports(rounds: int = 4, max_g_per_round: int = 3) -> List[Dict[str, object]]:
    """Scan all C(16, 4) supports with <= max_g_per_round active G-calls in both r_last-1 and r_last.

    In R=4 this surfaces ultra-tight candidates such as [3, 7, 10, 14] (last=(2, 0), prev=(3, 0),
    r1p_g=8, tot_g=12) alongside the strict triangle-motif families.
    """
    if rounds < 2:
        raise ValueError("rounds must be >= 2")
    ms = b3ref.round_msg_indices(rounds)
    r_last = rounds - 1
    r_prev = r_last - 1
    out: List[Dict[str, object]] = []
    for sup in itertools.combinations(range(16), 4):
        s = set(sup)
        c_l, d_l = _round_g_activity(ms, s, r_last)
        c_p, d_p = _round_g_activity(ms, s, r_prev)
        if len(c_l) + len(d_l) <= max_g_per_round and len(c_p) + len(d_p) <= max_g_per_round:
            tot_g = sum(len(a) + len(b) for r in range(rounds) for a, b in (_round_g_activity(ms, s, r),))
            r1p_g = sum(len(a) + len(b) for r in range(1, rounds) for a, b in (_round_g_activity(ms, s, r),))
            sup_list = list(sup)
            out.append({
                "sup": sup_list,
                "last_gd": (len(c_l), len(d_l)),
                "prev_gd": (len(c_p), len(d_p)),
                "r1p_g": r1p_g,
                "tot_g": tot_g,
                "is_refc2": sup_list == [2, 3, 11, 13],
                "is_alt": sup_list == [4, 7, 10, 12],
            })
    out.sort(
        key=lambda d: (
            d["last_gd"][0] + d["last_gd"][1],  # type: ignore[index]
            d["last_gd"][1],  # type: ignore[index]
            d["prev_gd"][0] + d["prev_gd"][1],  # type: ignore[index]
            d["prev_gd"][1],  # type: ignore[index]
            d["r1p_g"],
            d["tot_g"],
            d["sup"],
        )
    )
    return out


def self_test() -> Dict[str, object]:
    tbl = transition_table_summary()
    dc_cmp = check_dc_vs_exact9(samples=2000, nbits=4, seed=4269)
    if dc_cmp["dc_fn"] != 0:
        raise AssertionError(f"Expected 0 FN for naive dc, got {dc_cmp['dc_fn']}")
    # Spot-check exact 9-state against brute force over 2-bit exhaustively (4^4 = 256)
    for dx in range(4):
        for dy in range(4):
            for dm in range(4):
                for dz in range(4):
                    assert exact_xdp3_count(dx, dy, dm, dz, 2) == brute_xdp3_count(dx, dy, dm, dz, 2)
    tri3 = scan_triangle_motifs(3)
    tri4 = scan_triangle_motifs(4)
    loose4 = scan_looser_supports(4)
    top3 = [m["sup"] for m in tri3[:3]]
    top4 = [m["sup"] for m in tri4[:3]]
    assert [2, 3, 6, 13] in top3 and [2, 6, 7, 13] in top3 and [3, 4, 10, 11] in top3
    assert [3, 4, 10, 14] in top4 and [3, 4, 13, 14] in top4 and [5, 7, 10, 12] in top4
    assert any(m["sup"] == [3, 7, 10, 14] for m in loose4)
    return {
        "table": tbl,
        "dc_vs_exact9": dc_cmp,
        "r3_triangle_matches": len(tri3),
        "r3_top3": top3,
        "r4_triangle_matches": len(tri4),
        "r4_top3": top4,
        "r4_looser_matches": len(loose4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact 9-state xdp3+ transition table, CNF builder & motif scanner.")
    ap.add_argument("--selftest", action="store_true", help="Run exactness and motif self-tests")
    ap.add_argument("--scan", action="store_true", help="Print triangle-motif and looser support scan")
    ap.add_argument("--rounds", type=int, default=3, help="Number of BLAKE3 rounds for --scan (default: 3)")
    ap.add_argument("--top", type=int, default=10, help="Number of top candidates to display (default: 10)")
    args = ap.parse_args()

    if args.selftest:
        print(json.dumps(self_test(), indent=2))
        return 0
    if args.scan:
        tri = scan_triangle_motifs(args.rounds)
        loose = scan_looser_supports(args.rounds)
        print(f"R={args.rounds} triangle-motif matches: {len(tri)} (showing top {args.top})")
        for m in tri[: args.top]:
            print(" ", m)
        print(f"R={args.rounds} looser <=3 G-call matches: {len(loose)} (showing top {args.top})")
        for m in loose[: args.top]:
            print(" ", m)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
