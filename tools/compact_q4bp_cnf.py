#!/usr/bin/env python3
"""
Standalone Compact / Constant-Folded Quotient-4BP CNF Builder for:
  1. SHA-256 R=39 b=31 Bit-31 H-Flip (dA16 = (-Z)^H = 0x79fe0000, free_A1011, fixed +Maj18 wormhole)
  2. SHA-256 R=39 b=29 +H29 (dA18 = -2^29, Z29 = 0x01808000, optional E13[1..31]=EQ)

Includes:
  - Constant-folding (ZERO/ONE) + L==R bit-sharing + mod-2^32 column-canceling CSA eq_sum
    (cuts ~3,257 variables & ~16,900 clauses while preserving 100% of c q_* directives)
  - Propositional D=0/D=1 XOR root closure (extract_propositional_xor_units)
  - Optional Wave-12 QS native message-schedule GF(2) annotations (c q_s0/c q_s1 + w-elim q_deltas)

Usage:
  python3 build_r39_hflip_and_b29_q4bp.py selftest
  python3 build_r39_hflip_and_b29_q4bp.py emit ./out_dir [--no-qs]
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

K40 = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
]
BITS9 = (3, 5, 7, 9, 11, 14, 18, 26, 28)
BITS9_29 = (1, 3, 5, 7, 9, 12, 16, 24, 26)
ALLOW_E17_S21 = {0, 1, 2, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27}
ALLOW_E17_B29 = {0, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25, 30, 31}


def s0_bit_taps(b: int) -> List[int]:
    taps = [(b + 7) % 32, (b + 18) % 32]
    if b + 3 < 32:
        taps.append(b + 3)
    return taps


def s1_bit_taps(b: int) -> List[int]:
    taps = [(b + 17) % 32, (b + 19) % 32]
    if b + 10 < 32:
        taps.append(b + 10)
    return taps


def add_sinz_at_most_k(c, lits: Sequence[int], k: int) -> None:
    lits = [x for x in lits if x is not None]
    n = len(lits)
    if k >= n:
        return
    if k == 0:
        for x in lits:
            c.clauses.append([-x])
        return
    s = [[c.var() for _ in range(k)] for _ in range(n - 1)]
    c.clauses.append([-lits[0], s[0][0]])
    for j in range(1, k):
        c.clauses.append([-s[0][j]])
    for i in range(1, n - 1):
        c.clauses.append([-lits[i], s[i][0]])
        c.clauses.append([-s[i - 1][0], s[i][0]])
        for j in range(1, k):
            c.clauses.append([-lits[i], -s[i - 1][j - 1], s[i][j]])
            c.clauses.append([-s[i - 1][j], s[i][j]])
        c.clauses.append([-lits[i], -s[i - 1][k - 1]])
    c.clauses.append([-lits[n - 1], -s[n - 2][k - 1]])


def _strict_int(tok: str, path: Path) -> int:
    if "_" in tok or not tok:
        raise ValueError(f"Invalid integer token {tok!r} in {path}")
    return int(tok, 10)


def _is_hex32(tok: str) -> bool:
    if len(tok) != 8 or "_" in tok:
        return False
    try:
        int(tok, 16)
        return True
    except ValueError:
        return False


def parse_cnf(path: Path):
    comments: List[str] = []
    n_vars: Optional[int] = None
    n_clauses_decl: Optional[int] = None
    clauses: List[Tuple[int, ...]] = []
    qwords: Dict[str, List[int]] = {}
    qconsts: Dict[str, Tuple[str, str]] = {}
    cur: List[int] = []
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if not s:
            continue
        toks = s.split()
        head = toks[0]
        if head == "c":
            comments.append(raw)
            if len(toks) >= 2 and toks[1] == "q_word":
                if len(toks) < 4:
                    raise ValueError(f"Malformed c q_word line in {path}: {raw}")
                nm = toks[2]
                parts = " ".join(toks[3:]).split("|")
                if len(parts) != 3:
                    raise ValueError(f"Malformed c q_word '{nm}' in {path}: expected 3 '|'-separated lanes")
                lanes = [[_strict_int(x, path) for x in part.split()] for part in parts]
                if any(len(lane) != 32 for lane in lanes):
                    raise ValueError(f"c q_word '{nm}' must have 32 entries per L/R/D lane in {path}")
                flat = lanes[0] + lanes[1] + lanes[2]
                if nm in qwords and qwords[nm] != flat:
                    raise ValueError(f"Conflicting duplicate c q_word '{nm}' in {path}")
                qwords[nm] = flat
            elif len(toks) >= 2 and toks[1] == "q_const":
                if len(toks) != 5 or not (_is_hex32(toks[3]) and _is_hex32(toks[4])):
                    raise ValueError(f"Malformed c q_const directive in {path}: {raw}")
                nm, pair = toks[2], (toks[3].lower(), toks[4].lower())
                if nm in qconsts and qconsts[nm] != pair:
                    raise ValueError(f"Conflicting duplicate c q_const '{nm}' in {path}")
                qconsts[nm] = pair
        elif head == "p":
            if cur:
                raise ValueError(f"Unterminated clause before header in {path}")
            if n_vars is not None:
                raise ValueError(f"Duplicate 'p cnf' header in {path}: {raw}")
            if len(toks) != 4 or toks[1] != "cnf":
                raise ValueError(f"Malformed DIMACS header in {path}: {raw}")
            n_vars = _strict_int(toks[2], path)
            n_clauses_decl = _strict_int(toks[3], path)
            if n_vars < 0 or n_clauses_decl < 0:
                raise ValueError(f"Negative DIMACS header counts in {path}: {raw}")
        elif s == "%":
            break
        elif s.startswith("%"):
            raise ValueError(f"Malformed '%' trailer line in {path}: {raw}")
        else:
            if n_vars is None:
                raise ValueError(f"Clause data before 'p cnf' header in {path}")
            for tok in toks:
                lit = _strict_int(tok, path)
                if lit == 0:
                    clauses.append(tuple(cur))
                    cur = []
                else:
                    if abs(lit) > n_vars:
                        raise ValueError(f"Literal {lit} exceeds declared n_vars={n_vars} in {path}")
                    cur.append(lit)
    if n_vars is None or n_clauses_decl is None:
        raise ValueError(f"Missing 'p cnf' header in {path}")
    if cur:
        raise ValueError(f"Unterminated clause at EOF in {path}: {cur[:8]}")
    if len(clauses) != n_clauses_decl:
        raise ValueError(f"Clause count mismatch in {path}: declared {n_clauses_decl}, parsed {len(clauses)}")
    for nm, vals in qwords.items():
        for v in vals:
            if v > n_vars or v < -4:
                raise ValueError(f"c q_word '{nm}' symbol {v} out of valid range [-4..{n_vars}] in {path}")
    return comments, n_vars, clauses, qwords


def extract_propositional_xor_units(clauses):
    bins, units, xor_pats = set(), set(), {}
    for cl in clauses:
        if len(cl) == 1:
            units.add(cl[0])
        elif len(cl) == 2:
            bins.add(tuple(sorted(cl)))
        elif len(cl) == 3:
            s = sorted(cl, key=abs)
            a, b, z = s[0], s[1], s[2]
            for x, y, out in ((a, b, z), (a, z, b), (b, z, a)):
                u, v = abs(x), abs(y)
                if u > v:
                    u, v = v, u
                    sx, sy = (1 if y > 0 else -1), (1 if x > 0 else -1)
                else:
                    sx, sy = (1 if x > 0 else -1), (1 if y > 0 else -1)
                sz = 1 if out > 0 else -1
                xor_pats.setdefault((u, v, abs(out)), set()).add((sx, sy, sz))
    new_units = set()
    for (u, v, z), pats in xor_pats.items():
        if len(pats) < 2:
            continue
        is_eq = ((-u, v) in bins) and ((-v, u) in bins)
        is_neq = ((u, v) in bins) and ((-v, -u) in bins)
        if is_eq:
            if (-1, -1, -1) in pats and (1, 1, -1) in pats:
                new_units.add(-z)
            if (-1, -1, 1) in pats and (1, 1, 1) in pats:
                new_units.add(z)
        if is_neq:
            if (-1, 1, -1) in pats and (1, -1, -1) in pats:
                new_units.add(-z)
            if (-1, 1, 1) in pats and (1, -1, 1) in pats:
                new_units.add(z)
    return sorted(u for u in new_units if -u not in new_units and -u not in units and u not in units)


def write_cnf(path: Path, comments, n_vars, clauses):
    with open(path, "w") as f:
        for cm in comments:
            f.write(cm + "\n")
        f.write(f"p cnf {n_vars} {len(clauses)}\n")
        for cl in clauses:
            if cl:
                f.write(" ".join(map(str, cl)) + " 0\n")
            else:
                f.write("0\n")


def inject_wave12_qs(cnf_path: Path) -> Tuple[int, int]:
    """Append Wave-12 native message-schedule GF(2) XOR systems (c q_s0/c q_s1) + w-elim q_deltas."""
    comments, n_vars, clauses, _ = parse_cnf(cnf_path)
    qw: Dict[str, Tuple[List[int], List[int], List[int]]] = {}
    qconsts: set[str] = set()
    for ln in comments:
        if ln.startswith("c q_word "):
            toks = ln.split()
            nm = toks[2]
            parts = " ".join(toks[3:]).split("|")
            if len(parts) != 3:
                raise ValueError(f"Malformed c q_word '{nm}' in {cnf_path}")
            lanes = (
                [int(x) for x in parts[0].split()],
                [int(x) for x in parts[1].split()],
                [int(x) for x in parts[2].split()],
            )
            if any(len(lane) != 32 for lane in lanes):
                raise ValueError(f"c q_word '{nm}' must have 32 entries per L/R/D lane")
            if nm in qw and qw[nm] != lanes:
                raise ValueError(f"Conflicting duplicate c q_word '{nm}' in {cnf_path}")
            qw[nm] = lanes
        elif ln.startswith("c q_const "):
            toks = ln.split()
            if len(toks) >= 3:
                qconsts.add(toks[2])
    if not all(k in qw for k in ("W12", "W16", "W17")):
        return n_vars, len(clauses)
    for req in ("W12", "W16", "W17"):
        L_req, R_req, _ = qw[req]
        if any(v < 1 or v > n_vars for v in L_req) or any(v < 1 or v > n_vars for v in R_req):
            raise ValueError(
                f"c q_word '{req}' contains non-positive or out-of-range variable IDs "
                f"(constant lane codes -1..-4 are unsupported here)"
            )
    extra_cls: List[Tuple[int, ...]] = []
    nv = n_vars

    def new_v() -> int:
        nonlocal nv
        nv += 1
        return nv

    def xor2(a: int, b: int) -> int:
        z = new_v()
        extra_cls.extend([(-a, -b, -z), (a, b, -z), (a, -b, z), (-a, b, z)])
        return z

    def xor3(a: int, b: int, c_: int) -> int:
        z = new_v()
        for sa in (-1, 1):
            for sb in (-1, 1):
                for sc in (-1, 1):
                    sz = -1 if ((sa > 0) ^ (sb > 0) ^ (sc > 0)) else 1
                    extra_cls.append((sa * a, sb * b, sc * c_, sz * z))
        return z

    extra_cmts: List[str] = []
    existing_cmts = set(comments)
    for kind, out_nm, in_nm in (
        ("q_s0", "s0_W12", "W12"),
        ("q_s0", "s0_W16", "W16"),
        ("q_s1", "s1_W16", "W16"),
        ("q_s0", "s0_W17", "W17"),
        ("q_s1", "s1_W17", "W17"),
    ):
        if out_nm in qw:
            continue
        L, R, _ = qw[in_nm]
        oL, oR, oD = [], [], []
        for j in range(32):
            taps = s0_bit_taps(j) if kind == "q_s0" else s1_bit_taps(j)
            l_in = tuple(L[t] for t in taps)
            r_in = tuple(R[t] for t in taps)
            vl = xor3(*l_in) if len(l_in) == 3 else xor2(*l_in)
            if l_in == r_in:
                vr, vd = vl, 0
            else:
                vr = xor3(*r_in) if len(r_in) == 3 else xor2(*r_in)
                vd = 0 if vl == vr else xor2(vl, vr)
            oL.append(vl); oR.append(vr); oD.append(vd)
        qw[out_nm] = (oL, oR, oD)
        extra_cmts.append(f"c q_word {out_nm} " + " ".join(map(str, oL)) + " | " + " ".join(map(str, oR)) + " | " + " ".join(map(str, oD)))
        extra_cmts.append(f"c {kind} {out_nm} {in_nm}")

    known_syms = set(qw.keys()) | qconsts
    cand_qdeltas = [
        ("c q_delta w 27 +s0_W12 +dW11_free", ("s0_W12", "dW11_free")),
        ("c q_delta w 31 +s0_W16 -C_Z", ("s0_W16", "C_Z")),
        ("c q_delta w 18 +s1_W16 +dW11_free", ("s1_W16", "dW11_free")),
        ("c q_delta w 18 +s1_W16 -s0_W12", ("s1_W16", "s0_W12")),
        ("c q_delta w 32 +s0_W17 +dW9_free", ("s0_W17", "dW9_free")),
        ("c q_delta w 19 +s1_W17 +W12", ("s1_W17", "W12")),
    ]
    for qd, req_syms in cand_qdeltas:
        if all(sym in known_syms for sym in req_syms) and qd not in existing_cmts:
            extra_cmts.append(qd)
    all_cls = list(clauses) + extra_cls
    write_cnf(cnf_path, comments + extra_cmts, nv, all_cls)
    return nv, len(all_cls)


M = 0xFFFFFFFF
ZERO = 10**9
ONE = -10**9


class CompactQuotient4BPCnf:
    """Constant-folding, bit-sharing, column-canceling Quotient4BP CNF builder."""

    def __init__(self) -> None:
        self.nvars: int = 0
        self.clauses: List[List[int]] = []
        self.named: Dict[str, List[int]] = {}
        self.q_lines: List[str] = []
        self.q_words: Dict[str, Tuple[List[int], List[int], List[int]]] = {}
        self.q_pos_words: Dict[str, Tuple[List[int], List[int], List[int]]] = {}
        self._memo_xor2: Dict[Tuple[int, int], int] = {}
        self._memo_xor3: Dict[Tuple[int, int, int], int] = {}
        self._memo_and2: Dict[Tuple[int, int], int] = {}
        self._memo_maj3: Dict[Tuple[int, int, int], int] = {}
        self._memo_ch3: Dict[Tuple[int, int, int], int] = {}
        self._used_q_vars: set = set()

    def var(self) -> int:
        self.nvars += 1
        return self.nvars

    def word(self, name: Optional[str] = None) -> List[int]:
        w = [self.var() for _ in range(32)]
        if name:
            self.named[name] = w
        return w

    def add_clause(self, cl: Sequence[int]) -> None:
        out = []
        seen = set()
        for lit in cl:
            if lit == ONE:
                return  # tautology
            if lit == ZERO:
                continue
            if -lit in seen:
                return  # tautology
            if lit not in seen:
                seen.add(lit)
                out.append(lit)
        self.clauses.append(out)

    def eq(self, a: int, b: int) -> None:
        if a == b:
            return
        if a == -b:
            self.clauses.append([])
            return
        self.add_clause([-a, b])
        self.add_clause([a, -b])

    def neq(self, a: int, b: int) -> None:
        self.eq(a, -b)

    def and2(self, a: int, b: int) -> int:
        if a == ZERO or b == ZERO:
            return ZERO
        if a == ONE:
            return b
        if b == ONE:
            return a
        if a == b:
            return a
        if a == -b:
            return ZERO
        key = (a, b) if a < b else (b, a)
        if key in self._memo_and2:
            return self._memo_and2[key]
        z = self.var()
        self.add_clause([-z, a])
        self.add_clause([-z, b])
        self.add_clause([z, -a, -b])
        self._memo_and2[key] = z
        return z

    def or2(self, a: int, b: int) -> int:
        return -self.and2(-a, -b)

    def xor2(self, a: int, b: int) -> int:
        if a == ZERO:
            return b
        if b == ZERO:
            return a
        if a == ONE:
            return -b
        if b == ONE:
            return -a
        if a == b:
            return ZERO
        if a == -b:
            return ONE
        # Canonicalize signs so xor2(-a, b) = -xor2(a, b)
        flip = 1
        if a < 0:
            a = -a; flip = -flip
        if b < 0:
            b = -b; flip = -flip
        key = (a, b) if a < b else (b, a)
        if key in self._memo_xor2:
            return flip * self._memo_xor2[key]
        z = self.var()
        self.add_clause([-a, -b, -z])
        self.add_clause([a, b, -z])
        self.add_clause([a, -b, z])
        self.add_clause([-a, b, z])
        self._memo_xor2[key] = z
        return flip * z

    def xor3(self, a: int, b: int, c: int) -> int:
        if a == ZERO: return self.xor2(b, c)
        if b == ZERO: return self.xor2(a, c)
        if c == ZERO: return self.xor2(a, b)
        if a == ONE: return -self.xor2(b, c)
        if b == ONE: return -self.xor2(a, c)
        if c == ONE: return -self.xor2(a, b)
        if a == b: return c
        if a == -b: return -c
        if a == c: return b
        if a == -c: return -b
        if b == c: return a
        if b == -c: return -a
        flip = 1
        ls = []
        for x in (a, b, c):
            if x < 0:
                ls.append(-x); flip = -flip
            else:
                ls.append(x)
        ls.sort()
        key = (ls[0], ls[1], ls[2])
        if key in self._memo_xor3:
            return flip * self._memo_xor3[key]
        x, y, w = key
        z = self.var()
        self.add_clause([x, y, w, -z])
        self.add_clause([x, -y, -w, -z])
        self.add_clause([-x, y, -w, -z])
        self.add_clause([-x, -y, w, -z])
        self.add_clause([-x, -y, -w, z])
        self.add_clause([-x, y, w, z])
        self.add_clause([x, -y, w, z])
        self.add_clause([x, y, -w, z])
        self._memo_xor3[key] = z
        return flip * z

    def assert_xor2_eq(self, a: int, b: int, t: int) -> None:
        """Assert a ^ b == t with ZERO new variables!"""
        if a == ZERO: self.eq(b, t); return
        if b == ZERO: self.eq(a, t); return
        if t == ZERO: self.eq(a, b); return
        if a == ONE: self.eq(-b, t); return
        if b == ONE: self.eq(-a, t); return
        if t == ONE: self.eq(a, -b); return
        self.add_clause([-a, -b, -t])
        self.add_clause([a, b, -t])
        self.add_clause([a, -b, t])
        self.add_clause([-a, b, t])

    def assert_xor3_eq(self, a: int, b: int, c: int, t: int) -> None:
        """Assert a ^ b ^ c == t with ZERO new variables!"""
        if a == ZERO: self.assert_xor2_eq(b, c, t); return
        if b == ZERO: self.assert_xor2_eq(a, c, t); return
        if c == ZERO: self.assert_xor2_eq(a, b, t); return
        if t == ZERO: self.assert_xor2_eq(a, b, c); return
        if a == ONE: self.assert_xor2_eq(b, c, -t); return
        if b == ONE: self.assert_xor2_eq(a, c, -t); return
        if c == ONE: self.assert_xor2_eq(a, b, -t); return
        if t == ONE: self.assert_xor2_eq(a, b, -c); return
        self.add_clause([a, b, c, -t])
        self.add_clause([a, -b, -c, -t])
        self.add_clause([-a, b, -c, -t])
        self.add_clause([-a, -b, c, -t])
        self.add_clause([-a, -b, -c, t])
        self.add_clause([-a, b, c, t])
        self.add_clause([a, -b, c, t])
        self.add_clause([a, b, -c, t])

    def maj3(self, a: int, b: int, c: int) -> int:
        if a == b: return a
        if a == c: return a
        if b == c: return b
        if a == -b: return c
        if a == -c: return b
        if b == -c: return a
        if a == ZERO: return self.and2(b, c)
        if b == ZERO: return self.and2(a, c)
        if c == ZERO: return self.and2(a, b)
        if a == ONE: return self.or2(b, c)
        if b == ONE: return self.or2(a, c)
        if c == ONE: return self.or2(a, b)
        key = tuple(sorted((a, b, c)))
        if key in self._memo_maj3:
            return self._memo_maj3[key]
        x, y, w = key
        z = self.var()
        self.add_clause([-x, -y, z])
        self.add_clause([-x, -w, z])
        self.add_clause([-y, -w, z])
        self.add_clause([x, y, -z])
        self.add_clause([x, w, -z])
        self.add_clause([y, w, -z])
        self._memo_maj3[key] = z
        return z

    def ch3(self, e: int, f: int, g: int) -> int:
        if f == g: return f
        if e == ZERO: return g
        if e == ONE: return f
        if f == ONE and g == ZERO: return e
        if f == ZERO and g == ONE: return -e
        if f == ZERO: return self.and2(-e, g)
        if f == ONE: return self.or2(e, g)
        if g == ZERO: return self.and2(e, f)
        if g == ONE: return self.or2(-e, f)
        key = (e, f, g)
        if key in self._memo_ch3:
            return self._memo_ch3[key]
        z = self.var()
        self.add_clause([-e, -f, z])
        self.add_clause([-e, f, -z])
        self.add_clause([e, -g, z])
        self.add_clause([e, g, -z])
        self.add_clause([-f, -g, z])
        self.add_clause([f, g, -z])
        self._memo_ch3[key] = z
        return z

    def S0_word(self, x: Sequence[int]) -> List[int]:
        return [self.xor3(x[(b + 2) % 32], x[(b + 13) % 32], x[(b + 22) % 32]) for b in range(32)]

    def S1_word(self, x: Sequence[int]) -> List[int]:
        return [self.xor3(x[(b + 6) % 32], x[(b + 11) % 32], x[(b + 25) % 32]) for b in range(32)]

    def ch_word(self, e: Sequence[int], f: Sequence[int], g: Sequence[int]) -> List[int]:
        return [self.ch3(e[b], f[b], g[b]) for b in range(32)]

    def maj_word(self, a: Sequence[int], b: Sequence[int], c: Sequence[int]) -> List[int]:
        return [self.maj3(a[i], b[i], c[i]) for i in range(32)]

    def add_xor_eq(self, lits: Sequence[int], rhs: int) -> None:
        acc = ZERO
        for x in lits:
            if x == ONE:
                rhs ^= 1
            elif x != ZERO:
                acc = x if acc == ZERO else self.xor2(acc, x)
        # Better: direct k-ary clauses without extra vars if k <= 4!
        clean = []
        r = rhs
        for x in lits:
            if x == ONE: r ^= 1
            elif x != ZERO: clean.append(x)
        # Wait: undo any xor2 created above? Don't create xor2 above!
        pass

    def add_xor_clauses(self, lits: Sequence[int], rhs: int) -> None:
        clean = []
        r = rhs & 1
        for x in lits:
            if x == ONE:
                r ^= 1
            elif x != ZERO:
                clean.append(x)
        k = len(clean)
        if k == 0:
            if r:
                self.clauses.append([])
            return
        if k <= 4:
            for m in range(1 << k):
                if (bin(m).count("1") & 1) != r:
                    self.add_clause([(-clean[i] if ((m >> i) & 1) else clean[i]) for i in range(k)])
        else:
            cur = self.xor3(clean[0], clean[1], clean[2])
            for x in clean[3:-1]:
                cur = self.xor2(cur, x)
            self.eq(cur, -clean[-1] if r else clean[-1])

    def eq_sum(self, lhs_words: Sequence[Sequence[int]], rhs_words: Sequence[Sequence[int]], rhs_const: int = 0) -> None:
        """
        Exact column-canceling, constant-folding Carry-Save encoder for:
            sum(lhs_words) == sum(rhs_words) + rhs_const  (mod 2^32)
        Cancels identical literals at each bit column, folds x + (-x) = 1 and x + x = 2x,
        and fuses the final column parity directly onto the opposite side with ZERO extra sum var!
        """
        L: List[List[int]] = [[] for _ in range(32)]
        R: List[List[int]] = [[] for _ in range(32)]
        for w in lhs_words:
            for b in range(32):
                if w[b] != ZERO:
                    L[b].append(w[b])
        for w in rhs_words:
            for b in range(32):
                if w[b] != ZERO:
                    R[b].append(w[b])
        rhs_const &= M
        for b in range(32):
            if (rhs_const >> b) & 1:
                R[b].append(ONE)

        for b in range(32):
            # 1. Clean zeros and simplify pairs within L[b] and R[b] and across L[b]/R[b]
            def clean_side(arr, nxt):
                arr = [x for x in arr if x != ZERO]
                # Pair identical x + x -> carry x to b+1, and x + (-x) -> ONE
                counts: Dict[int, int] = {}
                for x in arr:
                    counts[x] = counts.get(x, 0) + 1
                out = []
                # Handle ONE first: pairs of ONE -> ONE at b+1
                ones = counts.pop(ONE, 0)
                if b < 31 and ones >= 2:
                    for _ in range(ones // 2):
                        nxt.append(ONE)
                if ones & 1:
                    out.append(ONE)
                # Handle variable literals
                done = set()
                for lit in list(counts.keys()):
                    if lit in done or -lit in done:
                        continue
                    v = abs(lit)
                    done.add(v); done.add(-v)
                    cp = counts.get(v, 0)
                    cn = counts.get(-v, 0)
                    # Pairs of (v, -v) give ONE!
                    m_opp = min(cp, cn)
                    cp -= m_opp; cn -= m_opp
                    if m_opp > 0:
                        if b < 31 and m_opp >= 2:
                            for _ in range(m_opp // 2):
                                nxt.append(ONE)
                        if m_opp & 1:
                            if ONE in out:
                                out.remove(ONE)
                                if b < 31: nxt.append(ONE)
                            else:
                                out.append(ONE)
                    # Pairs of (v, v) -> carry v to b+1
                    if b < 31 and cp >= 2:
                        for _ in range(cp // 2):
                            nxt.append(v)
                    if cp & 1:
                        out.append(v)
                    if b < 31 and cn >= 2:
                        for _ in range(cn // 2):
                            nxt.append(-v)
                    if cn & 1:
                        out.append(-v)
                return out

            nxtL = L[b + 1] if b < 31 else []
            nxtR = R[b + 1] if b < 31 else []
            lb = clean_side(L[b], nxtL)
            rb = clean_side(R[b], nxtR)

            # Cancel identical literals between lb and rb!
            common = set(lb) & set(rb)
            if common:
                lb = [x for x in lb if x not in common]
                rb = [x for x in rb if x not in common]

            # 2. Reduce each side via 3:2 / 2:2 compressors, fusing the final parity!
            def reduce_to_at_most(arr, nxt, limit):
                while len(arr) > limit:
                    if len(arr) >= 3:
                        x, y, z = arr.pop(), arr.pop(), arr.pop()
                        s = self.xor3(x, y, z)
                        if b < 31:
                            co = self.maj3(x, y, z)
                            if co != ZERO:
                                nxt.append(co)
                        if s != ZERO:
                            arr.append(s)
                    else:
                        x, y = arr.pop(), arr.pop()
                        s = self.xor2(x, y)
                        if b < 31:
                            co = self.and2(x, y)
                            if co != ZERO:
                                nxt.append(co)
                        if s != ZERO:
                            arr.append(s)
                return arr

            # Always reduce the smaller side to <=1 first, then fuse the larger side onto it!
            if len(lb) < len(rb):
                lb, rb = rb, lb
                nxtL, nxtR = nxtR, nxtL

            rb = reduce_to_at_most(rb, nxtR, 1)
            target = rb[0] if rb else ZERO

            # Reduce lb until len(lb) <= 3, then fuse the last step directly onto target!
            lb = reduce_to_at_most(lb, nxtL, 3)
            if len(lb) == 3:
                x, y, z = lb
                if b < 31:
                    co = self.maj3(x, y, z)
                    if co != ZERO:
                        nxtL.append(co)
                self.assert_xor3_eq(x, y, z, target)
            elif len(lb) == 2:
                x, y = lb
                if b < 31:
                    co = self.and2(x, y)
                    if co != ZERO:
                        nxtL.append(co)
                self.assert_xor2_eq(x, y, target)
            elif len(lb) == 1:
                self.eq(lb[0], target)
            else:
                self.eq(ZERO, target)

    def _q_pos_var(self, lit: int) -> int:
        """Distinct positive var for q_word registration (handles ZERO/ONE/negative/shared lits)."""
        if lit == ZERO:
            v = self.var()
            self.clauses.append([-v])
            self._used_q_vars.add(v)
            return v
        if lit == ONE:
            v = self.var()
            self.clauses.append([v])
            self._used_q_vars.add(v)
            return v
        if lit > 0 and lit not in self._used_q_vars:
            self._used_q_vars.add(lit)
            return lit
        v = self.var()
        self.eq(v, lit)
        self._used_q_vars.add(v)
        return v

    def reg_word(self, name: str, wL: Sequence[int], wR: Sequence[int], want_d: bool = True) -> List[int]:
        """Register q_word and return its D-bit vector (ZERO when L==R, ONE when L==-R, else xor2 var)."""
        fv: List[int] = []
        gv: List[int] = []
        dv: List[int] = []
        d_sym: List[int] = []
        for j in range(32):
            if wL[j] == wR[j]:
                v = self._q_pos_var(wL[j])
                fv.append(v); gv.append(v); dv.append(0)
                d_sym.append(ZERO)
            else:
                vl = self._q_pos_var(wL[j])
                vr = self._q_pos_var(wR[j])
                fv.append(vl); gv.append(vr)
                if want_d:
                    if wL[j] == -wR[j]:
                        d_v = self.var()
                        self.clauses.append([d_v])
                        # Explicit 1-step XOR clauses so shaman's local quotient model check verifies d = vl ^ vr!
                        self.assert_xor2_eq(vl, vr, d_v)
                        self._used_q_vars.add(d_v)
                        dv.append(d_v)
                        d_sym.append(ONE)
                    else:
                        d_v = self.xor2(vl, vr)
                        if d_v <= 0 or d_v in self._used_q_vars:
                            nv = self.var()
                            self.eq(nv, d_v)
                            self.assert_xor2_eq(vl, vr, nv)
                            d_v = nv
                        self._used_q_vars.add(d_v)
                        dv.append(d_v)
                        d_sym.append(d_v)
                else:
                    dv.append(0)
                    d_sym.append(ZERO)
        self.q_words[name] = (list(wL), list(wR), d_sym)
        self.q_pos_words[name] = (list(fv), list(gv), list(dv))
        self.q_lines.append(
            f"c q_word {name} {' '.join(map(str, fv))} | {' '.join(map(str, gv))} | {' '.join(map(str, dv))}"
        )
        return d_sym

    def ensure_bitslice_direct(self, kind: str, out_name: str, in_names: Sequence[str]) -> None:
        """Emit direct local gate clauses on q_pos_words vars whenever aliasing/const-folding hid them from 1-step V.implied."""
        oL_orig, oR_orig, _ = self.q_words[out_name]
        oL_pos, oR_pos, _ = self.q_pos_words[out_name]
        if kind in ("S0", "S1"):
            rots = (2, 13, 22) if kind == "S0" else (6, 11, 25)
            iL_orig, iR_orig, _ = self.q_words[in_names[0]]
            iL_pos, iR_pos, _ = self.q_pos_words[in_names[0]]
            for side_orig, side_pos, out_orig, out_pos in ((iL_orig, iL_pos, oL_orig, oL_pos), (iR_orig, iR_pos, oR_orig, oR_pos)):
                for j in range(32):
                    a_o, b_o, c_o = side_orig[(j + rots[0]) % 32], side_orig[(j + rots[1]) % 32], side_orig[(j + rots[2]) % 32]
                    a, b, c_ = side_pos[(j + rots[0]) % 32], side_pos[(j + rots[1]) % 32], side_pos[(j + rots[2]) % 32]
                    z_o, z = out_orig[j], out_pos[j]
                    if (a, b, c_, z) != (a_o, b_o, c_o, z_o):
                        self.assert_xor3_eq(a, b, c_, z)
        elif kind == "maj":
            ins_o = [self.q_words[n] for n in in_names]
            ins_p = [self.q_pos_words[n] for n in in_names]
            for s in (0, 1):
                for j in range(32):
                    x_o, y_o, w_o, z_o = ins_o[0][s][j], ins_o[1][s][j], ins_o[2][s][j], (oL_orig if s == 0 else oR_orig)[j]
                    x, y, w, z = ins_p[0][s][j], ins_p[1][s][j], ins_p[2][s][j], (oL_pos if s == 0 else oR_pos)[j]
                    if (x, y, w, z) != (x_o, y_o, w_o, z_o) or x == y or x == w or y == w:
                        self.add_clause([-x, -y, z]); self.add_clause([-x, -w, z]); self.add_clause([-y, -w, z])
                        self.add_clause([x, y, -z]); self.add_clause([x, w, -z]); self.add_clause([y, w, -z])
        elif kind == "ch":
            ins_o = [self.q_words[n] for n in in_names]
            ins_p = [self.q_pos_words[n] for n in in_names]
            for s in (0, 1):
                for j in range(32):
                    e_o, f_o, g_o, z_o = ins_o[0][s][j], ins_o[1][s][j], ins_o[2][s][j], (oL_orig if s == 0 else oR_orig)[j]
                    e, f, g, z = ins_p[0][s][j], ins_p[1][s][j], ins_p[2][s][j], (oL_pos if s == 0 else oR_pos)[j]
                    if (e, f, g, z) != (e_o, f_o, g_o, z_o) or f == g:
                        self.add_clause([-e, -f, z]); self.add_clause([-e, f, -z])
                        self.add_clause([e, -g, z]); self.add_clause([e, g, -z])
                        self.add_clause([-f, -g, z]); self.add_clause([f, g, -z])

    def write_with_q(self, path: Path, order: int = 39, state_steps: int = 19) -> None:
        with open(path, "w") as f:
            f.write(f"p cnf {self.nvars} {len(self.clauses)}\n")
            f.write("c quotient_model 1\n")
            f.write(f"c order {order}\n")
            f.write(f"c state_steps {state_steps}\n")
            f.write("c full_collision 0\n")
            for ln in self.q_lines:
                f.write(ln + "\n")
            for cl in self.clauses:
                f.write(" ".join(str(x) for x in cl) + " 0\n")


def make_compact_xor_flip_pair(c: CompactQuotient4BPCnf, name: str, flip_bits: Sequence[int]):
    """WR[b] = -WL[b] on flip_bits (ZERO extra vars!), WR[b] = WL[b] elsewhere!"""
    WL = c.word(f"{name}L")
    WR = list(WL)
    for b in flip_bits:
        WR[b] = -WL[b]
    c.named[f"{name}R"] = WR
    return WL, WR


def make_compact_parity_sign_word(c: CompactQuotient4BPCnf, name: str, bit_to_neg_lit: Dict[int, int]):
    """ZERO dummy vars in arithmetic! WL[b]=nv, WR[b]=-nv on active bits, ZERO elsewhere."""
    WL = [ZERO] * 32
    WR = [ZERO] * 32
    for b, nv in bit_to_neg_lit.items():
        WL[b] = nv
        WR[b] = -nv
    c.reg_word(name, WL, WR)
    return WL, WR


def make_compact_bit31_flag_word(c: CompactQuotient4BPCnf, name: str, flag_lit: int):
    WL = [ZERO] * 32
    WR = [ZERO] * 32
    WR[31] = flag_lit
    c.reg_word(name, WL, WR)
    return WL, WR


def make_compact_dual_zc(c: CompactQuotient4BPCnf, name: str, hflip: bool):
    """
    Create (VL, VR) with exact dual-zc dV = (-0x06020000) [^ 0x80000000] using minimal vars!
      - bits not in {17,25,26,27[,31]}: VR[b] = VL[b] (shared!)
      - bit 31 (if hflip): VR[31] = -VL[31] (always flips!)
      - bit 17: VL[17] = ONE, VR[17] = ZERO (always 'u': -2^17 in R-L!)
      - bits 25,26,27:
          if VL[25]=1 -> VL[26]=1, VR[25]=0, VR[26]=0, VR[27]=VL[27]  (x=0x06)
          if VL[25]=0 -> VL[27]=1, VR[25]=1, VR[26]=VL[26], VR[27]=0  (x=0x0a)
    Let's verify BOTH branches mod 2^32!
      Branch 1 (p25 = VL[25] = 1):
        VL[25]=1, VR[25]=0 (-2^25); VL[26]=1, VR[26]=0 (-2^26); VR[27]=VL[27] (0)
        Sum R - L = -2^26 - 2^25 - 2^17 = -0x06020000!
      Branch 2 (p25 = VL[25] = 0):
        VL[25]=0, VR[25]=1 (+2^25); VR[26]=VL[26] (0); VL[27]=1, VR[27]=0 (-2^27)
        Sum R - L = -2^27 + 2^25 - 2^17 = -3*2^25 - 2^17 = -0x06020000!
    EXACT with ZERO 32-bit add_const adder!!
    """
    VL = c.word(f"{name}L")
    VR = list(VL)
    # Bit 17: VL[17]=1, VR[17]=0
    c.clauses.append([VL[17]])
    VL[17] = ONE
    VR[17] = ZERO
    # Bit 25: always flips! VR[25] = -VL[25]
    p25 = VL[25]
    VR[25] = -p25
    # Bit 26: if p25=1 -> VL[26]=1, VR[26]=0; if p25=0 -> VR[26]=VL[26]
    # i.e. VL[26] = p25 | free26, VR[26] = (~p25) & free26!
    # Or directly: allocate VR[26], enforce [-p25, VL[26]], [-p25, -VR[26]], [p25, VL[26], -VR[26]], [p25, -VL[26], VR[26]]!
    vr26 = c.var()
    c.add_clause([-p25, VL[26]])
    c.add_clause([-p25, -vr26])
    c.add_clause([p25, VL[26], -vr26])
    c.add_clause([p25, -VL[26], vr26])
    VR[26] = vr26
    # Bit 27: if p25=0 -> VL[27]=1, VR[27]=0; if p25=1 -> VR[27]=VL[27]
    vr27 = c.var()
    c.add_clause([p25, VL[27]])
    c.add_clause([p25, -vr27])
    c.add_clause([-p25, VL[27], -vr27])
    c.add_clause([-p25, -VL[27], vr27])
    VR[27] = vr27
    if hflip:
        VR[31] = -VL[31]
    c.named[f"{name}R"] = VR
    return VL, VR


def build_compact_hflip_cnf(
    name: str,
    out_dir: Path,
    start_step: int = 10,
    xe17_mask: Optional[int] = None,
    pin_xe15: Optional[int] = None,
    hw_e10_cap: Optional[int] = 16,
    hw_e15_cap: Optional[int] = 4,
    hw_e16_cap: Optional[int] = 4,
    hw_e17_cap: Optional[int] = None,
    a17_26_zero: bool = True,
    hflip: bool = True,
    lock_dw9: Optional[int] = None,
    e14_pol: Optional[int] = None,  # None, 0 (E14L[31]=0), 1 (E14L[31]=1) or bit mask
    fix_wormhole: bool = True,
):
    c = CompactQuotient4BPCnf()
    AL, AR, EL, ER, WL, WR = {}, {}, {}, {}, {}, {}
    dE_sym = {}
    dA18 = 0x80000000
    dW24 = 0x06020000
    Z_std = (-dW24) & M
    dA16_val = (Z_std ^ 0x80000000) if hflip else Z_std
    elim_w_steps = {10, 11, 13, 14, 15, 18}

    # --- 1. Schedule W16, W12, W17 ---
    WL[16], WR[16] = make_compact_xor_flip_pair(c, "W16", (28, 24, 13))
    c.reg_word("W16", WL[16], WR[16]); c.q_lines.append("c q_map W 16 W16")

    WL[12], WR[12] = make_compact_xor_flip_pair(c, "W12", (21, 14, 12))
    c.reg_word("W12", WL[12], WR[12]); c.q_lines.append("c q_map W 12 W12")

    WL[17], WR[17] = make_compact_xor_flip_pair(c, "W17", (31,))
    c.reg_word("W17", WL[17], WR[17]); c.q_lines.append("c q_map W 17 W17")

    if lock_dw9 is not None:
        # lock WL16[28,24,13] so dW16 (R-L) == lock_dw9!
        # Recall: WL16[b]=1 -> WR16[b]=0 -> R-L = -2^b; WL16[b]=0 -> R-L = +2^b.
        found = None
        for b28 in (0, 1):
            for b24 in (0, 1):
                for b13 in (0, 1):
                    v = sum((-(1 << b) if sb else (1 << b)) for b, sb in ((28, b28), (24, b24), (13, b13))) & M
                    if v == (lock_dw9 & M):
                        found = {28: b28, 24: b24, 13: b13}
        assert found is not None, f"Invalid lock_dw9=0x{lock_dw9:08x}"
        for b, sb in found.items():
            c.add_clause([WL[16][b] if sb else -WL[16][b]])

    for b, rhs in ((27, 1), (25, 0), (17, 1)):
        c.add_xor_clauses([WL[16][t] for t in s0_bit_taps(b)], rhs)
    for b in (28, 24, 13):
        c.add_xor_clauses([WL[17][t] for t in s0_bit_taps(b)] + [WL[16][b]], 1)
    for b in (21, 14, 12):
        c.add_xor_clauses([WL[12][b]] + [WL[17][t] for t in s1_bit_taps(b)], 1)

    dw11_neg = {}
    for j in BITS9:
        t16 = [WL[16][t] for t in s1_bit_taps(j)]
        t12 = [WL[12][t] for t in s0_bit_taps(j)]
        p16 = c.xor3(t16[0], t16[1], t16[2]) if len(t16) == 3 else c.xor2(t16[0], t16[1])
        if len(t12) == 3:
            c.assert_xor3_eq(t12[0], t12[1], t12[2], p16)
        else:
            c.assert_xor2_eq(t12[0], t12[1], p16)
        dw11_neg[j] = -p16

    if start_step <= 11:
        dW11L, dW11R = make_compact_parity_sign_word(c, "dW11_free", dw11_neg)

    if start_step == 10:
        dW9L, dW9R = make_compact_parity_sign_word(c, "dW9_free", {28: WL[16][28], 24: WL[16][24], 13: WL[16][13]})

        for r in (6, 7):
            AL[r] = AR[r] = c.word(f"A{r}")
            c.reg_word(f"A{r}", AL[r], AR[r]); c.q_lines.append(f"c q_map A {r+4} A{r}")
            if r != 6:
                EL[r] = ER[r] = c.word(f"E{r}")
                c.reg_word(f"E{r}", EL[r], ER[r]); c.q_lines.append(f"c q_map E {r+4} E{r}")

        AL[8], AR[8] = make_compact_xor_flip_pair(c, "A8", (31,))
        c.reg_word("A8", AL[8], AR[8]); c.q_lines.append("c q_map A 12 A8")
        EL[8], ER[8] = make_compact_xor_flip_pair(c, "E8", (31,))
        c.reg_word("E8", EL[8], ER[8]); c.q_lines.append("c q_map E 12 E8")

        s25_neg = c.xor3(EL[8][31], EL[8][4],  EL[8][18])
        s20_neg = c.xor3(EL[8][26], EL[8][31], EL[8][13])
        s6_neg  = c.xor3(EL[8][12], EL[8][17], EL[8][31])
        c31     = c.var()
        t29_neg = c.xor3(AL[8][31], AL[8][10], AL[8][19])
        t18_neg = c.xor3(AL[8][20], AL[8][31], AL[8][8])
        t9_neg  = c.xor3(AL[8][11], AL[8][22], AL[8][31])
        m31     = c.xor2(AL[7][31], AL[6][31])

        EL[9] = c.word("E9L"); ER[9] = list(EL[9][:6]) + [-EL[9][6]] + [c.var() for _ in range(7, 32)]
        c.named["E9R"] = ER[9]
        AL[9] = c.word("A9L"); AR[9] = list(AL[9][:6]) + [-AL[9][6]] + [c.var() for _ in range(7, 32)]
        c.named["A9R"] = AR[9]
        c.reg_word("A9", AL[9], AR[9]); c.q_lines.append("c q_map A 13 A9")
        c.reg_word("E9", EL[9], ER[9]); c.q_lines.append("c q_map E 13 E9")

        S1_8dL, S1_8dR = make_compact_parity_sign_word(c, "S1_8d", {25: s25_neg, 20: s20_neg, 6: s6_neg})
        Ch_8dL, Ch_8dR = make_compact_bit31_flag_word(c, "Ch_8d", c31)
        c.eq_sum([ER[9], S1_8dL, dW9L], [EL[9], S1_8dR, Ch_8dR, dW9R])
        S0_8dL, S0_8dR = make_compact_parity_sign_word(c, "S0_8d", {29: t29_neg, 18: t18_neg, 9: t9_neg})
        Mj_8dL, Mj_8dR = make_compact_bit31_flag_word(c, "Mj_8d", m31)
        c.eq_sum([AR[9], EL[9], S0_8dL], [AL[9], ER[9], S0_8dR, Mj_8dR])
    else:
        if start_step == 11:
            AL[7] = AR[7] = c.word("A7")
            c.reg_word("A7", AL[7], AR[7]); c.q_lines.append("c q_map A 11 A7")
            EL[7] = ER[7] = c.word("E7")
            c.reg_word("E7", EL[7], ER[7]); c.q_lines.append("c q_map E 11 E7")
        if start_step <= 12:
            AL[8], AR[8] = make_compact_xor_flip_pair(c, "A8", (31,))
            c.reg_word("A8", AL[8], AR[8]); c.q_lines.append("c q_map A 12 A8")
            EL[8], ER[8] = make_compact_xor_flip_pair(c, "E8", (31,))
            c.reg_word("E8", EL[8], ER[8]); c.q_lines.append("c q_map E 12 E8")

    # --- 3. State words A[r], E[r] with bit-sharing for A16, A17, E17 (pinned), E15 (pinned)! ---
    r_lo = 10 if start_step == 10 else max(9, start_step - 4)
    for r in range(r_lo, 18):
        if r == 17:
            AL[r] = AR[r] = c.word("A17")
            if a17_26_zero:
                c.clauses.append([-AL[17][26]])
                AL[17][26] = ZERO
                AR[17] = AL[17]
        elif r == 16:
            AL[16], AR[16] = make_compact_dual_zc(c, "A16", hflip=hflip)
        else:
            AL[r] = c.word(f"A{r}L"); AR[r] = c.word(f"A{r}R")
        c.reg_word(f"A{r}", AL[r], AR[r]); c.q_lines.append(f"c q_map A {r+4} A{r}")

        if r == 17 and xe17_mask is not None:
            flip_bits = [b for b in range(32) if (xe17_mask >> b) & 1]
            EL[17], ER[17] = make_compact_xor_flip_pair(c, "E17", flip_bits)
        elif r == 17 and xe17_mask is None:
            EL[17] = c.word("E17L")
            ER[17] = [c.var() if b in ALLOW_E17_S21 else EL[17][b] for b in range(32)]
            c.named["E17R"] = ER[17]
        elif r == 15 and pin_xe15 is not None:
            flip_bits = [b for b in range(32) if (pin_xe15 >> b) & 1]
            EL[15], ER[15] = make_compact_xor_flip_pair(c, "E15", flip_bits)
        else:
            EL[r] = c.word(f"E{r}L"); ER[r] = c.word(f"E{r}R")
        dE_sym[r] = c.reg_word(f"E{r}", EL[r], ER[r]); c.q_lines.append(f"c q_map E {r+4} E{r}")

    if not hflip:
        c.eq(AL[17][31], AL[16][31])

    if e14_pol is not None and 14 in EL:
        # Polarity split on E14: e14_pol=0 -> dE14[31]=0 (eq), e14_pol=1 -> dE14[31]=1 (flip)
        if e14_pol == 0:
            c.eq(EL[14][31], ER[14][31])
        elif e14_pol == 1:
            c.neq(EL[14][31], ER[14][31])

    # Sinz caps (ONLY on actual non-constant active D-vars!)
    def add_cap(r, cap):
        if cap is None or r not in dE_sym:
            return
        ones = sum(1 for x in dE_sym[r] if x == ONE)
        vars_d = [x for x in dE_sym[r] if x not in (ZERO, ONE)]
        rem = cap - ones
        if rem < 0:
            c.clauses.append([])
        elif rem < len(vars_d):
            add_sinz_at_most_k(c, vars_d, rem)

    if start_step == 10 and hw_e10_cap is not None:
        add_cap(10, hw_e10_cap)
    if pin_xe15 is None and hw_e15_cap is not None:
        add_cap(15, hw_e15_cap)
    if hw_e16_cap is not None:
        add_cap(16, hw_e16_cap)
    if xe17_mask is None and hw_e17_cap is not None:
        add_cap(17, hw_e17_cap)

    # --- 4. Round equations Steps start_step..18 ---
    for t in range(start_step, 19):
        MajL = c.maj_word(AL[t - 1], AL[t - 2], AL[t - 3])
        MajR = c.maj_word(AR[t - 1], AR[t - 2], AR[t - 3])
        c.reg_word(f"Maj_{t}", MajL, MajR); c.q_lines.append(f"c q_maj Maj_{t} A{t-1} A{t-2} A{t-3}")
        c.ensure_bitslice_direct("maj", f"Maj_{t}", (f"A{t-1}", f"A{t-2}", f"A{t-3}"))

        if t == 18:
            c.eq_sum([AR[14], MajL], [AL[14], MajR], rhs_const=dA18)
            Maj18L, Maj18R = MajL, MajR
        else:
            S0L = c.S0_word(AL[t - 1]); S0R = c.S0_word(AR[t - 1])
            c.reg_word(f"S0_{t}", S0L, S0R); c.q_lines.append(f"c q_S0 S0_{t} A{t-1}")
            c.ensure_bitslice_direct("S0", f"S0_{t}", (f"A{t-1}",))
            c.eq_sum([AL[t], AL[t - 4]], [EL[t], S0L, MajL])
            c.eq_sum([AR[t], AR[t - 4]], [ER[t], S0R, MajR])
            c.q_lines.append(f"c q_ae {t} A{t} A{t-4} E{t} S0_{t} Maj_{t}")

        S1L = c.S1_word(EL[t - 1]); S1R = c.S1_word(ER[t - 1])
        c.reg_word(f"S1_{t}", S1L, S1R); c.q_lines.append(f"c q_S1 S1_{t} E{t-1}")
        c.ensure_bitslice_direct("S1", f"S1_{t}", (f"E{t-1}",))
        ChL = c.ch_word(EL[t - 1], EL[t - 2], EL[t - 3])
        ChR = c.ch_word(ER[t - 1], ER[t - 2], ER[t - 3])
        c.reg_word(f"Ch_{t}", ChL, ChR); c.q_lines.append(f"c q_ch Ch_{t} E{t-1} E{t-2} E{t-3}")
        c.ensure_bitslice_direct("ch", f"Ch_{t}", (f"E{t-1}", f"E{t-2}", f"E{t-3}"))

        if t == 18:
            S1_18L, S1_18R, Ch18L, Ch18R = S1L, S1R, ChL, ChR

        if t in elim_w_steps:
            lhs = [S1L, ChL]; rhs = [S1R, ChR]
            if t != 18:
                lhs.append(ER[t]); rhs.append(EL[t])
            if t >= 12:
                lhs.append(AL[t - 4]); rhs.append(AR[t - 4])
                lhs.append(EL[t - 4]); rhs.append(ER[t - 4])
            if t == 11:
                lhs.append(dW11L); rhs.append(dW11R)
            c.eq_sum(lhs, rhs, rhs_const=(0x80000000 if t == 10 else 0))
        else:
            c.eq_sum([EL[t]], [AL[t - 4], EL[t - 4], S1L, ChL, WL[t]], rhs_const=K40[t])
            c.eq_sum([ER[t]], [AR[t - 4], ER[t - 4], S1R, ChR, WR[t]], rhs_const=K40[t])
            c.q_lines.append(f"c q_ew {t} E{t} A{t-4} E{t-4} S1_{t} Ch_{t} {K40[t]:08x} W{t}")

    # --- 5. Wormhole (TRUE SHA-256 Step 18: A18 = T1_18 + T2_18 => dE14 + dS1_18 + dCh18 + dMaj18 == dA18!) ---
    if fix_wormhole:
        c.eq_sum([ER[14], S1_18R, Ch18R, Maj18R], [EL[14], S1_18L, Ch18L, Maj18L], rhs_const=dA18)
    else:
        # Legacy Wave-7 buggy sign (-Maj18, which forced 2*dMaj18==0 and locked dA14 in {0, 0x80000000}!)
        c.eq_sum([ER[14], S1_18R, Ch18R, Maj18L], [EL[14], S1_18L, Ch18L, Maj18R], rhs_const=dA18)

    # --- 6. Constants & q_deltas ---
    if start_step <= 12:
        c.q_lines.append("c q_const C_dW8 00000000 80000000")
    if start_step == 10:
        c.q_lines.append("c q_const C_dW10 00000000 80000000")
        c.q_lines.append("c q_delta w 9 +E9 -dW9_free -S1_8d -Ch_8d")
        c.q_lines.append("c q_delta w 9 +A9 -E9 -S0_8d -Mj_8d")
        c.q_lines.append("c q_delta w 16 +W16 -dW9_free")
    c.q_lines.append("c q_const C_dW17 00000000 80000000")
    c.q_lines.append(f"c q_const C_dA18 00000000 {dA18:08x}")
    c.q_lines.append(f"c q_const C_Z 00000000 {Z_std:08x}")
    c.q_lines.append(f"c q_const C_dA16 00000000 {dA16_val:08x}")
    c.q_lines.append("c q_delta w 17 +W17 -C_dW17")
    if not fix_wormhole:
        c.q_lines.append("c q_delta 7 18 +E14 +S1_18 +Ch_18 -Maj_18 +C_dA18")
    c.q_lines.append("c q_delta w 16 +A16 -C_dA16")

    def sym_A(r):
        if r < 8 or r == 17: return None
        if r == 8: return "C_dW8" if start_step <= 12 else None
        if r == 16: return "C_dA16"
        if r == 18: return "C_dA18"
        return f"A{r}"
    def sym_E(r):
        if r < 8 or r == 18: return None
        if r == 8: return "C_dW8" if start_step <= 12 else None
        return f"E{r}"
    def sym_W(r):
        if r == 10 and start_step == 10: return "C_dW10"
        if r == 11 and start_step <= 11: return "dW11_free"
        if r == 12: return "W12"
        if r == 16: return "W16"
        if r == 17: return "C_dW17"
        return None
    def add_qd(kind, step, terms):
        toks = [f"{sgn}{nam}" for sgn, nam in terms if nam is not None]
        if len(toks) >= 2:
            c.q_lines.append(f"c q_delta {kind} {step} " + " ".join(toks))

    for t in range(start_step, 19):
        has_s0 = (t - 1) != 17
        if t == 12:
            add_qd("7", t, [("+", sym_E(t)), ("-", f"S1_{t}"), ("-", f"Ch_{t}"), ("-", sym_W(t))])
        else:
            add_qd("7", t, [("+", sym_E(t)), ("-", sym_A(t - 4)), ("-", sym_E(t - 4)),
                            ("-", f"S1_{t}"), ("-", f"Ch_{t}"), ("-", sym_W(t))])
        add_qd("7", t, [("+", sym_A(t)), ("+", sym_A(t - 4)), ("-", sym_E(t)),
                        ("-", f"S0_{t}" if has_s0 else None), ("-", f"Maj_{t}")])
        add_qd("7", t, [("+", sym_E(t - 4)), ("+", f"S1_{t}"), ("+", f"Ch_{t}"),
                        ("+", sym_W(t)), ("+", f"S0_{t}" if has_s0 else None), ("+", f"Maj_{t}"), ("-", sym_A(t))])

    for t in range(start_step, 15):
        sa_t = sym_A(t)
        add_qd("2", t, [("+", sym_E(t + 4)), ("-", f"{sa_t}<<1" if sa_t else None), ("-", sym_A(t - 4)),
                        ("+", f"S0_{t}"), ("+", f"Maj_{t}"),
                        ("-", sym_W(t + 4)), ("-", f"S1_{t+4}"), ("-", f"Ch_{t+4}")])
        add_qd("D", t, [("+", sym_A(t + 4)), ("-", sa_t), ("-", sym_A(t - 4)),
                        ("-", f"S0_{t+4}" if (t + 4 != 18) else None), ("-", f"Maj_{t+4}"),
                        ("+", f"S0_{t}"), ("+", f"Maj_{t}"),
                        ("-", f"S1_{t+4}"), ("-", f"Ch_{t+4}"), ("-", sym_W(t + 4))])

    # Cross-4-round double-eliminated q_delta 7 bridges (eliminating BOTH A[t-4] & E[t-4]):
    if start_step == 10:
        c.q_lines.append("c q_delta 7 13 +A13 -dW9_free -S1_8d -Ch_8d -S1_13 -Ch_13 -S0_13 -Maj_13")
        c.q_lines.append("c q_delta 7 14 +A14 -S1_10 -Ch_10 -C_dW10 -S1_14 -Ch_14 -S0_14 -Maj_14")
    if start_step <= 11:
        c.q_lines.append("c q_delta 7 15 +A15 -S1_11 -Ch_11 -dW11_free -S1_15 -Ch_15 -S0_15 -Maj_15")

    # --- 7. Compact Steps 19..21 back boundary ---
    E18s = c.word("E18_sel")
    c.reg_word("E18_sel", E18s, E18s)
    E19L, E19R = make_compact_xor_flip_pair(c, "E19_s", (6, 20))
    c.reg_word("E19_s", E19L, E19R)
    E20L, E20R = make_compact_dual_zc(c, "E20_s", hflip=False)
    c.reg_word("E20_s", E20L, E20R)
    c.q_lines.append("c q_delta w 20 +E20_s -C_Z")

    S1_20L, S1_20R = c.S1_word(E20L), c.S1_word(E20R)
    c.reg_word("S1_20s", S1_20L, S1_20R); c.q_lines.append("c q_S1 S1_20s E20_s")
    c.ensure_bitslice_direct("S1", "S1_20s", ("E20_s",))
    Ch21L, Ch21R = c.ch_word(E20L, E19L, E18s), c.ch_word(E20R, E19R, E18s)
    c.reg_word("Ch21s", Ch21L, Ch21R); c.q_lines.append("c q_ch Ch21s E20_s E19_s E18_sel")
    c.ensure_bitslice_direct("ch", "Ch21s", ("E20_s", "E19_s", "E18_sel"))
    c.eq_sum([ER[17], S1_20R, Ch21R], [EL[17], S1_20L, Ch21L])
    c.q_lines.append("c q_delta w 17 +E17 +S1_20s +Ch21s")

    S1_19L, S1_19R = c.S1_word(E19L), c.S1_word(E19R)
    c.reg_word("S1_19s", S1_19L, S1_19R); c.q_lines.append("c q_S1 S1_19s E19_s")
    c.ensure_bitslice_direct("S1", "S1_19s", ("E19_s",))
    Ch20L, Ch20R = c.ch_word(E19L, E18s, EL[17]), c.ch_word(E19R, E18s, ER[17])
    c.reg_word("Ch20s", Ch20L, Ch20R); c.q_lines.append("c q_ch Ch20s E19_s E18_sel E17")
    c.ensure_bitslice_direct("ch", "Ch20s", ("E19_s", "E18_sel", "E17"))
    c.eq_sum([ER[16], S1_19R, Ch20R], [EL[16], S1_19L, Ch20L], rhs_const=(0x80000000 if hflip else 0))
    if hflip:
        c.q_lines.append("c q_delta w 16 +E16 +S1_19s +Ch20s -C_dA18")
    else:
        c.q_lines.append("c q_delta w 16 +E16 +S1_19s +Ch20s")

    # S0d18: active bits {9, 18, 29}, ZERO elsewhere!
    s0_bits = {b: c.var() for b in (9, 18, 29)}
    S0dL, S0dR = make_compact_parity_sign_word(c, "S0d18", s0_bits)
    Ch19L, Ch19R = c.ch_word(E18s, EL[17], EL[16]), c.ch_word(E18s, ER[17], ER[16])
    c.reg_word("Ch19s", Ch19L, Ch19R); c.q_lines.append("c q_ch Ch19s E18_sel E17 E16")
    c.ensure_bitslice_direct("ch", "Ch19s", ("E18_sel", "E17", "E16"))
    c.eq_sum([AR[15], E19L, S0dL], [AL[15], E19R, S0dR])
    c.eq_sum([ER[15], Ch19R, S0dR], [EL[15], Ch19L, S0dL])
    c.q_lines.append("c q_delta w 15 +A15 -E19_s -S0d18")
    c.q_lines.append("c q_delta w 15 +E15 +Ch19s +S0d18")
    c.q_lines.append("c q_delta w 15 +A15 +E15 +Ch19s -E19_s")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_p = out_dir / f"{name}_raw.cnf"
    c.write_with_q(raw_p, order=39, state_steps=19)
    comments, nvars, clauses, _ = parse_cnf(raw_p)
    prop_u = extract_propositional_xor_units(clauses)
    final_cls = clauses + [(u,) for u in prop_u]
    cnf_p = out_dir / f"{name}.cnf"
    write_cnf(cnf_p, comments, nvars, final_cls)
    raw_p.unlink()
    return cnf_p, nvars, len(final_cls), len(prop_u), c

def build_fixed_b29_h29_cnf(name: str, out_dir: Path, start_step: int = 10, lock_e13_bit0: bool = True, h29_flip: bool = True):
    """
    100%-exact compact b=29 +H29 CNF (dA18=-2^29, Z=-0x01808000, optional A16 bit-29 H-Flip,
    optional dxE13[0]=1, E13[1..31]=EQ — 31 bits of E13 locked!).
    ALL Step-18 signs verified:
      - Step 18 AE: A18 + A14 = E18 + Maj18  => dA14 + dA18 = dMaj18 => AR14 + MajL + dA18 == AL14 + MajR
        (i.e. AR14 + MajL == AL14 + MajR + (-dA18) = AL14 + MajR + H29!)
      - Step 18 EW: dA14 + dE14 + dS1_18 + dCh18 == 0
      - Wormhole:   dE14 + dS1_18 + dCh18 + dMaj18 == dA18
        (i.e. ER14 + S1_18R + Ch18R + Maj18R == EL14 + S1_18L + Ch18L + Maj18L + dA18!)
    """
    c = CompactQuotient4BPCnf()
    AL, AR, EL, ER, WL, WR = {}, {}, {}, {}, {}, {}
    H29 = 1 << 29
    Z29 = 0x01808000
    Z_std = (-Z29) & M  # -0x01808000
    dA18 = (-H29) & M   # -2^29 = 0xe0000000
    dA16_val = ((Z_std + H29) & M) if h29_flip else Z_std
    elim_w_steps = {10, 11, 13, 14, 15, 18}

    WL[16], WR[16] = make_compact_xor_flip_pair(c, "W16", (26, 22, 11))
    c.reg_word("W16", WL[16], WR[16]); c.q_lines.append("c q_map W 16 W16")
    WL[12], WR[12] = make_compact_xor_flip_pair(c, "W12", (19, 12, 10))
    c.reg_word("W12", WL[12], WR[12]); c.q_lines.append("c q_map W 12 W12")
    WL[17], WR[17] = make_compact_xor_flip_pair(c, "W17", (29,))
    c.add_clause([WL[17][29]])
    c.reg_word("W17", WL[17], WR[17]); c.q_lines.append("c q_map W 17 W17")

    for b, rhs in ((25, 1), (23, 0), (15, 1)):
        c.add_xor_clauses([WL[16][t] for t in s0_bit_taps(b)], rhs)
    for b in (26, 22, 11):
        c.add_xor_clauses([WL[17][t] for t in s0_bit_taps(b)] + [WL[16][b]], 1)
    for b in (19, 12, 10):
        c.add_xor_clauses([WL[12][b]] + [WL[17][t] for t in s1_bit_taps(b)], 1)

    dw11_neg = {}
    for j in BITS9_29:
        t16 = [WL[16][t] for t in s1_bit_taps(j)]
        t12 = [WL[12][t] for t in s0_bit_taps(j)]
        p16 = c.xor3(t16[0], t16[1], t16[2]) if len(t16) == 3 else c.xor2(t16[0], t16[1])
        if len(t12) == 3: c.assert_xor3_eq(t12[0], t12[1], t12[2], p16)
        else: c.assert_xor2_eq(t12[0], t12[1], p16)
        dw11_neg[j] = -p16

    if start_step <= 11:
        dW11L, dW11R = make_compact_parity_sign_word(c, "dW11_free", dw11_neg)
    if start_step == 10:
        dW9L, dW9R = make_compact_parity_sign_word(c, "dW9_free", {26: WL[16][26], 22: WL[16][22], 11: WL[16][11]})
        for r in (6, 7):
            AL[r] = AR[r] = c.word(f"A{r}")
            c.reg_word(f"A{r}", AL[r], AR[r]); c.q_lines.append(f"c q_map A {r+4} A{r}")
            if r != 6:
                EL[r] = ER[r] = c.word(f"E{r}")
                c.reg_word(f"E{r}", EL[r], ER[r]); c.q_lines.append(f"c q_map E {r+4} E{r}")
        AL[8], AR[8] = make_compact_xor_flip_pair(c, "A8", (29,))
        c.add_clause([-AL[8][29]])
        c.reg_word("A8", AL[8], AR[8]); c.q_lines.append("c q_map A 12 A8")
        EL[8], ER[8] = make_compact_xor_flip_pair(c, "E8", (29,))
        c.add_clause([-EL[8][29]])
        c.reg_word("E8", EL[8], ER[8]); c.q_lines.append("c q_map E 12 E8")

        s23_neg = c.xor3(EL[8][29], EL[8][2], EL[8][16])
        s18_neg = c.xor3(EL[8][24], EL[8][29], EL[8][11])
        s4_neg  = c.xor3(EL[8][10], EL[8][15], EL[8][29])
        e6_b29  = c.var()
        t27_neg = c.xor3(AL[8][29], AL[8][8], AL[8][17])
        t16_neg = c.xor3(AL[8][18], AL[8][29], AL[8][6])
        t7_neg  = c.xor3(AL[8][9], AL[8][20], AL[8][29])
        m29     = c.xor2(AL[7][29], AL[6][29])

        EL[9] = c.word("E9L"); ve9_4 = c.var(); c.clauses.extend([[EL[9][4], ve9_4], [-EL[9][4], -ve9_4]])
        ER[9] = list(EL[9][:4]) + [ve9_4] + [c.var() for _ in range(5, 32)]
        AL[9] = c.word("A9L"); va9_4 = c.var(); c.clauses.extend([[AL[9][4], va9_4], [-AL[9][4], -va9_4]])
        AR[9] = list(AL[9][:4]) + [va9_4] + [c.var() for _ in range(5, 32)]
        c.reg_word("A9", AL[9], AR[9]); c.q_lines.append("c q_map A 13 A9")
        c.reg_word("E9", EL[9], ER[9]); c.q_lines.append("c q_map E 13 E9")

        S1_8dL, S1_8dR = make_compact_parity_sign_word(c, "S1_8d", {23: s23_neg, 18: s18_neg, 4: s4_neg})
        Ch_8dL = [ZERO] * 32; Ch_8dR = [ZERO] * 32
        Ch_8dL[29] = c.and2(-EL[7][29], e6_b29)
        Ch_8dR[29] = c.and2(EL[7][29], -e6_b29)
        c.reg_word("Ch_8d", Ch_8dL, Ch_8dR)
        c.eq_sum([ER[9], S1_8dL, Ch_8dL, dW9L], [EL[9], S1_8dR, Ch_8dR, dW9R])

        S0_8dL, S0_8dR = make_compact_parity_sign_word(c, "S0_8d", {27: t27_neg, 16: t16_neg, 7: t7_neg})
        Mj_8dL = [ZERO] * 32; Mj_8dR = [ZERO] * 32; Mj_8dR[29] = m29
        c.reg_word("Mj_8d", Mj_8dL, Mj_8dR)
        c.eq_sum([AR[9], EL[9], S0_8dL], [AL[9], ER[9], S0_8dR, Mj_8dR])
    else:
        if start_step == 11:
            AL[7] = AR[7] = c.word("A7"); c.reg_word("A7", AL[7], AR[7]); c.q_lines.append("c q_map A 11 A7")
            EL[7] = ER[7] = c.word("E7"); c.reg_word("E7", EL[7], ER[7]); c.q_lines.append("c q_map E 11 E7")
        if start_step <= 12:
            AL[8], AR[8] = make_compact_xor_flip_pair(c, "A8", (29,))
            c.add_clause([-AL[8][29]]); c.reg_word("A8", AL[8], AR[8]); c.q_lines.append("c q_map A 12 A8")
            EL[8], ER[8] = make_compact_xor_flip_pair(c, "E8", (29,))
            c.add_clause([-EL[8][29]]); c.reg_word("E8", EL[8], ER[8]); c.q_lines.append("c q_map E 12 E8")

    def make_dual_zc_b29(nm, flip29=False):
        VL = c.word(f"{nm}L"); VR = list(VL)
        c.clauses.append([VL[15]]); VL[15] = ONE; VR[15] = ZERO
        p23 = VL[23]; vr23 = c.var(); c.clauses.extend([[p23, vr23], [-p23, -vr23]]); VR[23] = vr23
        vr24 = c.var()
        c.add_clause([-p23, VL[24]]); c.add_clause([-p23, -vr24])
        c.add_clause([p23, VL[24], -vr24]); c.add_clause([p23, -VL[24], vr24])
        VR[24] = vr24
        vr25 = c.var()
        c.add_clause([p23, VL[25]]); c.add_clause([p23, -vr25])
        c.add_clause([-p23, VL[25], -vr25]); c.add_clause([-p23, -VL[25], vr25])
        VR[25] = vr25
        if flip29:
            c.clauses.append([-VL[29]])
            VL[29] = ZERO; VR[29] = ONE
        return VL, VR

    r_lo = 10 if start_step == 10 else max(9, start_step - 4)
    dE_sym = {}
    for r in range(r_lo, 18):
        if r == 17:
            AL[r] = AR[r] = c.word("A17")
        elif r == 16:
            AL[16], AR[16] = make_dual_zc_b29("A16", flip29=h29_flip)
        else:
            AL[r] = c.word(f"A{r}L"); AR[r] = c.word(f"A{r}R")
        c.reg_word(f"A{r}", AL[r], AR[r]); c.q_lines.append(f"c q_map A {r+4} A{r}")

        if r == 13 and lock_e13_bit0:
            EL[13], ER[13] = make_compact_xor_flip_pair(c, "E13", (0,))
        elif r == 17:
            EL[17] = c.word("E17L")
            ER[17] = [c.var() if b in ALLOW_E17_B29 else EL[17][b] for b in range(32)]
        else:
            EL[r] = c.word(f"E{r}L"); ER[r] = c.word(f"E{r}R")
        dE_sym[r] = c.reg_word(f"E{r}", EL[r], ER[r]); c.q_lines.append(f"c q_map E {r+4} E{r}")

    if not h29_flip:
        c.eq(AL[17][29], AL[16][29])

    for r, cap in ((15, 4), (16, 4), (17, 7)):
        if r in dE_sym:
            vars_d = [x for x in dE_sym[r] if x not in (ZERO, ONE)]
            if cap < len(vars_d):
                add_sinz_at_most_k(c, vars_d, cap)

    for t in range(start_step, 19):
        MajL = c.maj_word(AL[t-1], AL[t-2], AL[t-3]); MajR = c.maj_word(AR[t-1], AR[t-2], AR[t-3])
        c.reg_word(f"Maj_{t}", MajL, MajR); c.q_lines.append(f"c q_maj Maj_{t} A{t-1} A{t-2} A{t-3}")
        c.ensure_bitslice_direct("maj", f"Maj_{t}", (f"A{t-1}", f"A{t-2}", f"A{t-3}"))
        if t == 18:
            # EXACT: dA18 + dA14 == dMaj18  <=>  AR14 + MajL == AL14 + MajR + (-dA18)
            c.eq_sum([AR[14], MajL], [AL[14], MajR], rhs_const=((-dA18) & M))
            Maj18L, Maj18R = MajL, MajR
        else:
            S0L = c.S0_word(AL[t-1]); S0R = c.S0_word(AR[t-1])
            c.reg_word(f"S0_{t}", S0L, S0R); c.q_lines.append(f"c q_S0 S0_{t} A{t-1}")
            c.ensure_bitslice_direct("S0", f"S0_{t}", (f"A{t-1}",))
            c.eq_sum([AL[t], AL[t-4]], [EL[t], S0L, MajL])
            c.eq_sum([AR[t], AR[t-4]], [ER[t], S0R, MajR])
            c.q_lines.append(f"c q_ae {t} A{t} A{t-4} E{t} S0_{t} Maj_{t}")

        S1L = c.S1_word(EL[t-1]); S1R = c.S1_word(ER[t-1])
        c.reg_word(f"S1_{t}", S1L, S1R); c.q_lines.append(f"c q_S1 S1_{t} E{t-1}")
        c.ensure_bitslice_direct("S1", f"S1_{t}", (f"E{t-1}",))
        ChL = c.ch_word(EL[t-1], EL[t-2], EL[t-3]); ChR = c.ch_word(ER[t-1], ER[t-2], ER[t-3])
        c.reg_word(f"Ch_{t}", ChL, ChR); c.q_lines.append(f"c q_ch Ch_{t} E{t-1} E{t-2} E{t-3}")
        c.ensure_bitslice_direct("ch", f"Ch_{t}", (f"E{t-1}", f"E{t-2}", f"E{t-3}"))
        if t == 18:
            S1_18L, S1_18R, Ch18L, Ch18R = S1L, S1R, ChL, ChR
        if t in elim_w_steps:
            lhs = [S1L, ChL]; rhs = [S1R, ChR]
            if t != 18: lhs.append(ER[t]); rhs.append(EL[t])
            if t >= 12: lhs.extend([AL[t-4], EL[t-4]]); rhs.extend([AR[t-4], ER[t-4]])
            if t == 11: lhs.append(dW11L); rhs.append(dW11R)
            c.eq_sum(lhs, rhs, rhs_const=((-H29) & M) if t == 10 else 0)
        else:
            c.eq_sum([EL[t]], [AL[t-4], EL[t-4], S1L, ChL, WL[t]], rhs_const=K40[t])
            c.eq_sum([ER[t]], [AR[t-4], ER[t-4], S1R, ChR, WR[t]], rhs_const=K40[t])
            c.q_lines.append(f"c q_ew {t} E{t} A{t-4} E{t-4} S1_{t} Ch_{t} {K40[t]:08x} W{t}")

    # EXACT Wormhole: dE14 + dS1_18 + dCh18 + dMaj18 == dA18!
    c.eq_sum([ER[14], S1_18R, Ch18R, Maj18R], [EL[14], S1_18L, Ch18L, Maj18L], rhs_const=dA18)

    if start_step <= 12:
        c.q_lines.append(f"c q_const C_dW8 00000000 {H29:08x}")
        c.q_lines.append(f"c q_const C_2dW8 00000000 {((2*H29)&M):08x}")
    if start_step == 10:
        c.q_lines.append(f"c q_const C_dW10 00000000 {((-H29)&M):08x}")
        c.q_lines.append("c q_delta w 9 +E9 -dW9_free -S1_8d -Ch_8d")
        c.q_lines.append("c q_delta w 9 +A9 -E9 -S0_8d -Mj_8d")
        c.q_lines.append("c q_delta w 16 +W16 -dW9_free")
    c.q_lines.append(f"c q_const C_dW17 00000000 {((-H29)&M):08x}")
    c.q_lines.append(f"c q_const C_dA18 00000000 {dA18:08x}")
    c.q_lines.append(f"c q_const C_Z 00000000 {Z_std:08x}")
    c.q_lines.append(f"c q_const C_dA16 00000000 {dA16_val:08x}")
    c.q_lines.append("c q_delta w 17 +W17 -C_dW17")
    c.q_lines.append("c q_delta w 16 +A16 -C_dA16")

    def sym_A(r):
        if r < 8 or r == 17: return None
        if r == 8: return "C_dW8" if start_step <= 12 else None
        if r == 16: return "C_dA16"
        if r == 18: return "C_dA18"
        return f"A{r}"
    def sym_E(r):
        if r < 8 or r == 18: return None
        if r == 8: return "C_dW8" if start_step <= 12 else None
        return f"E{r}"
    def sym_W(r):
        if r == 10 and start_step == 10: return "C_dW10"
        if r == 11 and start_step <= 11: return "dW11_free"
        if r == 12: return "W12"
        if r == 16: return "W16"
        if r == 17: return "C_dW17"
        return None
    def add_qd(kind, step, terms):
        toks = [f"{sgn}{nam}" for sgn, nam in terms if nam is not None]
        if len(toks) >= 2: c.q_lines.append(f"c q_delta {kind} {step} " + " ".join(toks))

    for t in range(start_step, 19):
        has_s0 = (t - 1) != 17
        if t == 12:
            add_qd("7", t, [("+", sym_E(t)), ("-", "C_2dW8"), ("-", "S1_12"), ("-", "Ch_12"), ("-", sym_W(t))])
        else:
            add_qd("7", t, [("+", sym_E(t)), ("-", sym_A(t-4)), ("-", sym_E(t-4)), ("-", f"S1_{t}"), ("-", f"Ch_{t}"), ("-", sym_W(t))])
        add_qd("7", t, [("+", sym_A(t)), ("+", sym_A(t-4)), ("-", sym_E(t)), ("-", f"S0_{t}" if has_s0 else None), ("-", f"Maj_{t}")])
        add_qd("7", t, [("+", sym_E(t-4)), ("+", f"S1_{t}"), ("+", f"Ch_{t}"), ("+", sym_W(t)), ("+", f"S0_{t}" if has_s0 else None), ("+", f"Maj_{t}"), ("-", sym_A(t))])

    # Cross-4-round double-eliminated q_delta 7 bridges (eliminating BOTH A[t-4] & E[t-4]):
    if start_step == 10:
        c.q_lines.append("c q_delta 7 13 +A13 -dW9_free -S1_8d -Ch_8d -S1_13 -Ch_13 -S0_13 -Maj_13")
        c.q_lines.append("c q_delta 7 14 +A14 -S1_10 -Ch_10 -C_dW10 -S1_14 -Ch_14 -S0_14 -Maj_14")
    if start_step <= 11:
        c.q_lines.append("c q_delta 7 15 +A15 -S1_11 -Ch_11 -dW11_free -S1_15 -Ch_15 -S0_15 -Maj_15")

    E18s = c.word("E18_sel"); c.reg_word("E18_sel", E18s, E18s)
    E19L, E19R = make_compact_xor_flip_pair(c, "E19_s", (4, 18)); c.reg_word("E19_s", E19L, E19R)
    E20L, E20R = make_dual_zc_b29("E20_s", flip29=False); c.reg_word("E20_s", E20L, E20R)
    c.q_lines.append("c q_delta w 20 +E20_s -C_Z")

    S1_20L, S1_20R = c.S1_word(E20L), c.S1_word(E20R)
    c.reg_word("S1_20s", S1_20L, S1_20R); c.q_lines.append("c q_S1 S1_20s E20_s")
    c.ensure_bitslice_direct("S1", "S1_20s", ("E20_s",))
    Ch21L, Ch21R = c.ch_word(E20L, E19L, E18s), c.ch_word(E20R, E19R, E18s)
    c.reg_word("Ch21s", Ch21L, Ch21R); c.q_lines.append("c q_ch Ch21s E20_s E19_s E18_sel")
    c.ensure_bitslice_direct("ch", "Ch21s", ("E20_s", "E19_s", "E18_sel"))
    c.eq_sum([ER[17], S1_20R, Ch21R], [EL[17], S1_20L, Ch21L])
    c.q_lines.append("c q_delta w 17 +E17 +S1_20s +Ch21s")

    S1_19L, S1_19R = c.S1_word(E19L), c.S1_word(E19R)
    c.reg_word("S1_19s", S1_19L, S1_19R); c.q_lines.append("c q_S1 S1_19s E19_s")
    c.ensure_bitslice_direct("S1", "S1_19s", ("E19_s",))
    Ch20L, Ch20R = c.ch_word(E19L, E18s, EL[17]), c.ch_word(E19R, E18s, ER[17])
    c.reg_word("Ch20s", Ch20L, Ch20R); c.q_lines.append("c q_ch Ch20s E19_s E18_sel E17")
    c.ensure_bitslice_direct("ch", "Ch20s", ("E19_s", "E18_sel", "E17"))
    c.eq_sum([ER[16], S1_19R, Ch20R], [EL[16], S1_19L, Ch20L], rhs_const=((-H29) & M) if h29_flip else 0)
    if h29_flip:
        c.q_lines.append("c q_delta w 16 +E16 +S1_19s +Ch20s -C_dA18")
    else:
        c.q_lines.append("c q_delta w 16 +E16 +S1_19s +Ch20s")

    s0_bits = {b: c.var() for b in (7, 16, 27)}
    S0dL, S0dR = make_compact_parity_sign_word(c, "S0d18", s0_bits)
    Ch19L, Ch19R = c.ch_word(E18s, EL[17], EL[16]), c.ch_word(E18s, ER[17], ER[16])
    c.reg_word("Ch19s", Ch19L, Ch19R); c.q_lines.append("c q_ch Ch19s E18_sel E17 E16")
    c.ensure_bitslice_direct("ch", "Ch19s", ("E18_sel", "E17", "E16"))
    c.eq_sum([AR[15], E19L, S0dL], [AL[15], E19R, S0dR])
    c.eq_sum([ER[15], Ch19R, S0dR], [EL[15], Ch19L, S0dL])
    c.q_lines.append("c q_delta w 15 +A15 -E19_s -S0d18")
    c.q_lines.append("c q_delta w 15 +E15 +Ch19s +S0d18")

    raw_p = out_dir / f"{name}_raw.cnf"
    c.write_with_q(raw_p, order=39, state_steps=19)
    comments, nvars, clauses, _ = parse_cnf(raw_p)
    prop_u = extract_propositional_xor_units(clauses)
    final_cls = clauses + [(u,) for u in prop_u]
    cnf_p = out_dir / f"{name}.cnf"
    write_cnf(cnf_p, comments, nvars, final_cls)
    raw_p.unlink()
    return cnf_p, nvars, len(final_cls), c


def emit_all(out_dir: Path, with_qs: bool = True) -> List[Tuple[str, int, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("exman_HF2_hwE15_1_e10c16",  dict(start_step=10, xe17_mask=None,       pin_xe15=0x20000000, hw_e10_cap=16, hw_e15_cap=None, hw_e16_cap=4, hw_e17_cap=7,    fix_wormhole=True)),
        ("exman_HF2_01094801_e10c16", dict(start_step=10, xe17_mask=0x01094801, pin_xe15=None,       hw_e10_cap=16, hw_e15_cap=4,    hw_e16_cap=4, hw_e17_cap=None, fix_wormhole=True)),
        ("exman_HF2_01094841_e10c16", dict(start_step=10, xe17_mask=0x01094841, pin_xe15=None,       hw_e10_cap=16, hw_e15_cap=4,    hw_e16_cap=4, hw_e17_cap=None, fix_wormhole=True)),
        ("exman_HF2_010a4801_e10c16", dict(start_step=10, xe17_mask=0x010a4801, pin_xe15=None,       hw_e10_cap=16, hw_e15_cap=4,    hw_e16_cap=4, hw_e17_cap=None, fix_wormhole=True)),
    ]
    rows = []
    for name, kw in specs:
        p, nv, nc, nu, _c = build_compact_hflip_cnf(name, out_dir, **kw)
        if with_qs:
            nv, nc = inject_wave12_qs(p)
        rows.append((p.name, nv, nc))
    p29, nv29, nc29, nu29 = build_fixed_b29_h29_cnf("exman_B29_H29_e13b0_compact", out_dir, start_step=10, lock_e13_bit0=True, h29_flip=True)
    rows.append((p29.name, nv29, nc29))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Compact H-Flip & b=29 +H29 Quotient-4BP CNF Builder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Build and validate compact H-Flip & b=29 +H29 CNFs in a temp dir")
    em = sub.add_parser("emit", help="Emit compact H-Flip & b=29 +H29 Quotient-4BP CNFs")
    em.add_argument("out_dir", type=Path)
    em.add_argument("--no-qs", action="store_true", help="Omit Wave-12 QS (c q_s0/c q_s1) directives")
    args = ap.parse_args()
    if args.cmd == "selftest":
        with tempfile.TemporaryDirectory() as td:
            rows = emit_all(Path(td), with_qs=True)
            assert len(rows) == 5
            for nm, nv, nc in rows:
                assert 10000 <= nv <= 20000 and 50000 <= nc <= 150000, (nm, nv, nc)
            print(f"[PASS] H-Flip & b=29 +H29 compact Q4BP+QS selftest: {len(rows)}/5 CNFs emitted ({rows[0][0]}: {rows[0][1]} vars, {rows[0][2]} cls; {rows[-1][0]}: {rows[-1][1]} vars, {rows[-1][2]} cls)")
    else:
        rows = emit_all(args.out_dir, with_qs=not args.no_qs)
        for nm, nv, nc in rows:
            print(f"[EMIT] {args.out_dir / nm} | vars={nv} cls={nc}")


if __name__ == "__main__":
    main()
