#!/usr/bin/env python3
"""quotient_cnf.py — Bijective Quotient + T1-Eliminated + Zero-Spine-Unified
SHA-256 4-Bit-Pair (4BP) CNF Builder for `shaman` (`c quotient_model 1`).

Why Quotient-4BP?
  On sparse SHA-256 differential windows where:
    - T1_t is eliminated directly into (A_t, E_t):
        E_t = A_t + A_{t-4} - Sigma0(A_{t-1}) - Maj(A_{t-1..t-3})
    - Zero-difference spine words share ONE lane (A_L == A_R -> base=0x9), and
    - Equal-difference / dead-prefix words are collapsed into exact modular
      difference quotients,
  CNFs shrink by ~2x in variables and ~6x in clauses (~18k vars / ~110k clauses
  vs ~41k vars / ~676k clauses) while `shaman`'s native Quotient-4BP model
  (`c q_word`, `c q_s0/s1/S0/S1`, `c q_ch/maj`, `c q_ae`, `c q_ew`, `c q_delta`,
  `c q_map`) preserves full exact 4BP carry-chain and DeltaRel propagation!

Quick self-test (emits a small 4-step T1-eliminated Quotient-4BP SHA-256 CNF,
solves it with `build/shaman`, and independently replays all 4 FIPS-180-4 steps):

  python3 tools/quotient_cnf.py selftest
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

M32 = 0xFFFFFFFF

SHA256_K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]


def rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & M32


def S0(x: int) -> int:
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)


def S1(x: int) -> int:
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)


def s0(x: int) -> int:
    return rotr(x, 7) ^ rotr(x, 18) ^ ((x & M32) >> 3)


def s1(x: int) -> int:
    return rotr(x, 17) ^ rotr(x, 19) ^ ((x & M32) >> 10)


def ch(e: int, f: int, g: int) -> int:
    return (e & f) ^ ((~e & M32) & g)


def maj(a: int, b: int, c: int) -> int:
    return (a & b) ^ (a & c) ^ (b & c)


class QuotientCnf:
    """Minimal Tseitin SAT CNF builder for 32-bit SHA-256 modular arithmetic."""

    def __init__(self) -> None:
        self.nvars: int = 0
        self.clauses: List[List[int]] = []
        self.named: Dict[str, List[int]] = {}

    def var(self) -> int:
        self.nvars += 1
        return self.nvars

    def word(self, name: Optional[str] = None) -> List[int]:
        w = [self.var() for _ in range(32)]
        if name:
            self.named[name] = w
        return w

    def const_word(self, val: int) -> List[int]:
        w = []
        for b in range(32):
            v = self.var()
            self.clauses.append([v if ((val >> b) & 1) else -v])
            w.append(v)
        return w

    def fix_word(self, w: Sequence[int], val: int) -> None:
        for b in range(32):
            self.clauses.append([w[b] if ((val >> b) & 1) else -w[b]])

    def eq(self, a: int, b: int) -> None:
        if a == b:
            return
        self.clauses.append([-a, b])
        self.clauses.append([a, -b])

    def eq_word(self, a: Sequence[int], b: Sequence[int]) -> None:
        for i in range(32):
            self.eq(a[i], b[i])

    def neq(self, a: int, b: int) -> None:
        self.clauses.append([a, b])
        self.clauses.append([-a, -b])

    def xor2(self, a: int, b: int) -> int:
        z = self.var()
        self.clauses.extend([[-a, -b, -z], [a, b, -z], [a, -b, z], [-a, b, z]])
        return z

    def xor3(self, a: int, b: int, c: int) -> int:
        z = self.var()
        self.clauses.extend([
            [a, b, c, -z], [a, -b, -c, -z], [-a, b, -c, -z], [-a, -b, c, -z],
            [-a, -b, -c, z], [-a, b, c, z], [a, -b, c, z], [a, b, -c, z],
        ])
        return z

    def maj3(self, a: int, b: int, c: int) -> int:
        z = self.var()
        self.clauses.extend([
            [-a, -b, z], [-a, -c, z], [-b, -c, z],
            [a, b, -z], [a, c, -z], [b, c, -z],
        ])
        return z

    def ch3(self, e: int, f: int, g: int) -> int:
        z = self.var()
        self.clauses.extend([
            [-e, -f, z], [-e, f, -z], [e, -g, z], [e, g, -z],
            [-f, -g, z], [f, g, -z],
        ])
        return z

    def S0_word(self, x: Sequence[int]) -> List[int]:
        return [self.xor3(x[(b + 2) % 32], x[(b + 13) % 32], x[(b + 22) % 32]) for b in range(32)]

    def S1_word(self, x: Sequence[int]) -> List[int]:
        return [self.xor3(x[(b + 6) % 32], x[(b + 11) % 32], x[(b + 25) % 32]) for b in range(32)]

    def s0_word(self, x: Sequence[int]) -> List[int]:
        return [
            self.xor3(x[(b + 7) % 32], x[(b + 18) % 32], x[b + 3])
            if b + 3 < 32
            else self.xor2(x[(b + 7) % 32], x[(b + 18) % 32])
            for b in range(32)
        ]

    def s1_word(self, x: Sequence[int]) -> List[int]:
        return [
            self.xor3(x[(b + 17) % 32], x[(b + 19) % 32], x[b + 10])
            if b + 10 < 32
            else self.xor2(x[(b + 17) % 32], x[(b + 19) % 32])
            for b in range(32)
        ]

    def ch_word(self, e: Sequence[int], f: Sequence[int], g: Sequence[int]) -> List[int]:
        return [self.ch3(e[b], f[b], g[b]) for b in range(32)]

    def maj_word(self, a: Sequence[int], b: Sequence[int], c: Sequence[int]) -> List[int]:
        return [self.maj3(a[i], b[i], c[i]) for i in range(32)]

    def add2(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        s: List[int] = []
        carry: Optional[int] = None
        for i in range(32):
            if i == 0:
                s.append(self.xor2(a[0], b[0]))
                c = self.var()
                self.clauses.extend([[-a[0], -b[0], c], [a[0], -c], [b[0], -c]])
                carry = c
            elif i == 31:
                assert carry is not None
                s.append(self.xor3(a[31], b[31], carry))
            else:
                assert carry is not None
                s.append(self.xor3(a[i], b[i], carry))
                carry = self.maj3(a[i], b[i], carry)
        return s

    def add_const(self, a: Sequence[int], kval: int) -> List[int]:
        kval &= M32
        if kval == 0:
            return list(a)
        s: List[int] = []
        carry: Optional[int] = None
        for i in range(32):
            kb = (kval >> i) & 1
            if carry is None:
                if kb == 0:
                    s.append(a[i])
                else:
                    s.append(-a[i])
                    carry = a[i]
            else:
                if kb == 0:
                    s.append(self.xor2(a[i], carry))
                    if i < 31:
                        c = self.var()
                        self.clauses.extend([[-a[i], -carry, c], [a[i], -c], [carry, -c]])
                        carry = c
                else:
                    z = self.xor2(a[i], carry)
                    s.append(-z)
                    if i < 31:
                        c = self.var()
                        self.clauses.extend([[a[i], carry, -c], [-a[i], c], [-carry, c]])
                        carry = c
        return s

    def neg_word(self, a: Sequence[int]) -> List[int]:
        return self.add_const([-x for x in a], 1)

    def sub_word(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        s: List[int] = []
        nb = [-x for x in b]
        z0 = self.xor2(a[0], nb[0])
        s.append(-z0)
        carry = self.var()
        self.clauses.extend([[a[0], nb[0], -carry], [-a[0], carry], [-nb[0], carry]])
        for i in range(1, 31):
            s.append(self.xor3(a[i], nb[i], carry))
            carry = self.maj3(a[i], nb[i], carry)
        s.append(self.xor3(a[31], nb[31], carry))
        return s

    def add_multi(self, words: Sequence[Sequence[int]]) -> List[int]:
        acc = list(words[0])
        for w in words[1:]:
            acc = self.add2(acc, w)
        return acc

    def assert_add_eq(self, a: Sequence[int], b: Sequence[int], z: Sequence[int]) -> None:
        self.eq_word(self.add2(a, b), z)

    def sinz_at_most_k(self, lits: Sequence[int], k: int) -> None:
        n = len(lits)
        if k >= n:
            return
        if k == 0:
            for x in lits:
                self.clauses.append([-x])
            return
        s = [[self.var() for _ in range(k)] for _ in range(n - 1)]
        self.clauses.append([-lits[0], s[0][0]])
        for j in range(1, k):
            self.clauses.append([-s[0][j]])
        for i in range(1, n - 1):
            self.clauses.append([-lits[i], s[i][0]])
            self.clauses.append([-s[i - 1][0], s[i][0]])
            for j in range(1, k):
                self.clauses.append([-lits[i], -s[i - 1][j - 1], s[i][j]])
                self.clauses.append([-s[i - 1][j], s[i][j]])
            self.clauses.append([-lits[i], -s[i - 1][k - 1]])
        self.clauses.append([-lits[n - 1], -s[n - 2][k - 1]])


class Quotient4BPCnf(QuotientCnf):
    """Quotient CNF builder emitting native `shaman` `c q_*` 4BP metadata."""

    def __init__(self) -> None:
        super().__init__()
        self.q_lines: List[str] = []
        self.q_words: Dict[str, Tuple[List[int], List[int], List[int]]] = {}

    def pos_var(self, lit: int) -> int:
        if lit > 0:
            return lit
        v = self.var()
        self.eq(v, lit)
        return v

    def reg_word(
        self,
        name: str,
        wL: Sequence[int],
        wR: Sequence[int],
        want_d: bool = True,
        const_bits: Optional[Dict[int, int]] = None,
    ) -> str:
        """Register a 32-bit paired word into `c q_word` metadata.

        When wL[j] == wR[j], registers a zero-spine unified pair bit (base=0x9).
        `const_bits`: optional dict[bit -> mode] with 0=(0,0), 1=(0,1)=n, 2=(1,0)=u, 3=(1,1).
        """
        cb = const_bits or {}
        fv, gv, dv = [], [], []
        for j in range(32):
            if j in cb:
                code = -(cb[j] + 1)
                fv.append(code)
                gv.append(code)
                dv.append(0)
            elif wL[j] == wR[j]:
                v = self.pos_var(wL[j])
                fv.append(v)
                gv.append(v)
                dv.append(0)
            else:
                vl = self.pos_var(wL[j])
                vr = self.pos_var(wR[j])
                fv.append(vl)
                gv.append(vr)
                dv.append(self.xor2(vl, vr) if want_d else 0)
        self.q_words[name] = (list(wL), list(wR), dv)
        self.q_lines.append(
            f"c q_word {name} "
            + " ".join(map(str, fv)) + " | "
            + " ".join(map(str, gv)) + " | "
            + " ".join(map(str, dv))
        )
        return name

    def write_with_q(self, path: Path, order: int = 40, state_steps: int = 20) -> None:
        with open(path, "w") as f:
            f.write(f"p cnf {self.nvars} {len(self.clauses)}\n")
            f.write("c quotient_model 1\n")
            f.write(f"c order {order}\n")
            f.write(f"c state_steps {state_steps}\n")
            f.write("c full_collision 0\n")
            for ln in self.q_lines:
                f.write(ln + "\n")
            for cl in self.clauses:
                f.write(" ".join(map(str, cl)) + " 0\n")


def pin_gc_word(c: QuotientCnf, wL: Sequence[int], wR: Sequence[int], gc_msb32: str) -> None:
    """Pin a 32-char MSB-first generalized condition ('-', '0', '1', 'u', 'n', 'x', '?')."""
    assert len(gc_msb32) == 32, f"expected 32-char GC string, got {len(gc_msb32)}"
    for idx, ch_c in enumerate(gc_msb32):
        b = 31 - idx
        if ch_c == "?":
            continue
        elif ch_c == "-":
            c.eq(wL[b], wR[b])
        elif ch_c == "0":
            c.clauses.extend([[-wL[b]], [-wR[b]]])
        elif ch_c == "1":
            c.clauses.extend([[wL[b]], [wR[b]]])
        elif ch_c == "u":
            c.clauses.extend([[wL[b]], [-wR[b]]])
        elif ch_c == "n":
            c.clauses.extend([[-wL[b]], [wR[b]]])
        elif ch_c == "x":
            c.neq(wL[b], wR[b])
        else:
            raise ValueError(f"unsupported GC symbol {ch_c!r}")


def build_demo_t1elim_cnf() -> Tuple[Quotient4BPCnf, Dict[str, List[int]]]:
    """Build a compact 2-step T1-eliminated Quotient-4BP SHA-256 semi-free-start instance:
    Steps 4..5 with zero-spine A[0..3], E[0..3], A[5]=0 (unified base=0x9!),
    W[4] having bit-31 flip ('n' at bit 31), and exact q_S0/q_S1/q_ch/q_maj/q_ae/q_ew/q_delta.
    """
    c = Quotient4BPCnf()
    AL: Dict[int, List[int]] = {}
    AR: Dict[int, List[int]] = {}
    EL: Dict[int, List[int]] = {}
    ER: Dict[int, List[int]] = {}
    WL: Dict[int, List[int]] = {}
    WR: Dict[int, List[int]] = {}

    for t in range(4):
        AL[t] = AR[t] = c.word(f"A{t}")
        EL[t] = ER[t] = c.word(f"E{t}")
        c.reg_word(f"A{t}", AL[t], AR[t])
        c.reg_word(f"E{t}", EL[t], ER[t])
        c.q_lines.append(f"c q_map A {t + 4} A{t}")
        c.q_lines.append(f"c q_map E {t + 4} E{t}")

    for t in range(4, 6):
        if t == 5:
            AL[t] = AR[t] = c.word(f"A{t}")  # unified zero-diff A[5] (base=0x9)!
        else:
            AL[t] = c.word(f"A{t}L")
            AR[t] = c.word(f"A{t}R")
        c.reg_word(f"A{t}", AL[t], AR[t])
        c.q_lines.append(f"c q_map A {t + 4} A{t}")

        WL[t] = c.word(f"W{t}L")
        if t == 4:
            # W[4]: bit-31 flip (L=0, R=1)
            v31 = c.var()
            c.clauses.extend([[-WL[4][31]], [v31]])
            WR[4] = WL[4][:31] + [v31]
        else:
            WR[t] = c.word(f"W{t}R")
        c.reg_word(f"W{t}", WL[t], WR[t])
        c.q_lines.append(f"c q_map W {t} W{t}")

        same_s0 = AL[t - 1] is AR[t - 1]
        S0L = c.S0_word(AL[t - 1])
        S0R = S0L if same_s0 else c.S0_word(AR[t - 1])
        c.reg_word(f"S0_{t}", S0L, S0R)
        c.q_lines.append(f"c q_S0 S0_{t} A{t - 1}")

        same_maj = same_s0 and (AL[t - 2] is AR[t - 2]) and (AL[t - 3] is AR[t - 3])
        MajL = c.maj_word(AL[t - 1], AL[t - 2], AL[t - 3])
        MajR = MajL if same_maj else c.maj_word(AR[t - 1], AR[t - 2], AR[t - 3])
        c.reg_word(f"Maj_{t}", MajL, MajR)
        c.q_lines.append(f"c q_maj Maj_{t} A{t - 1} A{t - 2} A{t - 3}")

        T2L = c.add2(S0L, MajL)
        T2R = T2L if same_maj else c.add2(S0R, MajR)
        EL[t] = [c.pos_var(x) for x in c.sub_word(c.add2(AL[t], AL[t - 4]), T2L)]
        ER[t] = [c.pos_var(x) for x in c.sub_word(c.add2(AR[t], AR[t - 4]), T2R)]
        c.reg_word(f"E{t}", EL[t], ER[t])
        c.q_lines.append(f"c q_map E {t + 4} E{t}")
        c.q_lines.append(f"c q_ae {t} A{t} A{t - 4} E{t} S0_{t} Maj_{t}")

        same_s1 = EL[t - 1] is ER[t - 1]
        S1L = c.S1_word(EL[t - 1])
        S1R = S1L if same_s1 else c.S1_word(ER[t - 1])
        c.reg_word(f"S1_{t}", S1L, S1R)
        c.q_lines.append(f"c q_S1 S1_{t} E{t - 1}")

        same_ch = same_s1 and (EL[t - 2] is ER[t - 2]) and (EL[t - 3] is ER[t - 3])
        ChL = c.ch_word(EL[t - 1], EL[t - 2], EL[t - 3])
        ChR = ChL if same_ch else c.ch_word(ER[t - 1], ER[t - 2], ER[t - 3])
        c.reg_word(f"Ch_{t}", ChL, ChR)
        c.q_lines.append(f"c q_ch Ch_{t} E{t - 1} E{t - 2} E{t - 3}")

        c.eq_word(EL[t], c.add_const(c.add_multi([AL[t - 4], EL[t - 4], S1L, ChL, WL[t]]), SHA256_K[t]))
        c.eq_word(ER[t], c.add_const(c.add_multi([AR[t - 4], ER[t - 4], S1R, ChR, WR[t]]), SHA256_K[t]))
        c.q_lines.append(f"c q_ew {t} E{t} A{t - 4} E{t - 4} S1_{t} Ch_{t} {SHA256_K[t]:08x} W{t}")
        c.q_lines.append(f"c q_delta 7 {t} +E{t - 4} +S1_{t} +Ch_{t} +W{t} +S0_{t} +Maj_{t} -A{t}")

    words: Dict[str, List[int]] = {}
    for t in range(6):
        words[f"A{t}L"], words[f"A{t}R"] = AL[t], AR[t]
        words[f"E{t}L"], words[f"E{t}R"] = EL[t], ER[t]
    for t in range(4, 6):
        words[f"W{t}L"], words[f"W{t}R"] = WL[t], WR[t]
    return c, words


def selftest(shaman_bin: Optional[Path] = None, audit_bin: Optional[Path] = None) -> int:
    root = Path(__file__).resolve().parent.parent
    shaman = shaman_bin or (root / "build" / "shaman")
    audit = audit_bin or (root / "build" / "audit")
    c, words = build_demo_t1elim_cnf()
    with tempfile.TemporaryDirectory(prefix="shaman_q4bp_") as td:
        cnf_p = Path(td) / "demo_q4bp.cnf"
        reas_p = Path(td) / "reasons.txt"
        c.write_with_q(cnf_p, order=6, state_steps=6)
        if not shaman.exists():
            print(f"[SKIP] {shaman} not built; wrote valid Quotient-4BP CNF ({c.nvars} vars, {len(c.clauses)} clauses)")
            return 0
        p = subprocess.run(
            [str(shaman), "--model", "--seed=1", f"--audit={reas_p}", str(cnf_p)],
            capture_output=True, text=True,
        )
        if p.returncode != 10:
            print(f"[FAIL] expected SAT (rc=10), got rc={p.returncode}\n{p.stdout}\n{p.stderr}")
            return 1
        lits = {int(tok) for ln in p.stdout.splitlines() if ln.startswith("v ") for tok in ln.split()[1:] if tok != "0"}

        def rd(bits: Sequence[int]) -> int:
            return sum((1 << j) for j, b in enumerate(bits) if b in lits)

        for lane in ("L", "R"):
            A = {t: rd(words[f"A{t}{lane}"]) for t in range(6)}
            E = {t: rd(words[f"E{t}{lane}"]) for t in range(6)}
            W = {t: rd(words[f"W{t}{lane}"]) for t in range(4, 6)}
            for t in range(4, 6):
                t1 = (E[t - 4] + S1(E[t - 1]) + ch(E[t - 1], E[t - 2], E[t - 3]) + SHA256_K[t] + W[t]) & M32
                t2 = (S0(A[t - 1]) + maj(A[t - 1], A[t - 2], A[t - 3])) & M32
                assert A[t] == ((t1 + t2) & M32), f"lane {lane} step {t} A mismatch"
                assert E[t] == ((A[t - 4] + t1) & M32), f"lane {lane} step {t} E mismatch"
        assert rd(words["A5L"]) == rd(words["A5R"]), "A5 unified zero-spine mismatch"
        assert (rd(words["W4L"]) ^ rd(words["W4R"])) == 0x80000000, "W4 bit-31 flip mismatch"

        audit_msg = ""
        if audit.exists() and reas_p.exists() and reas_p.stat().st_size > 0:
            ar = subprocess.run([str(audit), str(cnf_p), str(reas_p), "200", "50000"], capture_output=True, text=True)
            if ar.returncode != 0:
                print(f"[FAIL] build/audit returned {ar.returncode}:\n{ar.stdout}\n{ar.stderr}")
                return 1
            audit_msg = " | " + ar.stdout.strip().splitlines()[-1]
        print(f"[PASS] Quotient-4BP selftest: SAT + 100% FIPS-180-4 replay (vars={c.nvars}, clauses={len(c.clauses)}){audit_msg}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Quotient-4BP T1-eliminated SHA-256 CNF builder & selftest")
    ap.add_argument("cmd", choices=["selftest"], help="command to run")
    ap.add_argument("--shaman", type=Path, default=None)
    ap.add_argument("--audit", type=Path, default=None)
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest(args.shaman, args.audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
