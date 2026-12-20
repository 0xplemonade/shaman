#!/usr/bin/env python3
"""
Exact DIMACS CNF generator for the FUSE-R (41R/42R/43R/44R) rounds tp..tp+4
base core, compatible with shaman v1 Fiber Oracle ABI (c fiber_meta /
c fiber_trunk / c fiber_trigger).

Base-core round window: tp = kick - 11 .. tp + 4 = kick - 7
  - 41R (FUSE-28): R=41, p=4, tn=12, tp=15, kick=26 -> rounds 15..19
  - 42R (FUSE-29): R=42, p=5, tn=13, tp=16, kick=27 -> rounds 16..20
  - 43R (FUSE-30): R=43, p=6, tn=14, tp=17, kick=28 -> rounds 17..21
  - 44R (FUSE-31): R=44, p=7, tn=15, tp=18, kick=29 -> rounds 18..22

Credits:
  Jeremy Benisek (CyberAxe @Jbenisek) & HashSmash / co-op team
  (Dariia Porechna @dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028,
   Lamb @lamb356, et al.), AIMind, Li-Liu-Wang, Mendel-Nad-Schlaeffer.
"""
import argparse, json, sys
from pathlib import Path

M32 = 0xFFFFFFFF

def _primes(k):
    out, c = [], 2
    while len(out) < k:
        if all(c % p for p in out): out.append(c)
        c += 1
    return out

def _icbrt(n):
    lo, hi = 0, 1 << ((n.bit_length() // 3) + 2)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid * mid * mid <= n: lo = mid
        else: hi = mid - 1
    return lo

K = [_icbrt(p << 96) & M32 for p in _primes(64)]

def rotr(x, n): return ((x >> n) | (x << (32 - n))) & M32
def S0(x): return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)
def S1(x): return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)
def s0(x): return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
def s1(x): return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)
def Ch(e, f, g): return (e & f) ^ ((~e & M32) & g)
def Maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)
def u32(x): return x & M32

# Named presets (public differential kernel constants only — ZERO CV/M1/M2 reuse).
PRESETS = {
    "41r": dict(
        rounds=41, p=4, kick=26,
        dk=0x00fe07e0, xe=0x01060860,
        dw_tn=0x80000000, dw_tn1=0x10ffe000, dw_tn2=0xfb0007e0, dw_tn3=0xc2620034,
        label="FUSE-28_41R",
    ),
    "42r": dict(
        rounds=42, p=5, kick=27,
        dk=0xe07ffc08, xe=0x21800418,
        dw_tn=0x00020000, dw_tn1=0x7fffc400, dw_tn2=0x00800100, dw_tn3=0x0050fffe,
        label="FUSE-29_42R_R42_GOLD_M9",
    ),
    "42r_b12": dict(
        rounds=42, p=5, kick=27,
        # Exact H95-ROT13 carry mask: ctz(0xc10c0020) == ctz(0x3f03ffe0) == 5.
        # (Earlier draft had 0x000c10c0, ctz=6, which was carry-infeasible / instant UNSAT.)
        dk=0x3f03ffe0, xe=0xc10c0020,
        dw_tn=0x00001000, dw_tn1=0xfbfffde0, dw_tn2=0x00040008, dw_tn3=0x00000000,
        label="FUSE-29_42R_B12_ROT13",
    ),
    "43r_tmpl": dict(
        rounds=43, p=6, kick=28,
        dk=0xe07ffc08, xe=0x21800418,
        dw_tn=0x00020000, dw_tn1=0x7fffc400, dw_tn2=0x00800100, dw_tn3=0x00000000,
        label="FUSE-30_43R_TEMPLATE",
    ),
    "44r_tmpl": dict(
        rounds=44, p=7, kick=29,
        dk=0xe07ffc08, xe=0x21800418,
        dw_tn=0x00020000, dw_tn1=0x7fffc400, dw_tn2=0x00800100, dw_tn3=0x00000000,
        label="FUSE-31_44R_TEMPLATE",
    ),
}

class CnfBuilder:
    def __init__(self):
        self.nvars = 0
        self.clauses = []
        self._const = {}

    def new_var(self):
        self.nvars += 1
        return self.nvars

    def new_word(self):
        return [self.new_var() for _ in range(32)]

    def const_bit(self, b):
        b = 1 if b else 0
        if b not in self._const:
            v = self.new_var()
            self.clauses.append((v if b else -v,))
            self._const[b] = v
        return self._const[b]

    def const_word(self, val):
        return [self.const_bit((val >> i) & 1) for i in range(32)]

    def eq_bit(self, a, b):
        self.clauses.append((-a, b))
        self.clauses.append((a, -b))

    def eq_word(self, a, b):
        for i in range(32):
            self.eq_bit(a[i], b[i])

    def eq_const(self, w, val):
        for i in range(32):
            self.clauses.append((w[i] if ((val >> i) & 1) else -w[i],))

    def not_eq_const(self, w, val):
        self.clauses.append(tuple(-w[i] if ((val >> i) & 1) else w[i] for i in range(32)))

    def xor2(self, a, b):
        z = self.new_var()
        self.clauses.append((-a, -b, -z))
        self.clauses.append((a, b, -z))
        self.clauses.append((a, -b, z))
        self.clauses.append((-a, b, z))
        return z

    def xor3(self, a, b, c):
        z = self.new_var()
        for sa in (0, 1):
            for sb in (0, 1):
                for sc in (0, 1):
                    sz = sa ^ sb ^ sc
                    self.clauses.append((
                        -a if sa else a,
                        -b if sb else b,
                        -c if sc else c,
                        z if sz else -z,
                    ))
        return z

    def xor_const_word(self, a, cval):
        out = []
        for i in range(32):
            if (cval >> i) & 1:
                z = self.new_var()
                self.clauses.append((-a[i], -z))
                self.clauses.append((a[i], z))
                out.append(z)
            else:
                out.append(a[i])
        return out

    def xor_word(self, a, b):
        return [self.xor2(a[i], b[i]) for i in range(32)]

    def maj_bit(self, a, b, c):
        z = self.new_var()
        self.clauses.append((-a, -b, z))
        self.clauses.append((-a, -c, z))
        self.clauses.append((-b, -c, z))
        self.clauses.append((a, b, -z))
        self.clauses.append((a, c, -z))
        self.clauses.append((b, c, -z))
        return z

    def ch_bit(self, e, f, g):
        z = self.new_var()
        self.clauses.append((-e, -f, z))
        self.clauses.append((-e, f, -z))
        self.clauses.append((e, -g, z))
        self.clauses.append((e, g, -z))
        return z

    def maj_word(self, a, b, c):
        return [self.maj_bit(a[i], b[i], c[i]) for i in range(32)]

    def ch_word(self, e, f, g):
        return [self.ch_bit(e[i], f[i], g[i]) for i in range(32)]

    def rotr_word(self, w, n):
        return [w[(i + n) % 32] for i in range(32)]

    def shr_word(self, w, n):
        z = self.const_bit(0)
        return [w[i + n] if i + n < 32 else z for i in range(32)]

    def S0_word(self, x):
        a, b, c = self.rotr_word(x, 2), self.rotr_word(x, 13), self.rotr_word(x, 22)
        return [self.xor3(a[i], b[i], c[i]) for i in range(32)]

    def S1_word(self, x):
        a, b, c = self.rotr_word(x, 6), self.rotr_word(x, 11), self.rotr_word(x, 25)
        return [self.xor3(a[i], b[i], c[i]) for i in range(32)]

    def s0_word(self, x):
        a, b, c = self.rotr_word(x, 7), self.rotr_word(x, 18), self.shr_word(x, 3)
        return [self.xor3(a[i], b[i], c[i]) for i in range(32)]

    def s1_word(self, x):
        a, b, c = self.rotr_word(x, 17), self.rotr_word(x, 19), self.shr_word(x, 10)
        return [self.xor3(a[i], b[i], c[i]) for i in range(32)]

    def add2(self, a, b):
        out = []
        c = None
        for i in range(32):
            if c is None:
                s = self.xor2(a[i], b[i])
                if i < 31:
                    nc = self.new_var()
                    self.clauses.append((-a[i], -b[i], nc))
                    self.clauses.append((a[i], -nc))
                    self.clauses.append((b[i], -nc))
                    c = nc
            else:
                s = self.xor3(a[i], b[i], c)
                if i < 31:
                    c = self.maj_bit(a[i], b[i], c)
            out.append(s)
        return out

    def add2_const(self, a, cval):
        cw = self.const_word(cval)
        return self.add2(a, cw)

    def add_multi(self, ws):
        acc = ws[0]
        for w in ws[1:]:
            acc = self.add2(acc, w)
        return acc

    def sub2(self, a, b):
        # a - b = a + (~b) + 1
        nb = []
        for i in range(32):
            v = self.new_var()
            self.clauses.append((-b[i], -v))
            self.clauses.append((b[i], v))
            nb.append(v)
        out = []
        c = self.const_bit(1)
        for i in range(32):
            s = self.xor3(a[i], nb[i], c)
            if i < 31:
                c = self.maj_bit(a[i], nb[i], c)
            out.append(s)
        return out

    def neg_word(self, a):
        return self.sub2(self.const_word(0), a)

    def add_xor_eq_const(self, a, dval, xval):
        # Exact (a + dval) ^ a == xval mod 2^32 (forces exact carry structure).
        b = self.add2_const(a, dval)
        for i in range(32):
            xi = (xval >> i) & 1
            if xi:
                self.clauses.append((a[i], b[i]))
                self.clauses.append((-a[i], -b[i]))
            else:
                self.clauses.append((-a[i], b[i]))
                self.clauses.append((a[i], -b[i]))
        return b

def build_core_cnf(cfg, out_path, with_s1a=True, with_s1b=False, pin_witness_path=None, kat_mode=False,
                   free_em3=True, min_fertility=-999.0, extra_meta=None):
    R = cfg["rounds"]
    p = cfg["p"]
    kick = cfg["kick"]
    tn = kick - 14
    tp = kick - 11
    dk = cfg["dk"]
    xe = cfg["xe"]
    dw_tn = cfg["dw_tn"]
    dw_tn1 = cfg["dw_tn1"]
    dw_tn2 = cfg["dw_tn2"]
    dw_tn3 = cfg["dw_tn3"]

    cb = CnfBuilder()
    # 11 core role=cut words + 1 e_m3 word (role=free by default in harvest mode, or cut if requested).
    a_p3 = cb.new_word()
    a_p2 = cb.new_word()
    a_p1 = cb.new_word()
    a_p0 = cb.new_word()
    a_m1 = cb.new_word()
    a_m2 = cb.new_word()
    e_p2 = cb.new_word()
    e_p1 = cb.new_word()
    e_p0 = cb.new_word()
    e_m1 = cb.new_word()
    e_m2 = cb.new_word()
    e_m3 = cb.new_word()

    # C1 / rejoin mask: A2[tp+3] = A1[tp+3] + DK, A1[tp+3] ^ A2[tp+3] == xe
    a2_p3 = cb.add_xor_eq_const(a_p3, dk, xe)

    # C5 (round tp+4): X = T2(A1[tp+3], a_p2, a_p1) - T2(A2[tp+3], a_p2, a_p1), X != 0
    t2_1_p4 = cb.add2(cb.S0_word(a_p3), cb.maj_word(a_p3, a_p2, a_p1))
    t2_2_p4 = cb.add2(cb.S0_word(a2_p3), cb.maj_word(a2_p3, a_p2, a_p1))
    X = cb.sub2(t2_1_p4, t2_2_p4)
    cb.not_eq_const(X, 0)
    a2_p0 = cb.sub2(a_p0, X)
    e2_p0 = cb.add2(e_p0, X)

    # C4 (round tp+3): dMaj(a_p2, a_p1, A[tp]) == -DK; dCh(e_p2, e_p1, E[tp]) == 0
    m1_c4 = cb.maj_word(a_p2, a_p1, a_p0)
    m2_c4 = cb.maj_word(a_p2, a_p1, a2_p0)
    cb.eq_const(cb.sub2(m1_c4, m2_c4), u32(-dk))
    cb.eq_word(cb.ch_word(e_p2, e_p1, e_p0), cb.ch_word(e_p2, e_p1, e2_p0))

    # C3 (round tp+2): dMaj(a_p1, A[tp], a_m1) == 0; dCh(e_p1, E[tp], e_m1) == +DK
    cb.eq_word(cb.maj_word(a_p1, a_p0, a_m1), cb.maj_word(a_p1, a2_p0, a_m1))
    c1_c3 = cb.ch_word(e_p1, e_p0, e_m1)
    c2_c3 = cb.ch_word(e_p1, e2_p0, e_m1)
    cb.eq_const(cb.sub2(c1_c3, c2_c3), dk)
    # Exact round tp+2 state link: E[tp+2] = A[tp-2] + T1[tp+2] => a_m2 == e_p2 - (a_p2 - T2_p2).
    t2_p2_common = cb.add2(cb.S0_word(a_p1), cb.maj_word(a_p1, a_p0, a_m1))
    t1_p2_common = cb.sub2(a_p2, t2_p2_common)
    cb.eq_word(a_m2, cb.sub2(e_p2, t1_p2_common))

    # C2 (round tp+1): dS0(A[tp]) + dMaj(A[tp], a_m1, a_m2) == 0
    t2_1_c2 = cb.add2(cb.S0_word(a_p0), cb.maj_word(a_p0, a_m1, a_m2))
    t2_2_c2 = cb.add2(cb.S0_word(a2_p0), cb.maj_word(a2_p0, a_m1, a_m2))
    cb.eq_word(t2_1_c2, t2_2_c2)

    # S1_A (W[kick+6] = 0): exact algebraic link tying W1[tp+2] to dW[tp+1]!
    sc1 = cb.add2(cb.S1_word(e_p0), cb.ch_word(e_p0, e_m1, e_m2))
    sc2 = cb.add2(cb.S1_word(e2_p0), cb.ch_word(e2_p0, e_m1, e_m2))
    neg_dw_p1 = cb.sub2(sc1, sc2)
    if with_s1a:
        rhs_p2 = cb.add_multi([e_m2, cb.S1_word(e_p1), cb.ch_word(e_p1, e_p0, e_m1), cb.const_word(K[tp + 2])])
        w1_p2 = cb.sub2(t1_p2_common, rhs_p2)
        w2_p2 = cb.add2_const(w1_p2, dk)  # dW[tp+2] = -DK => W2 = W1 + DK
        ds0_p2 = cb.sub2(cb.s0_word(w1_p2), cb.s0_word(w2_p2))
        cb.eq_word(ds0_p2, neg_dw_p1)

    # S1_B (W[tp+3] = 0): exact algebraic link ds1(W[tp+1]) == -dW[tn-1] (couples e_m3!).
    if with_s1b:
        t1_p1_common = cb.sub2(a_p1, t2_1_c2)
        rhs_p1 = cb.add_multi([e_m3, sc1, cb.const_word(K[tp + 1])])
        w1_p1 = cb.sub2(t1_p1_common, rhs_p1)
        w2_p1 = cb.add2(w1_p1, neg_dw_p1)  # W2 = W1 - dW[tp+1] = W1 + neg_dw_p1
        ds1_p1 = cb.sub2(cb.s1_word(w1_p1), cb.s1_word(w2_p1))
        cb.eq_const(ds1_p1, u32(-dw_tn1))

    meta = [
        ("rounds", str(R)),
        ("p", str(p)),
        ("tn", str(tn)),
        ("tp", str(tp)),
        ("kick", str(kick)),
        ("dk", f"0x{dk:08x}"),
        ("xe", f"0x{xe:08x}"),
        ("dw_tn", f"0x{dw_tn:08x}"),
        ("dw_tn1", f"0x{dw_tn1:08x}"),
        ("dw_tn2", f"0x{dw_tn2:08x}"),
        ("dw_tn3", f"0x{dw_tn3:08x}"),
        ("with_s1a", "1" if with_s1a else "0"),
        ("strict_em3", "1" if (with_s1b or kat_mode) else "0"),
        ("kat_mode", "1" if kat_mode else "0"),
        ("min_fertility", f"{min_fertility:.4f}"),
        ("kernel_label", cfg["label"]),
    ]

    if pin_witness_path is not None:
        wj = json.load(open(pin_witness_path))
        assert int(wj["rounds"]) == R, f"witness rounds mismatch: {wj['rounds']} != {R}"
        def whex(hx, n): return [int(hx[8*i:8*i+8], 16) for i in range(n)]
        cv = whex(wj["cv"], 8)
        m1 = whex(wj["m1"], 16)
        m2 = whex(wj["m2"], 16)
        def sched(blk):
            w = list(blk)
            while len(w) < max(R, 16):
                i = len(w)
                w.append(u32(w[i-16] + s0(w[i-15]) + w[i-7] + s1(w[i-2])))
            return w
        def run(blk):
            w = sched(blk)
            a, b, c, d, e, f, g, h = cv
            A, E = {-1:a,-2:b,-3:c,-4:d}, {-1:e,-2:f,-3:g,-4:h}
            for t in range(R):
                t1 = u32(h + S1(e) + Ch(e, f, g) + K[t] + w[t])
                t2 = u32(S0(a) + Maj(a, b, c))
                h, g, f, e, d, c, b, a = g, f, e, u32(d + t1), c, b, a, u32(t1 + t2)
                A[t], E[t] = a, e
            return w, A, E
        w1, A1, E1 = run(m1)
        w2, A2, E2 = run(m2)
        assert u32(w1[kick] - w2[kick]) == dk
        assert (E1[kick - 4] ^ E2[kick - 4]) == xe
        cb.eq_const(a_p3, A1[tp + 3])
        cb.eq_const(a_p2, A1[tp + 2])
        cb.eq_const(a_p1, A1[tp + 1])
        cb.eq_const(a_p0, A1[tp])
        cb.eq_const(a_m1, A1[tp - 1])
        cb.eq_const(a_m2, A1[tp - 2])
        cb.eq_const(e_p2, E1[tp + 2])
        cb.eq_const(e_p1, E1[tp + 1])
        cb.eq_const(e_p0, E1[tp])
        cb.eq_const(e_m1, E1[tp - 1])
        cb.eq_const(e_m2, E1[tp - 2])
        cb.eq_const(e_m3, E1[tp - 3])
        if kat_mode:
            for i in range(8):
                meta.append((f"wit_cv{i}", f"0x{cv[i]:08x}"))
            for i in range(16):
                meta.append((f"wit_m1_{i}", f"0x{m1[i]:08x}"))
            for i in range(16):
                meta.append((f"wit_m2_{i}", f"0x{m2[i]:08x}"))

    if extra_meta:
        for kv in extra_meta:
            k, v = kv.split("=", 1)
            meta.append((k, v))

    role_em3 = " role=free" if free_em3 else " role=cut"
    lines = [f"c FUSE-R base-core CNF ({cfg['label']}, rounds {tp}..{tp+4}, kick={kick}, qt=14)"]
    for k, v in meta:
        lines.append(f"c fiber_meta {k} {v}")
    lines += [
        f"c fiber_trunk a_p3 W{a_p3[0]}",
        f"c fiber_trunk a_p2 W{a_p2[0]}",
        f"c fiber_trunk a_p1 W{a_p1[0]}",
        f"c fiber_trunk a_p0 W{a_p0[0]}",
        f"c fiber_trunk a_m1 W{a_m1[0]}",
        f"c fiber_trunk a_m2 W{a_m2[0]}",
        f"c fiber_trunk e_p2 W{e_p2[0]}",
        f"c fiber_trunk e_p1 W{e_p1[0]}",
        f"c fiber_trunk e_p0 W{e_p0[0]}",
        f"c fiber_trunk e_m1 W{e_m1[0]}",
        f"c fiber_trunk e_m2 W{e_m2[0]}",
        f"c fiber_trunk e_m3{role_em3} W{e_m3[0]}",
        "c fiber_trigger 0 a_p3",
        "c fiber_trigger 1 e_p2 e_p0",
        f"p cnf {cb.nvars} {len(cb.clauses)}",
    ]
    for cl in cb.clauses:
        lines.append(" ".join(str(l) for l in cl) + " 0")
    Path(out_path).write_text("\n".join(lines) + "\n")
    print(f"wrote {out_path}: nvars={cb.nvars} nclauses={len(cb.clauses)} (rounds {tp}..{tp+4}, with_s1a={with_s1a}, pin={pin_witness_path is not None}, kat={kat_mode})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="42r")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--p", type=int)
    ap.add_argument("--kick", type=int)
    ap.add_argument("--dk", type=lambda s: int(s, 0))
    ap.add_argument("--xe", type=lambda s: int(s, 0))
    ap.add_argument("--dw-tn", type=lambda s: int(s, 0))
    ap.add_argument("--dw-tn1", type=lambda s: int(s, 0))
    ap.add_argument("--dw-tn2", type=lambda s: int(s, 0))
    ap.add_argument("--dw-tn3", type=lambda s: int(s, 0))
    ap.add_argument("--no-s1a", action="store_true")
    ap.add_argument("--with-s1b", action="store_true")
    ap.add_argument("--pin-witness", default=None)
    ap.add_argument("--kat-mode", action="store_true")
    ap.add_argument("--cut-em3", action="store_true")
    ap.add_argument("--min-fertility", type=float, default=-999.0)
    ap.add_argument("--meta", action="append", default=[])
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    for fld in ("rounds", "p", "kick", "dk", "xe", "dw_tn", "dw_tn1", "dw_tn2", "dw_tn3"):
        val = getattr(args, fld)
        if val is not None:
            cfg[fld] = val
    build_core_cnf(
        cfg, args.output,
        with_s1a=not args.no_s1a,
        with_s1b=args.with_s1b,
        pin_witness_path=args.pin_witness,
        kat_mode=args.kat_mode,
        free_em3=not (args.cut_em3 or args.with_s1b),
        min_fertility=args.min_fertility,
        extra_meta=args.meta,
    )

if __name__ == "__main__":
    main()
