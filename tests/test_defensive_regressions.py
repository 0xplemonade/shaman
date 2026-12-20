#!/usr/bin/env python3
"""Defensive regression & positive-control test suite for shaman tools.

Covers:
  - Token-stream DIMACS parsing (preserves empty clauses & multi-line clauses, rejects unterminated/OOB literals)
  - Constant-code validation in Wave-12 QS annotation injector (rejects -1..-4 lane codes)
  - Strict DIMACS model parsing in lift_dc_pruned (rejects UNSAT, missing status, contradictory assignments, lit==0)
  - Zero-hit safe formatting in sha2_tail_auditor (no ValueError: math domain error)
  - Positive-control end-to-end check on compact_q4bp_cnf + shaman binary (when built):
    verifies c q_const sign convention (00000000 val for R-L=+val) produces 0 not implied and never false-UNSATs
    a valid witness.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "blake3"))

import add_gac_kyz_to_t1b as GAC_KYZ  # noqa: E402
import add_s17_ge_2k_v2 as S17V2  # noqa: E402
import add_wave12_qs_annotations as A  # noqa: E402
import compact_q4bp_cnf as C  # noqa: E402
import filter_dpll_spines as FSP  # noqa: E402
import lift_dc_pruned as L  # noqa: E402
import sha2_tail_auditor as TA  # noqa: E402
import shaman_r3_builder as B3R3  # noqa: E402


class TestDefensiveRegressions(unittest.TestCase):
    def test_parse_cnf_preserves_empty_and_multiline_clauses(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            f_empty = tdp / "empty.cnf"
            f_empty.write_text("p cnf 2 1\n0\n")
            _, nv1, cls1, _ = C.parse_cnf(f_empty)
            _, nv2, cls2, _, _ = A.parse_cnf(f_empty)
            self.assertEqual((nv1, cls1), (2, [()]))
            self.assertEqual((nv2, cls2), (2, [()]))

            f_ml = tdp / "multiline.cnf"
            f_ml.write_text("p cnf 3 2\n1\n-2 0 3 -1 0\n")
            _, _, cls_ml1, _ = C.parse_cnf(f_ml)
            _, _, cls_ml2, _, _ = A.parse_cnf(f_ml)
            self.assertEqual(cls_ml1, [(1, -2), (3, -1)])
            self.assertEqual(cls_ml2, [(1, -2), (3, -1)])

            f_ut = tdp / "unterm.cnf"
            f_ut.write_text("p cnf 2 1\n1 -2\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_ut)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_ut)

            f_oob = tdp / "oob.cnf"
            f_oob.write_text("p cnf 2 1\n1 9 0\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_oob)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_oob)

            f_dup = tdp / "dup_hdr.cnf"
            f_dup.write_text("p cnf 4 1\n4 0\np cnf 1 1\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_dup)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_dup)

            f_cnt = tdp / "cnt_mismatch.cnf"
            f_cnt.write_text("p cnf 2 2\n1 0\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_cnt)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_cnt)

            f_neg_hdr = tdp / "neg_hdr.cnf"
            f_neg_hdr.write_text("p cnf -1 0\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_neg_hdr)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_neg_hdr)

            f_under = tdp / "under.cnf"
            f_under.write_text("p cnf 10 1\n1_0 0\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_under)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_under)

            f_pct = tdp / "pct_extra.cnf"
            f_pct.write_text("p cnf 2 1\n1 0\n%extra\n-1 0\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_pct)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_pct)

            f_bad_const = tdp / "bad_const.cnf"
            f_bad_const.write_text("c q_const C_Z\np cnf 2 1\n1 0\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_bad_const)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_bad_const)

            f_tab_qw = tdp / "tab_qw.cnf"
            bad_lane = " ".join(["9"] + ["1"] * 31)
            ok_lane = " ".join(["1"] * 32)
            f_tab_qw.write_text(f"c\tq_word X {bad_lane} | {ok_lane} | {ok_lane}\np cnf 2 1\n1 0\n")
            with self.assertRaises(ValueError):
                C.parse_cnf(f_tab_qw)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_tab_qw)

            f_dup_qw = tdp / "dup_qw.cnf"
            f_dup_qw.write_text(
                f"c q_word X {bad_lane} | {ok_lane} | {ok_lane}\n"
                f"c q_word X {ok_lane} | {ok_lane} | {ok_lane}\n"
                "p cnf 2 1\n1 0\n"
            )
            with self.assertRaises(ValueError):
                C.parse_cnf(f_dup_qw)
            with self.assertRaises(ValueError):
                A.parse_cnf(f_dup_qw)

    def test_wave12_annotator_rejects_negative_const_codes(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            lanes = " ".join(["-2"] * 32)
            z32 = " ".join(["0"] * 32)
            f_neg = tdp / "neg.cnf"
            f_neg.write_text(
                f"c q_word W12 {lanes} | {lanes} | {z32}\n"
                f"c q_word W16 {lanes} | {lanes} | {z32}\n"
                f"c q_word W17 {lanes} | {lanes} | {z32}\n"
                "p cnf 4 1\n1 0\n"
            )
            with self.assertRaises(ValueError):
                A.optimize_cnf(f_neg, tdp / "out.cnf")

    def test_lift_model_parser_fail_closed(self):
        for bad in (
            "s UNSATISFIABLE\nv 1 -2 0\n",
            "s UNKNOWN\nv 1 -2 0\n",
            "s NOT_SATISFIABLE\nv 1 -2 0\n",
            "s SATISFIABLE\ns UNKNOWN\nv 1 -2 0\n",
            "s SATISFIABLE\ns SATISFIABLE\nv 1 -2 0\n",
            "s SATISFIABLE EXTRA\nv 1 -2 0\n",
            "v 1 -2 0\n",
            "s SATISFIABLE\nv 2 -2 0\n",
            "s SATISFIABLE\ns\tUNSATISFIABLE\nv 1 0\n",
            "s SATISFIABLE\nv 1 0\nv\t-1 0\n",
            "s SATISFIABLE\nv 1 0 2\n",
            "s SATISFIABLE\nv 1 -2\n",
            "s SATISFIABLE\n",
            "s SATISFIABLE\nv 1_0 0\n",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                L.parse_dimacs_model(bad)
        with self.assertRaises(ValueError):
            L.decode_lit({1: True}, 0)
        with self.assertRaises(KeyError):
            L.decode_lit({}, 3)
        parsed = L.parse_dimacs_model("s SATISFIABLE\nv 1 -2 0\n")
        self.assertEqual(parsed, {1: True, 2: False})

    def test_tail_auditor_zero_hits_no_domain_error(self):
        preset0 = next(iter(TA.PRESETS.values()))
        TA.causal_verify_core(preset0, seed=0, n18=1, n25=1)

    def test_positive_control_q_const_sign_with_shaman(self):
        shaman_bin = ROOT / "build" / "shaman"
        if not shaman_bin.exists():
            self.skipTest("build/shaman not compiled in this environment")
        # Construct minimal quotient CNF checking c q_const C_Z 00000000 06020000
        # with X_L = 0x10000000, X_R = 0x16020000 => X_R - X_L == +0x06020000 == C_Z_R - C_Z_L!
        with tempfile.TemporaryDirectory() as td:
            cnf_p = Path(td) / "pos_qconst.cnf"
            xL_val = 0x10000000
            xR_val = (xL_val + 0x06020000) & 0xFFFFFFFF
            nv = 96
            L_vars = list(range(1, 33))
            R_vars = list(range(33, 65))
            D_vars = list(range(65, 97))
            clauses = []
            for j in range(32):
                bl = (xL_val >> j) & 1
                br = (xR_val >> j) & 1
                bd = bl ^ br
                clauses.append((L_vars[j] if bl else -L_vars[j],))
                clauses.append((R_vars[j] if br else -R_vars[j],))
                clauses.append((D_vars[j] if bd else -D_vars[j],))
                # Explicit 1-step XOR clauses for d = l ^ r
                a, b, z = L_vars[j], R_vars[j], D_vars[j]
                clauses.extend([(-a, -b, -z), (a, b, -z), (a, -b, z), (-a, b, z)])
            lines = [
                "c quotient_model 1",
                "c order 39",
                "c state_steps 22",
                "c full_collision 0",
                "c q_word X " + " ".join(map(str, L_vars)) + " | " + " ".join(map(str, R_vars)) + " | " + " ".join(map(str, D_vars)),
                "c q_const C_Z 00000000 06020000",
                "c q_delta E 10 +X -C_Z",
                f"p cnf {nv} {len(clauses)}",
            ]
            for cl in clauses:
                lines.append(" ".join(map(str, cl)) + " 0")
            cnf_p.write_text("\n".join(lines) + "\n")
            proc = subprocess.run(
                [str(shaman_bin), "--w-elim", "--time=30", str(cnf_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            out = proc.stdout + "\n" + proc.stderr
            self.assertEqual(proc.returncode, 10, f"Expected exit 10 (SAT), got rc={proc.returncode}:\n{out}")
            self.assertIsNotNone(re.search(r"\b0 not implied\b", out), f"Unexpected model-check failure:\n{out}")
            self.assertIsNotNone(re.search(r"(?m)^s SATISFIABLE$", proc.stdout), f"Missing exact SAT status:\n{out}")

    def test_zero_w_cross_sigma_19_identities_exact(self):
        M32 = 0xFFFFFFFF
        def rotr(x, n): return ((x >> n) | ((x << (32 - n)) & M32)) & M32
        def s0(x): return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
        def s1(x): return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)
        eqs = (
            [([1 + t, 29 + t], [t, 23 + t, 30 + t]) for t in range(2)]
            + [([2 + t, 17 + t, 21 + t], [18 + t, 22 + t]) for t in range(4)]
            + [([t, 6 + t, 17 + t], [1 + t, 22 + t, 26 + t]) for t in range(6)]
            + [([7 + t, 14 + t, 16 + t], [t, 4 + t, 15 + t]) for t in range(7)]
        )
        self.assertEqual(len(eqs), 19)
        test_xs = [1 << b for b in range(32)] + [0, 0xFFFFFFFF, 0x12345678, 0xDEADBEEF, 0x5A5A5A5A]
        for c0, c1 in eqs:
            for x in test_xs:
                y0, y1 = s0(x), s1(x)
                p = 0
                for b in c0:
                    p ^= (y0 >> b) & 1
                for b in c1:
                    p ^= (y1 >> b) & 1
                self.assertEqual(p, 0, f"Cross-sigma identity failed for s0={c0}, s1={c1}, x=0x{x:08x}")

    def test_derive_cross4_bridges_sign_safe(self):
        # Standard Track-1B / H-Flip sign convention (-dW11_free)
        cmts_std = [
            "c q_delta w 9 +E9 -dW9_free -S1_8d -Ch_8d",
            "c q_delta 7 10 +E10 -S1_10 -Ch_10 -C_dW10",
            "c q_delta 7 11 +E11 -S1_11 -Ch_11 -dW11_free",
            "c q_delta 7 13 +E9 +S1_13 +Ch_13 +S0_13 +Maj_13 -A13",
            "c q_delta 7 14 +E10 +S1_14 +Ch_14 +S0_14 +Maj_14 -A14",
            "c q_delta 7 15 +E11 +S1_15 +Ch_15 +S0_15 +Maj_15 -A15",
        ]
        syms_std = {
            "A13", "A14", "A15", "E9", "E10", "E11", "dW9_free", "S1_8d", "Ch_8d",
            "S1_10", "Ch_10", "C_dW10", "S1_11", "Ch_11", "dW11_free",
            "S1_13", "Ch_13", "S0_13", "Maj_13", "S1_14", "Ch_14", "S0_14", "Maj_14",
            "S1_15", "Ch_15", "S0_15", "Maj_15",
        }
        br_std = A.derive_cross4_bridges(cmts_std, syms_std)
        self.assertEqual(
            br_std,
            [
                "c q_delta 7 13 +A13 -dW9_free -S1_8d -Ch_8d -S1_13 -Ch_13 -S0_13 -Maj_13",
                "c q_delta 7 14 +A14 -S1_10 -Ch_10 -C_dW10 -S1_14 -Ch_14 -S0_14 -Maj_14",
                "c q_delta 7 15 +A15 -S1_11 -Ch_11 -dW11_free -S1_15 -Ch_15 -S0_15 -Maj_15",
            ],
        )
        # CH18-V5 sign convention (+s1_W16 instead of -dW11_free)
        cmts_ch18 = [
            "c q_delta 7 11 +E11 -S1_11 -Ch_11 +s1_W16",
            "c q_delta 7 15 +E11 +S1_15 +Ch_15 +S0_15 +Maj_15 -A15",
        ]
        syms_ch18 = {"A15", "E11", "S1_11", "Ch_11", "s1_W16", "S1_15", "Ch_15", "S0_15", "Maj_15"}
        self.assertEqual(
            A.derive_cross4_bridges(cmts_ch18, syms_ch18),
            ["c q_delta 7 15 +A15 -S1_11 -Ch_11 +s1_W16 -S1_15 -Ch_15 -S0_15 -Maj_15"],
        )

    def test_quotient_joint_delta_and_stride2_with_shaman(self):
        shaman_bin = ROOT / "build" / "shaman"
        if not shaman_bin.exists():
            self.skipTest("build/shaman not compiled in this environment")
        M32 = 0xFFFFFFFF
        def rotr(x, n): return ((x >> n) | ((x << (32 - n)) & M32)) & M32
        def s0(x): return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
        def s1(x): return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)
        with tempfile.TemporaryDirectory() as td:
            cnf_p = Path(td) / "pos_qs_s2.cnf"
            wL = 0x13579BDF
            wR = 0x2468ACE0
            y0L, y0R = s0(wL), s0(wR)
            y1L, y1R = s1(wL), s1(wR)
            nv = 0
            clauses = []
            def alloc_word():
                nonlocal nv
                L_ = list(range(nv + 1, nv + 33)); nv += 32
                R_ = list(range(nv + 1, nv + 33)); nv += 32
                D_ = list(range(nv + 1, nv + 33)); nv += 32
                for j in range(32):
                    a, b, z = L_[j], R_[j], D_[j]
                    clauses.extend([(-a, -b, -z), (a, b, -z), (a, -b, z), (-a, b, z)])
                return L_, R_, D_
            def encode_xor_sys(inL, inR, outL, outR, tap_fn):
                for j in range(32):
                    taps = tap_fn(j)
                    for src, dst in ((inL, outL[j]), (inR, outR[j])):
                        vs = [src[t] for t in taps]
                        if len(vs) == 2:
                            a, b = vs
                            clauses.extend([(-a, -b, -dst), (a, b, -dst), (a, -b, dst), (-a, b, dst)])
                        else:
                            a, b, c_ = vs
                            for sa in (-1, 1):
                                for sb in (-1, 1):
                                    for sc in (-1, 1):
                                        sz = -1 if ((sa > 0) ^ (sb > 0) ^ (sc > 0)) else 1
                                        clauses.append((sa * a, sb * b, sc * c_, sz * dst))
            WL, WR, WD = alloc_word()
            S0L, S0R, S0D = alloc_word()
            S1L, S1R, S1D = alloc_word()
            encode_xor_sys(WL, WR, S0L, S0R, A.s0_bit_taps)
            encode_xor_sys(WL, WR, S1L, S1R, A.s1_bit_taps)
            # Pin s0_W16 and s1_W16 to exact outputs, leave W16 completely free!
            for j in range(32):
                clauses.append((S0L[j] if ((y0L >> j) & 1) else -S0L[j],))
                clauses.append((S0R[j] if ((y0R >> j) & 1) else -S0R[j],))
                clauses.append((S1L[j] if ((y1L >> j) & 1) else -S1L[j],))
                clauses.append((S1R[j] if ((y1R >> j) & 1) else -S1R[j],))
            def fmt_w(nm, L_, R_, D_):
                return f"c q_word {nm} " + " ".join(map(str, L_)) + " | " + " ".join(map(str, R_)) + " | " + " ".join(map(str, D_))
            lines = [
                "c quotient_model 1",
                "c order 39",
                "c state_steps 22",
                "c full_collision 0",
                fmt_w("W16", WL, WR, WD),
                fmt_w("s0_W16", S0L, S0R, S0D),
                fmt_w("s1_W16", S1L, S1R, S1D),
                "c q_s0 s0_W16 W16",
                "c q_s1 s1_W16 W16",
                f"p cnf {nv} {len(clauses)}",
            ]
            for cl in clauses:
                lines.append(" ".join(map(str, cl)) + " 0")
            cnf_p.write_text("\n".join(lines) + "\n")
            proc = subprocess.run(
                [str(shaman_bin), "--joint-delta", "--gauss-stride2", "--time=30", str(cnf_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            out = proc.stdout + "\n" + proc.stderr
            self.assertEqual(proc.returncode, 10, f"Expected exit 10 (SAT), got rc={proc.returncode}:\n{out}")
            self.assertIsNotNone(re.search(r"\b0 not implied\b", out), f"Unexpected model-check failure:\n{out}")
            self.assertIsNotNone(re.search(r"c gauss-stride2: runs [1-9]\d*", out), f"stride2 did not fire on Quotient CNF:\n{out}")
            self.assertIsNotNone(re.search(r"c joint-delta:", out), f"joint-delta banner missing:\n{out}")

    def test_lift_dc_pruned_algebraic_c31_recovery(self):
        M32 = 0xFFFFFFFF
        # Verify exact c31 = ((EL[7]^EL[6]) >> 31) & 1 recovery from Step-9 (EL8, ER8, EL9, ER9, dw9)
        cases = [
            (0x12345678, 0x01020304, 0x20000001, 0xEF002000),  # e6[31]=0, e7[31]=0 -> c31=0
            (0x92345678, 0x01020304, 0x20000001, 0xEF002000),  # e6[31]=1, e7[31]=0 -> c31=1
            (0x12345678, 0x81020304, 0xA0000001, 0x10FFE000),  # e6[31]=0, e7[31]=1 -> c31=1
            (0x92345678, 0x81020304, 0xA0000001, 0x10FFE000),  # e6[31]=1, e7[31]=1 -> c31=0
        ]
        for e6, e7, e8L, dw9 in cases:
            e8R = e8L ^ 0x80000000
            a5, e5, w9L = 0x55AA55AA, 0x13579BDF, 0x71359D55
            w9R = (w9L + dw9) & M32
            e9L = (a5 + e5 + L.S1(e8L) + L.ch(e8L, e7, e6) + L.K40[9] + w9L) & M32
            e9R = (a5 + e5 + L.S1(e8R) + L.ch(e8R, e7, e6) + L.K40[9] + w9R) & M32
            got = L.derive_b31_c31_bit(e8L, e8R, e9L, e9R, dw9)
            want = ((e7 ^ e6) >> 31) & 1
            self.assertEqual(got, want)

    def test_safe_sign_only_preserves_open_and_partial_masks(self):
        # Concrete equal bits {0 (1), 1 (8), - (9)} -> '-' (9); open '?' (15) and partial masks preserved!
        for m in range(16):
            got = FSP.safe_sign_only_mask(m)
            if m in (1, 8, 9):
                self.assertEqual(got, 9)
            else:
                self.assertEqual(got, m)
        wd = {15: [1, 8, 9, 15, 3, 5, 6, 7, 10, 11, 12, 13, 14] + [15] * 19}
        so = FSP.sign_only(wd, [15])[15]
        self.assertEqual(so[:4], [9, 9, 9, 15])
        self.assertEqual(so[4:13], [3, 5, 6, 7, 10, 11, 12, 13, 14])

    def test_s17_v2_basis_and_gac_kyz_emit(self):
        import json
        S17V2.verify_generator_basis(S17V2.GENS_23)
        S17V2.verify_generator_basis(S17V2.GENS_25)
        self.assertEqual(len(S17V2.GENS_25), 25)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            nv = 0
            def alloc():
                nonlocal nv
                w = list(range(nv + 1, nv + 33))
                nv += 32
                return w
            meta = {
                "vars": {
                    "WL": {"17": alloc()},
                    "AL": {"15": alloc(), "16": alloc(), "17": alloc()},
                    "AR": {"15": alloc(), "16": alloc()},
                    "EL": {"15": alloc(), "16": alloc(), "17": alloc()},
                    "ER": {"15": alloc(), "16": alloc(), "17": alloc()},
                }
            }
            in_cnf = tdp / "base.cnf"
            in_meta = tdp / "base.meta.json"
            in_cnf.write_text(f"p cnf {nv} 1\n1 -1 0\n")
            in_meta.write_text(json.dumps(meta))
            out_s17 = tdp / "s17.cnf"
            out_s17_m = tdp / "s17.meta.json"
            r1 = S17V2.append_s17_ge_2k_v2(in_cnf, in_meta, out_s17, out_s17_m, k_min=2)
            self.assertEqual(r1["n_generators"], 25)
            self.assertGreater(r1["added_clauses"], 100)
            out_kyz = tdp / "kyz.cnf"
            out_kyz_m = tdp / "kyz.meta.json"
            r2 = GAC_KYZ.append_gac_kyz(out_s17, out_s17_m, out_kyz, out_kyz_m, k_yz_max=6, step21_32signs_guard=True)
            self.assertGreater(r2["added_clauses"], 300)

    def test_blake3_r3_builder_and_shaman_flags(self):
        b3_bin = ROOT / "blake3" / "build" / "blake3_shaman"
        for mode in ("4mask", "2mask", "0mask_R"):
            z2m, w0m, w10m, w10d, z2r = B3R3.mode_to_masks(mode)
            cb, _, _ = B3R3.build_lean_shaman_cnf(
                None, flags=0, z2_mask=z2m, w0_mask=w0m, w10_mask=w10m, w10_dp=w10d, z2_rel=z2r
            )
            with tempfile.TemporaryDirectory() as td:
                cnf_p = Path(td) / f"b3_{mode}.cnf"
                nv, nc = cb.write_dimacs(str(cnf_p), emit_shaman_meta=True)
                self.assertGreater(nv, 10000)
                self.assertGreater(nc, 50000)
                if b3_bin.exists():
                    proc = subprocess.run(
                        [str(b3_bin), "--threads=1", "--seed=1", "--time=0.05", "--sat", "--forgettable=0", "--no-ww-sparse-msg", "--stats", str(cnf_p)],
                        capture_output=True, text=True, check=False,
                    )
                    out = proc.stdout + "\n" + proc.stderr
                    self.assertIn("0 not implied", out, f"blake3_shaman verify_model failed on {mode}:\n{out}")


if __name__ == "__main__":
    unittest.main()
