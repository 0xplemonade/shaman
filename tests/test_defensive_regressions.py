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

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import add_wave12_qs_annotations as A  # noqa: E402
import compact_q4bp_cnf as C  # noqa: E402
import lift_dc_pruned as L  # noqa: E402
import sha2_tail_auditor as TA  # noqa: E402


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
        with self.assertRaises(ValueError):
            L.parse_dimacs_model("s UNSATISFIABLE\nv 1 -2 0\n")
        with self.assertRaises(ValueError):
            L.parse_dimacs_model("v 1 -2 0\n")
        with self.assertRaises(ValueError):
            L.parse_dimacs_model("s SATISFIABLE\nv 2 -2 0\n")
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
                [str(shaman_bin), "--w-elim", "--time=2", str(cnf_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            out = proc.stdout + "\n" + proc.stderr
            self.assertIn("0 not implied", out, f"Unexpected model-check failure:\n{out}")
            self.assertIn("s SATISFIABLE", out, f"Positive-control q_const sign witness false-UNSAT:\n{out}")


if __name__ == "__main__":
    unittest.main()
