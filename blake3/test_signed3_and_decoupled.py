#!/usr/bin/env python3
"""test_signed3_and_decoupled.py — Unit, Safety, & End-to-End Tests for
Devon Jonte's 3-State Signed-Modular Builder + Reverse 3-Stage Decoupled Solver.

Run with:
  python3 blake3/test_signed3_and_decoupled.py -v

Attribution:
  - Devon Jonte (`devonjonte/hash-collision-frontier`) for the 3-state signed-modular
    abstraction, 8-state `adp^xor` + 4-case `adp^rotr` scorer, reverse 3-stage decoupling,
    `cadical --sat` BVE witness-line catch, and `Blake3R4Weaknesses` guardrails.
  - `@omergoldz` for the `{2, 3, 11, 13}` differential skeleton.
  - Zero reuse of external `@omergoldz` witnesses.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import blake3_ref as b3ref
import decoupled_solver as ds
import signed3_sat_builder as s3

SHAMAN_BIN = HERE / "build" / "blake3_shaman"


class TestSigned3AndDecoupled(unittest.TestCase):
    def test_signed3_exhaustive_self_test(self) -> None:
        rep = s3.run_self_test()
        self.assertEqual(rep["adp_xor_4bit_checked"], 4096)
        self.assertEqual(rep["adp_xor_4bit_mismatches"], 0)
        self.assertEqual(rep["signed3_5bit_transitions"], 1048576)
        self.assertEqual(rep["signed3_5bit_mismatches"], 0)
        self.assertEqual(rep["adp_rotr_6bit_checked"], 20480)
        self.assertEqual(rep["adp_rotr_6bit_mismatches"], 0)

    def test_guardrails_impossibility_and_dof(self) -> None:
        # 1. Master Theorem 2: dS_R2=0 -> dS_R3=0 (full 512b) blocked for ANY nonempty subset
        for subset in ({0}, {2, 3, 11, 13}, set(range(16))):
            gr = s3.check_guardrails(rounds=4, iv_mode="free-cv", active_words=subset, fold_out=False, r2_zero_entry=True)
            self.assertFalse(gr.allowed)
            self.assertTrue(any("arx_round_msg_injective" in b for b in gr.blocks))

        # 2. Master Theorem 3: R3_Diag-only inactive-partner subsets blocked
        sch3 = b3ref.round_msg_indices(4)[3]
        for idx in sch3[8:16]:
            gr = s3.check_guardrails(rounds=4, iv_mode="standard", active_words={idx}, fold_out=True, r2_zero_entry=True)
            self.assertFalse(gr.allowed)
            self.assertTrue(any("inactive_partner" in b for b in gr.blocks))

        # 3. Neon KT3C shifted UNSAT dead-ends (000f_0011 s=2, 4..11, 0003_s13, 1df0_s1)
        for shift in (2, 4, 5, 6, 7, 8, 9, 10, 11):
            gr = s3.check_guardrails(rounds=3, dm_d2_d3=(0x000F << shift, 0x0011 << shift))
            self.assertFalse(gr.allowed, f"Expected shift s={shift} to be blocked")
        self.assertFalse(s3.check_guardrails(rounds=3, dm_d2_d3=(0x0003 << 13, 0x0005 << 13)).allowed)
        self.assertFalse(s3.check_guardrails(rounds=3, dm_d2_d3=(0x1DF0 << 1, 0x2210 << 1)).allowed)
        self.assertTrue(s3.check_guardrails(rounds=3, dm_d2_d3=(0x000F, 0x0011)).allowed)

        # 4. freeCV DoF phase transition numbers
        dof_std = s3.compute_dof_report(rounds=4, iv_mode="standard")
        dof_free = s3.compute_dof_report(rounds=4, iv_mode="free-cv")
        self.assertEqual(dof_std["margin_bits"], -224)
        self.assertEqual(dof_free["margin_bits"], 32)

        # 5. CLI --guardrails exits with code 3 on blocked query
        p = subprocess.run(
            [
                sys.executable, str(HERE / "signed3_sat_builder.py"),
                "--rounds", "4", "--iv", "free-cv", "--full512",
                "--r2-zero-entry", "--active-words", "2,3,11,13", "--guardrails",
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(p.returncode, 3)

    def test_cadical_block_and_vline_trap(self) -> None:
        with self.assertRaises(ValueError):
            ds.build_solver_command("/usr/bin/cadical", "dummy.cnf", has_shaman_meta=False)
        cmd = ds.build_solver_command(
            "/usr/bin/cadical", "dummy.cnf", has_shaman_meta=False, allow_cadical_no_elim=True
        )
        self.assertIn("--elim=0", cmd)
        with self.assertRaises(RuntimeError):
            ds.parse_dimacs_model("v 1 -2 3 0\n", expected_nvars=4)

    @unittest.skipUnless(SHAMAN_BIN.exists(), "blake3_shaman binary not built")
    def test_shaman_verify_model_on_decoupled_and_freecv_cnfs(self) -> None:
        for label, builder in (
            ("stage1", ds.build_stage1_shaman),
            ("monolithic", ds.build_monolithic_r2r3_shaman),
            ("freecv_r3", ds.build_freecv_r3_smoke_cnf),
        ):
            cb, _ = builder()
            with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as tf:
                p = tf.name
            try:
                cb.write_dimacs(p, emit_shaman_meta=True)
                r = subprocess.run(
                    [str(SHAMAN_BIN), "--threads=1", "--seed=1", "--time=0.05",
                     "--sat", "--keep=4", "--no-ww-sparse-msg", p],
                    capture_output=True, text=True, check=False,
                )
                combined = r.stdout + "\n" + r.stderr
                self.assertIn("0 not implied", combined, f"verify_model failed on {label}:\n{combined}")
            finally:
                os.unlink(p)

    @unittest.skipUnless(SHAMAN_BIN.exists(), "blake3_shaman binary not built")
    def test_signed3_tight_r3_r0free_bound(self) -> None:
        for k, expect_rc in ((4, 20), (5, 10)):
            cnf, meta = s3.build_signed3_cnf(rounds=3, r0_free=True, max_nonmsb=k)
            with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as tf:
                p = tf.name
            try:
                nv, _ = cnf.write_dimacs(p)
                r = subprocess.run(
                    [str(SHAMAN_BIN), "--sat", "--no-prop", "--threads=1", "--time=15", p],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(r.returncode, expect_rc, f"k={k} expected rc={expect_rc}, got {r.returncode}")
                if expect_rc == 10:
                    model = ds.parse_dimacs_model(r.stdout, expected_nvars=nv)
                    dec = s3.decode_signed3_model(model, meta)
                    self.assertEqual(dec["nonmsb_xor_count"], 5)
            finally:
                os.unlink(p)

    @unittest.skipUnless(SHAMAN_BIN.exists(), "blake3_shaman binary not built")
    def test_decoupled_r2r3_live_solve_and_independent_verify(self) -> None:
        res = ds.solve_decoupled_r2r3(
            str(SHAMAN_BIN), seed=1, tlim_s1=30.0, tlim_s2=15.0, tlim_s3=15.0, use_prop=True
        )
        self.assertEqual(res["status"], "SAT", f"Decoupled solve failed: {res}")
        ver = res["verification"]
        self.assertTrue(ver["verified"])
        self.assertEqual(ver["active_dm"], [2, 3, 11, 13])
        self.assertEqual(ver["active_dS_R1"], [0, 10])
        self.assertTrue(ver["r2_full512_eq"])
        self.assertFalse(ver["r3_full512_eq"])
        self.assertTrue(ver["r3_folded256_eq"])

        # Score the freshly synthesized witness in BOTH signed-modular & XOR algebras
        w = res["witness"]
        s1a = [int(x, 16) for x in w["sR1A"]]
        s1b = [int(x, 16) for x in w["sR1B"]]
        ma = [int(x, 16) for x in w["mA"]]
        mb = [int(x, 16) for x in w["mB"]]
        rows = s3.score_blake3_pair(s1a, s1b, ma, mb, [2, 3])
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["adp_bits"] < float("inf") for r in rows))

    @unittest.skipUnless(SHAMAN_BIN.exists(), "blake3_shaman binary not built")
    def test_shaman_bve_vline_completeness(self) -> None:
        # Use a CNF where CaDiCaL 3.1.0 BVE genuinely eliminates >40% of variables
        # (500/1132 vars on signed3 r=3 r0_free k=5) plus a trailing unused variable.
        cnf, _ = s3.build_signed3_cnf(rounds=3, r0_free=True, max_nonmsb=5)
        unused = cnf.new()
        self.assertGreater(unused, 0)
        with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as tf:
            p = tf.name
        try:
            nv, _ = cnf.write_dimacs(p)
            r = subprocess.run(
                [str(SHAMAN_BIN), "--sat", "--no-prop", "--stats", "--set", "elimint=0", "--threads=1", p],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r.returncode, 10)
            combined = r.stdout + "\n" + r.stderr
            import re
            m = re.search(r"c eliminated:\s+(\d+)\s+", combined)
            self.assertIsNotNone(m, f"Missing eliminated stat line:\n{combined}")
            self.assertGreater(int(m.group(1)), 100, f"Expected heavy BVE elimination, got {m.group(1)}")
            model = ds.parse_dimacs_model(r.stdout, expected_nvars=nv)
            self.assertEqual(len(model), nv)
            self.assertIn(unused, model)
            for cl in cnf.cl:
                self.assertTrue(any((lit > 0) == model[abs(lit)] for lit in cl))
        finally:
            os.unlink(p)


if __name__ == "__main__":
    unittest.main()
