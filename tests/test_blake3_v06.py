#!/usr/bin/env python3
"""Fast self-contained unit tests for BLAKE3 v0.6 additions:
  (a) exact 9-state (c0, c1) in {0, 1, 2}^2 xdp3+ transition table vs brute force
      (0 FN, 0 FP, plus detects naive dc in {-2..+2} false positives);
  (b) triangle-motif & looser support scanners reproducing R=3 [2,3,6,13],
      [2,6,7,13], [3,4,10,11] and R=4 [3,7,10,14], [3,4,10,14], [5,7,10,12];
  (c) T-family generator, verified preset bank, and exact cv[5]* = rol12(b1*) ^ c1*
      identity on the verified REF_c2 witness;
  (d) blake3_shaman --preset=b3-best --help and smoke check (if built).
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLAKE3_DIR = ROOT / "blake3"
if str(BLAKE3_DIR) not in sys.path:
    sys.path.insert(0, str(BLAKE3_DIR))

import blake3_ref as b3ref  # noqa: E402
import shaman_r3_builder as r3b  # noqa: E402
import t_family_cv5 as tfam  # noqa: E402
import xdp3_exact9 as x9  # noqa: E402

SHAMAN_BIN = BLAKE3_DIR / "build" / "blake3_shaman"


class TestBlake3V06(unittest.TestCase):
    def test_exact9_table_vs_bruteforce_2bit_exhaustive(self) -> None:
        summary = x9.transition_table_summary()
        self.assertEqual(summary["states"], 9)
        self.assertEqual(summary["keys"], 9 * 16)
        self.assertEqual(summary["witness_tuples"], 9 * 8 * 8)

        fn = fp = 0
        for dx in range(4):
            for dy in range(4):
                for dm in range(4):
                    for dz in range(4):
                        brute_cnt = x9.brute_xdp3_count(dx, dy, dm, dz, 2)
                        exact_cnt = x9.exact_xdp3_count(dx, dy, dm, dz, 2)
                        self.assertEqual(exact_cnt, brute_cnt)
                        f_br = brute_cnt > 0
                        f_ex = x9.exact_xdp3_feasible(dx, dy, dm, dz, 2)
                        if f_br and not f_ex:
                            fn += 1
                        elif not f_br and f_ex:
                            fp += 1
        self.assertEqual((fn, fp), (0, 0))

    def test_exact9_vs_bruteforce_3bit_and_naive_dc_fp(self) -> None:
        rng = random.Random(4269)
        # 1) Exhaustive-exact count check over random 3-bit differentials (0 FN, 0 FP)
        fn = fp = 0
        for _ in range(128):
            dx, dy, dm, dz = (rng.randrange(8) for _ in range(4))
            brute_cnt = x9.brute_xdp3_count(dx, dy, dm, dz, 3)
            exact_cnt = x9.exact_xdp3_count(dx, dy, dm, dz, 3)
            self.assertEqual(exact_cnt, brute_cnt)
            f_ex = x9.exact_xdp3_feasible(dx, dy, dm, dz, 3)
            f_br = brute_cnt > 0
            if f_br and not f_ex:
                fn += 1
            elif not f_br and f_ex:
                fp += 1
        self.assertEqual((fn, fp), (0, 0))

        # 2) Naive dc in {-2..+2} is sound (0 FN) but produces false positives (~3.75% at 4-bit)
        cmp_rep = x9.check_dc_vs_exact9(samples=2000, nbits=4, seed=4269)
        self.assertEqual(cmp_rep["dc_fn"], 0)
        self.assertGreater(cmp_rep["dc_fp"], 0)
        fp_vec = cmp_rep["first_fp"]
        self.assertIsNotNone(fp_vec)
        dx, dy, dm, dz = fp_vec  # type: ignore[misc]
        self.assertTrue(x9.naive_dc_xdp3_feasible(dx, dy, dm, dz, 4))
        self.assertFalse(x9.exact_xdp3_feasible(dx, dy, dm, dz, 4))
        self.assertEqual(x9.exact_xdp3_count(dx, dy, dm, dz, 4), 0)

        # 3) Known impossible 32-bit differential is rejected cleanly
        self.assertIsNone(x9.exact_xdp3_log2(0x80000000, 0x00003FF8, 0, 0x980485F8, 32))
        self.assertFalse(x9.exact_xdp3_feasible(0x80000000, 0x00003FF8, 0, 0x980485F8, 32))

    def test_exact9_cnf_builder_smoke(self) -> None:
        b = x9.Exact9StateXdp3Builder(rounds=1, free_cv=False, fold256=True, fixed_support=[2], nbits=4)
        self.assertGreater(b.nvars, 0)
        self.assertGreater(len(b.cnf.clauses), 0)
        self.assertTrue(all(len(cl) > 0 for cl in b.cnf.clauses))
        with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as tf:
            p = tf.name
        try:
            nv, nc = b.write_cnf(p, weight_cap=4)
            self.assertGreaterEqual(nv, b.nvars)
            self.assertGreater(nc, len(b.cnf.clauses))
        finally:
            os.unlink(p)

    def test_triangle_motif_and_looser_scanner(self) -> None:
        tri3 = x9.scan_triangle_motifs(3)
        self.assertEqual(len(tri3), 48)
        top3_sups = [m["sup"] for m in tri3[:3]]
        for expected in ([2, 3, 6, 13], [2, 6, 7, 13], [3, 4, 10, 11]):
            self.assertIn(expected, top3_sups)
        r3_by_sup = {tuple(m["sup"]): m for m in tri3}
        self.assertEqual(r3_by_sup[(2, 3, 6, 13)]["r_prev_dg"], 0)
        self.assertEqual(r3_by_sup[(2, 6, 7, 13)]["r_prev_dg"], 0)
        self.assertTrue(r3_by_sup[(2, 3, 11, 13)]["is_refc2"])

        tri4 = x9.scan_triangle_motifs(4)
        self.assertEqual(len(tri4), 48)
        top4_sups = [m["sup"] for m in tri4[:3]]
        for expected in ([3, 4, 10, 14], [3, 4, 13, 14], [5, 7, 10, 12]):
            self.assertIn(expected, top4_sups)
        r4_by_sup = {tuple(m["sup"]): m for m in tri4}
        self.assertTrue(r4_by_sup[(4, 7, 10, 12)]["is_alt"])
        self.assertTrue(r4_by_sup[(3, 5, 10, 14)]["is_perm1_refc2"])

        loose4 = x9.scan_looser_supports(4)
        self.assertIn([3, 7, 10, 14], [m["sup"] for m in loose4[:5]])

    def test_t_family_and_cv5_identity(self) -> None:
        rep = tfam.self_test()
        self.assertTrue(rep["witness_check"]["full512"])
        self.assertTrue(rep["witness_check"]["cv5_identity_ok"])
        self.assertEqual(rep["witness_check"]["cv5"], "0x19a9504a")

        # Exact direct T-formula check
        self.assertEqual(
            tfam.dm_from_t(0x1DD0, sub_0x20=False),
            {2: 0x1DD01DD0, 3: 0x1DD00000, 11: 0xE2300000, 13: 0xFFFFE230},
        )
        self.assertEqual(
            tfam.dm_from_t(0x1DD0, sub_0x20=True),
            {2: 0x1DD01DD0, 3: 0x1DB00000, 11: 0xE2300000, 13: 0xFFFFE230},
        )

        # Verify preset bank algebraic properties & zero fabricated cv5_star for N_1d30_22b0
        self.assertEqual(
            tfam.PRESET_BANK["REF_c2"].dm,
            {2: 0x1DD01DD0, 3: 0x22100000, 11: 0xE2300000, 13: 0xFFFFE230},
        )
        self.assertEqual(tfam.PRESET_BANK["N_1d30_22b0"].ctz, 4)
        self.assertEqual(
            tfam.PRESET_BANK["N_1d30_22b0"].dm,
            {2: 0x1D301D30, 3: 0x22B00000, 11: 0xE2D00000, 13: 0xFFFFE2D0},
        )
        self.assertIsNone(tfam.PRESET_BANK["N_1d30_22b0"].cv5_star)
        self.assertEqual(
            tfam.PRESET_BANK["S2_0efd_1101"].dm,
            {2: 0x0EFD0EFD, 3: 0x11010000, 11: 0xF1030000, 13: 0xFFFFF103},
        )
        self.assertEqual(tfam.PRESET_BANK["hip05_19a9"].cv5_star, 0x19A9704A)
        self.assertEqual(tfam.PRESET_BANK["hip05_010"].cv5_star, 0x19A9504A)

        # Double-check cv[5]* identity directly against blake3_ref.rol32
        wit = tfam.REF_C2_VERIFIED_WITNESS
        cv = wit["cv"]
        ma = wit["m1a"]
        mb = wit["m1b"]
        tr = tfam.trace_r0_c1(cv, ma, counter=0, block_len=64, flags=wit["flags"])  # type: ignore[arg-type]
        self.assertEqual(cv[5], (b3ref.rol32(tr["b1"], 12) ^ tr["c1"]) & 0xFFFFFFFF)  # type: ignore[index]
        self.assertTrue(tfam.verify_cv5_identity(cv, mb, counter=0, block_len=64, flags=wit["flags"]))  # type: ignore[arg-type]

        # Regression: R0_C1 reads counter_hi (v[13]), so counter=1 must match counter=0 exactly.
        tr1 = tfam.trace_r0_c1(cv, ma, counter=1, block_len=64, flags=wit["flags"])  # type: ignore[arg-type]
        self.assertEqual(tr1, tr)
        self.assertEqual(tr1["c1"], 0x9F58A01B)
        self.assertEqual(tr1["b1"], 0x05186F1F)
        # Nonzero counter_hi (1 << 32) changes v[13] while preserving the identity.
        tr_hi = tfam.trace_r0_c1(cv, ma, counter=(1 << 32), block_len=64, flags=wit["flags"])  # type: ignore[arg-type]
        self.assertNotEqual(tr_hi["d1"], tr["d1"])
        self.assertTrue(tfam.verify_cv5_identity(cv, ma, counter=(1 << 32), block_len=64, flags=wit["flags"]))  # type: ignore[arg-type]

        # Only hip05_010 carries an embedded witness checked by verify_preset_witness().
        emb = [name for name, p in tfam.PRESET_BANK.items() if p.embedded_witness_verified]
        self.assertEqual(emb, ["hip05_010"])

    @unittest.skipUnless(SHAMAN_BIN.exists(), "blake3_shaman binary not built")
    def test_blake3_shaman_preset_b3_best_smoke(self) -> None:
        # 1) --help displays --preset=b3-best and expansion cleanly
        h = subprocess.run([str(SHAMAN_BIN), "--help"], capture_output=True, text=True, timeout=5)
        self.assertEqual(h.returncode, 0)
        self.assertIn("--preset=b3-best", h.stderr)
        self.assertIn("--sat --keep=4 --no-ww-sparse-msg", h.stderr)

        # 2) Unknown preset rejected with exit code 2
        bad = subprocess.run([str(SHAMAN_BIN), "--preset=bogus", "dummy.cnf"], capture_output=True, text=True, timeout=5)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("Unknown preset", bad.stderr)

        # 3) Live smoke run with --preset=b3-best on minimal 0mask_R CNF (verify banner + verify_model)
        z2m, w0m, w10m, w10d, z2r = r3b.mode_to_masks("0mask_R")
        cb, _, _ = r3b.build_lean_shaman_cnf(
            None, flags=0, z2_mask=z2m, w0_mask=w0m, w10_mask=w10m, w10_dp=w10d, z2_rel=z2r
        )
        with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as tf:
            p = tf.name
        try:
            cb.write_dimacs(p, emit_shaman_meta=True)
            r = subprocess.run(
                [str(SHAMAN_BIN), "--preset=b3-best", "--threads=1", "--seed=42", "--time=0.05", p],
                capture_output=True,
                text=True,
                timeout=10,
            )
            combined = r.stdout + "\n" + r.stderr
            self.assertIn("preset=b3-best", combined)
            self.assertIn("c preset b3-best: --sat --keep=4 --no-ww-sparse-msg", combined)
            self.assertIn("keep=4", combined)
            self.assertIn("0 not implied", combined)
        finally:
            os.unlink(p)


if __name__ == "__main__":
    unittest.main()
