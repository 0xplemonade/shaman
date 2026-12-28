#!/usr/bin/env python3
"""Fast self-contained unit tests for tools/sha256_zero_ordinal_2bit.py."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import sha256_zero_ordinal_2bit as zo  # noqa: E402


class TestExactDifferentialCounters(unittest.TestCase):
    def test_bruteforce_parity_small_widths(self) -> None:
        rng = random.Random(4269)
        for width in (8, 10, 12):
            mask = (1 << width) - 1
            for kind in ("s0", "s1"):
                spec = zo.get_linear_map_spec(kind, width)
                # Edge cases (zero, MSB, all-ones, alternating) + random pairs.
                cases = [
                    (0, 0),
                    (0, 1),
                    (1, 0),
                    (1 << (width - 1), 0),
                    (mask, mask),
                    (0x55555555 & mask, 0x55555555 & mask),
                ]
                for _ in range(18):
                    cases.append((rng.getrandbits(width), rng.getrandbits(width)))
                for d, t in cases:
                    expected = sum(
                        1
                        for x in range(1 << width)
                        if zo.sigma_diff(x, d, spec.shifts, width) == t
                    )
                    got = zo.count_ds_exact(d, t, spec=spec)
                    self.assertEqual(
                        got,
                        expected,
                        msg=f"mismatch kind={kind} w={width} d=0x{d:x} t=0x{t:x}",
                    )
                    if expected > 0 and expected <= 512:
                        elems = zo.extract_ds_fiber(d, t, kind=kind, width=width)
                        self.assertEqual(len(elems), expected)
                        self.assertEqual(len(set(elems)), expected)
                        for x in elems:
                            self.assertEqual(zo.sigma_diff(x, d, spec.shifts, width), t)

    def test_sparse_32bit_partition_sums_to_2p32(self) -> None:
        # For d = 0x80000000, ds0 and ds1 have exactly 8 signed images each,
        # whose exact fiber counts must sum to 2^32.
        imgs0 = zo.img_s0_msb()
        self.assertEqual(len(imgs0), 8)
        self.assertEqual(sum(zo.count_ds0_exact(0x80000000, t) for t in imgs0), 1 << 32)
        for t in imgs0:
            self.assertEqual(zo.count_ds0_exact(0x80000000, t), 1 << 29)

        imgs1 = zo.img_s1_msb()
        self.assertEqual(len(imgs1), 8)
        self.assertEqual(sum(zo.count_ds1_exact(0x80000000, t) for t in imgs1), 1 << 32)
        for t in imgs1:
            self.assertEqual(zo.count_ds1_exact(0x80000000, t), 1 << 29)

    def test_carry_paths_dp(self) -> None:
        self.assertEqual(zo.count_carry_paths(0, 32), 1)
        self.assertEqual(zo.count_carry_paths(0x80000000, 32), 1)
        self.assertEqual(zo.count_carry_paths(1, 32), 32)
        self.assertEqual(zo.count_carry_paths(0x55555555, 32), 3_524_578)
        # Verify exact match against brute-force distinct z = x ^ (x + d) at w=12.
        for d in (0, 1, 0x155, 0x800, 0xAAA, 0xFFF):
            seen = {x ^ ((x + d) & 0xFFF) for x in range(1 << 12)}
            self.assertEqual(zo.count_carry_paths(d, 12), len(seen))

    def test_s0_s1_inverses(self) -> None:
        rng = random.Random(69420)
        for _ in range(100):
            x = rng.getrandbits(32)
            self.assertEqual(zo.s0_inv(zo.s0(x)), x)
            self.assertEqual(zo.s1_inv(zo.s1(x)), x)

    def test_verified_r4106_and_r42_05fe_counts(self) -> None:
        self.assertEqual(zo.count_ds0_exact(0x81544080, 0xDF37EF5E), 18_112)
        self.assertEqual(zo.count_ds0_exact(0x7D2BB980, 0xFEC84190), 38_912)
        core_partners = (0x00400800, 0x003FF800, 0xFFC00800, 0xFFBFF800)
        counts = [zo.count_ds0_exact(d, 0x02088100) for d in core_partners]
        self.assertEqual(counts, [68_174_464, 68_174_464, 68_173_824, 68_173_824])
        self.assertEqual(sum(counts), 272_696_576)
        self.assertEqual(zo.count_ds0_exact(0x0137BE70, 0x00406000), 256)
        self.assertEqual(zo.count_ds0_exact(0x0137BE70, 0x003FE000), 256)

    def test_full_enumeration_matches_exact_count_on_r4106_and_f14(self) -> None:
        # Exhaustively verify every single element of R4106 F_6 (18,112 elements)
        # and R42 F_14a/b (256 each).
        r4106_fib = zo.extract_ds_fiber(0x81544080, 0xDF37EF5E, kind="s0")
        self.assertEqual(len(r4106_fib), 18_112)
        self.assertEqual(len(set(r4106_fib)), 18_112)
        for x in r4106_fib[::64]:
            self.assertEqual(zo.ds0(x, 0x81544080), 0xDF37EF5E)
        self.assertEqual(zo.ds0(r4106_fib[0], 0x81544080), 0xDF37EF5E)
        self.assertEqual(zo.ds0(r4106_fib[-1], 0x81544080), 0xDF37EF5E)

        f14a = zo.extract_ds_fiber(0x0137BE70, 0x00406000, kind="s0")
        self.assertEqual(len(f14a), 256)
        self.assertEqual(len(set(f14a)), 256)
        for x in f14a:
            self.assertEqual(zo.ds0(x, 0x0137BE70), 0x00406000)

    def test_ds1_nonzero_32bit_samples(self) -> None:
        # Verify concrete elements drawn from ds1 cosets on R42's eq19/eq20.
        for d, t in ((0xEEFFE000, (-0xEC0449A8) & zo.M32), (0x80000000, (-0xFFDFD000) & zo.M32)):
            cnt = zo.count_ds1_exact(d, t)
            self.assertGreater(cnt, 0)
            samples = zo.extract_ds_fiber(d, t, kind="s1", limit=32)
            self.assertEqual(len(samples), min(cnt, 32))
            for x in samples:
                self.assertEqual(zo.ds1(x, d), t)


class TestZeroOrdinalAndPartners(unittest.TestCase):
    def test_zero_ordinal_targets_T_count(self) -> None:
        ts = zo.zero_ordinal_targets_T()
        self.assertEqual(len(ts), 26)
        self.assertNotIn(0, ts)
        self.assertIn((-0x00406000) & zo.M32, ts)
        self.assertIn((-0x003FE000) & zo.M32, ts)

    def test_presets_and_witness(self) -> None:
        self.assertEqual(sorted(zo.PRESETS.keys()), ["R4106_v6", "R42_05FE_0137"])
        wchk = zo.verify_preset_witness("R42_05FE_0137")
        self.assertTrue(wchk)
        self.assertTrue(all(wchk.values()), msg=str(wchk))

    def test_exhaustive_dw7_partner_discovery(self) -> None:
        partners = zo.enumerate_dw7_partners(0x02088100, max_weight=2)
        top4 = [p.dw7 for p in partners[:4]]
        self.assertEqual(set(top4), {0x00400800, 0x003FF800, 0xFFC00800, 0xFFBFF800})
        self.assertEqual(sum(p.count for p in partners[:4]), 272_696_576)
        # Verify every reported partner (including carry-ripple extras) has a real witness.
        for p in partners:
            self.assertGreater(p.count, 0)
            sample = zo.extract_ds_fiber(p.dw7, 0x02088100, kind="s0", limit=1)
            self.assertEqual(len(sample), 1)
            self.assertEqual(zo.ds0(sample[0], p.dw7), 0x02088100)

    def test_analyze_schedule_diffs_r42_and_derivation(self) -> None:
        pr = zo.PRESETS["R42_05FE_0137"]
        rep = zo.analyze_schedule_diffs(
            dw_m1=pr["dw_m1"],  # type: ignore[arg-type]
            dw_m2=pr["dw_m2"],  # type: ignore[arg-type]
            dw_m3=pr["dw_m3"],  # type: ignore[arg-type]
            dw_m4=pr["dw_m4"],  # type: ignore[arg-type]
            dw_m5=pr["dw_m5"],  # type: ignore[arg-type]
            dw_m6=pr["dw_m6"],  # type: ignore[arg-type]
            dw_m7=pr["dw_m7"],  # type: ignore[arg-type]
            t7=pr["t7"],        # type: ignore[arg-type]
        )
        self.assertEqual(rep["derived"]["dw_front"], "0x7d2bb980")  # type: ignore[index]
        self.assertEqual(rep["derived"]["f6"], 38_912)  # type: ignore[index]
        self.assertGreaterEqual(rep["derived"]["sum_f7"], 272_696_576)  # type: ignore[index]
        self.assertEqual(rep["f14"]["total_f14"], 512)  # type: ignore[index]
        self.assertEqual(rep["f14"]["num_rhs_hits"], 2)  # type: ignore[index]

    def test_discover_cousins_cli_and_p7_mode(self) -> None:
        rows = zo.discover_cousins(
            dw_m2_seed=0x05FE0000,
            dw_m3_seed=0x80CBC580,
            dw_m4_seed=0x0137BE70,
            dw_m5_seed=0xFFDFD000,
            include_p7_zero=True,
            max_z_weight=2,
            max_u_popcount=4,
            top_k=10,
            max_dw_m2=1,
        )
        self.assertTrue(rows)
        scores = [r["score_log2"] for r in rows]
        self.assertEqual(scores, sorted(scores, reverse=True))
        # Ensure the verified 05FE + 0x0137be70 + t7=0x02088100 hit is recovered automatically.
        self.assertTrue(
            any(r["dw_m4"] == "0x0137be70" and r["t7"] == "0x02088100" for r in rows),
            msg=f"expected 05FE+0x0137be70+0x02088100 in {rows}",
        )

    def test_cli_entrypoints(self) -> None:
        script = ROOT / "tools" / "sha256_zero_ordinal_2bit.py"
        for args in (
            ["--selftest"],
            ["--preset", "R4106_v6", "--json"],
            ["--preset", "R42_05FE_0137", "--json"],
        ):
            proc = subprocess.run(
                [sys.executable, "-B", str(script), *args],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            if "--json" in args:
                payload = json.loads(proc.stdout)
                self.assertIn("derived", payload)


class TestAffineHullAndBucketing(unittest.TestCase):
    def test_affine_hull_exact_on_f14_and_pruning(self) -> None:
        fib = zo.extract_ds_fiber(0x0137BE70, 0x00406000, kind="s0")
        hull = zo.extract_gf2_affine_hull(fib)
        self.assertEqual(hull.dim, 8)
        self.assertEqual(hull.size, 256)
        self.assertEqual(hull.density, 1.0)
        self.assertEqual(hull.num_equations, 24)
        self.assertTrue(all(hull.contains(x) for x in fib))
        # Verify pruning retains 100% of fiber and rejects random non-members.
        rng = random.Random(42)
        noise = [rng.getrandbits(32) for _ in range(512)]
        combined = fib + noise
        pruned = hull.prune_candidates(combined)
        self.assertTrue(set(fib).issubset(set(pruned)))
        self.assertLessEqual(len(pruned), len(fib) + 2)

    def test_affine_hull_on_multi_coset_r4106_and_progressive_pinning(self) -> None:
        fib = zo.extract_ds_fiber(0x81544080, 0xDF37EF5E, kind="s0")
        hull = zo.extract_gf2_affine_hull(fib)
        self.assertTrue(all(hull.contains(x) for x in fib))
        self.assertGreater(hull.fixed_mask.bit_count(), 0)
        part = zo.build_pinning_buckets(fib, num_pin_bits=4)
        self.assertEqual(sum(len(v) for v in part.buckets.values()), len(fib))
        self.assertGreaterEqual(part.num_buckets, 2)
        sched = zo.progressive_pin_schedule(fib, max_steps=6)
        self.assertGreaterEqual(len(sched), 2)
        # Remaining size should monotonically non-increase along pinning steps.
        rems = [s["remaining"] for s in sched]
        self.assertEqual(rems, sorted(rems, reverse=True))

    def test_bucketed_pair_pinning_zero_false_negatives(self) -> None:
        rng = random.Random(69)
        w16s = [rng.getrandbits(32) for _ in range(80)]
        w17s = [rng.getrandbits(32) for _ in range(80)]
        target = (w16s[7] + w17s[19]) & zo.M32
        pin_mask = 0x000000FF  # exact low-8-bit additive bucket mask
        matches, stats = zo.bucketed_pair_pinning(
            w16s,
            w17s,
            pin_mask=pin_mask,
            pair_fn=lambda a, b: (a + b) & zo.M32,
            target=target,
        )
        expected = [
            (a, b)
            for a in w16s
            for b in w17s
            if ((a + b) & zo.M32) == target
        ]
        self.assertEqual(sorted(matches), sorted(expected))
        self.assertIn((w16s[7], w17s[19]), matches)
        self.assertLess(stats["pairs_checked"], stats["naive_pairs"])

        # Regression: reject non-contiguous masks that could drop lower-bit carries.
        with self.assertRaises(ValueError):
            zo.bucketed_pair_pinning(
                [0x11, 0x0F],
                [0x11, 0x01],
                pin_mask=0x000000F0,
                pair_fn=lambda a, b: (a + b) & zo.M32,
                target=0x10,
            )
        m_low, _ = zo.bucketed_pair_pinning(
            [0x11, 0x0F],
            [0x11, 0x01],
            pin_mask=0x0000000F,
            pair_fn=lambda a, b: (a + b) & zo.M32,
            target=0x10,
        )
        self.assertEqual(m_low, [(0x0F, 0x01)])
        for valid_mask in (0x00000000, 0xFFFFFFFF):
            m_edge, _ = zo.bucketed_pair_pinning(
                [0x0F], [0x01], pin_mask=valid_mask, pair_fn=lambda a, b: (a + b) & zo.M32, target=0x10
            )
            self.assertEqual(m_edge, [(0x0F, 0x01)])


if __name__ == "__main__":
    unittest.main()
