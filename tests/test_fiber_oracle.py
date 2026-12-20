#!/usr/bin/env python3
"""Comprehensive KAT, soundness, cut-projection, ledger-integrity, cancellation,
concurrency, and real BLAKE3 R3 integration tests for shaman v1 Fiber Oracle ABI.

Credits & lineage:
  Built for shaman alongside work by Dariia Porechna (@dariolina, Yukon
  ef0e26f8-c821-488c-9326-8eaf0b223028), Lamb (@lamb356, Cube-and-Scan async
  architecture critique), CyberAxe (@Jbenisek), Devon Jonte
  (devonjonte/hash-collision-frontier), and @omergoldz.

Runs cleanly under 1T SCHED_IDLE and works identically with standard, ASan, or TSan
builds via environment variables SHAMAN_BIN and FIBER_PLUGIN_DIR.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHAMAN = Path(os.environ.get("SHAMAN_BIN", str(ROOT / "build" / "shaman")))
PLUGIN_DIR = Path(os.environ.get("FIBER_PLUGIN_DIR", str(ROOT / "build")))
TOY_SO = PLUGIN_DIR / "libfiber_toy_planted_sat.so"
B3_SO = PLUGIN_DIR / "libfiber_blake3_slide_demo.so"

sys.path.insert(0, str(ROOT / "blake3"))
import blake3_ref  # noqa: E402

# Verified BLAKE3 3-round {2, 3, 11, 13} collision pair (flags = 10 = CHUNK_END | ROOT).
# Credits: @omergoldz & Devon Jonte (devonjonte/hash-collision-frontier).
B3_FLAGS = 10
B3_DM = {2: 0x1DD01DD0, 3: 0x22100000, 11: 0xE2300000, 13: 0xFFFFE230}
B3_CV = [
    0x8C89C8AA, 0x9032781E, 0x64033809, 0xED7FA069,
    0x1C20A6B6, 0x15A9B30A, 0x6ADB3EBF, 0xFE84221D,
]
B3_MA = [
    0x48166F73, 0x71ED7B4C, 0x4BBACCC8, 0x6DCD3627,
    0x3069024A, 0xA7E508FB, 0xA96DF3F3, 0xA060033F,
    0x16442322, 0xE9168F55, 0x2F69492E, 0x5474B124,
    0x494174EC, 0xB562E4CD, 0x0D085FC6, 0x1E1ED18F,
]


def b3_compute_u10(cv, mA, flags):
    def ror32(x, n):
        return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF

    def g(v, a, b, c, d, x, y):
        v[a] = (v[a] + v[b] + x) & 0xFFFFFFFF
        v[d] = ror32(v[d] ^ v[a], 16)
        v[c] = (v[c] + v[d]) & 0xFFFFFFFF
        v[b] = ror32(v[b] ^ v[c], 12)
        v[a] = (v[a] + v[b] + y) & 0xFFFFFFFF
        v[d] = ror32(v[d] ^ v[a], 8)
        v[c] = (v[c] + v[d]) & 0xFFFFFFFF
        v[b] = ror32(v[b] ^ v[c], 7)

    v = list(cv) + list(blake3_ref.IV[:4]) + [0, 0, 64, flags]
    for k in range(8):
        a, b, c, d = blake3_ref.G_SCHEDULE[k]
        g(v, a, b, c, d, mA[2 * k], mA[2 * k + 1])
    pm = [mA[i] for i in blake3_ref.PERMUTATION]
    for k in (0, 1, 3):
        a, b, c, d = blake3_ref.G_SCHEDULE[k]
        g(v, a, b, c, d, pm[2 * k], pm[2 * k + 1])
    a1 = (v[2] + v[6] + pm[4]) & 0xFFFFFFFF
    d1 = ror32(v[14] ^ a1, 16)
    c1 = (v[10] + d1) & 0xFFFFFFFF
    b1 = ror32(v[6] ^ c1, 12)
    a2 = (a1 + b1 + pm[5]) & 0xFFFFFFFF
    d2 = ror32(d1 ^ a2, 8)
    return (c1 + d2) & 0xFFFFFFFF


def run_shaman(args, timeout=30):
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env.setdefault("OMP_NUM_THREADS", "1")
    cmd = [str(SHAMAN)] + [str(a) for a in args]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def write_word_units(lines, vars_list, val, skip_bit=None):
    for b, v in enumerate(vars_list):
        if skip_bit is not None and b == skip_bit:
            continue
        lit = v if ((val >> b) & 1) else -v
        lines.append(f"{lit} 0")


def parse_stats(stdout):
    out = {}
    for line in stdout.splitlines():
        if line.startswith("c fiber stats:"):
            for tok in line[len("c fiber stats:"):].strip().split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    out[k] = v
    return out


class TestFiberOracleV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert SHAMAN.exists(), f"missing binary: {SHAMAN}"
        assert TOY_SO.exists(), f"missing plugin: {TOY_SO}"
        assert B3_SO.exists(), f"missing plugin: {B3_SO}"
        # Sanity-check embedded BLAKE3 R3 vector against unmodified blake3_ref.py.
        mB = list(B3_MA)
        for idx, delta in B3_DM.items():
            mB[idx] = (mB[idx] + delta) & 0xFFFFFFFF
        assert blake3_ref.compress(B3_CV, B3_MA, 0, 64, B3_FLAGS, 3) == blake3_ref.compress(
            B3_CV, mB, 0, 64, B3_FLAGS, 3
        )

    def _make_toy_cnf(self, path, core_bits=8, free_bits=10, target_core=0xA5,
                      target_fiber=0xB7, fiber_bits=8, bad_low2=3, pin_core=None,
                      free_role=False):
        core_vars = list(range(1, 1 + core_bits))
        free_vars = list(range(1 + core_bits, 1 + core_bits + free_bits))
        nvars = core_bits + free_bits
        clauses = []
        if pin_core is not None:
            write_word_units(clauses, core_vars, pin_core)
        else:
            clauses.append(f"{free_vars[0]} -{free_vars[0]} 0")
        role_tok = " role=free" if free_role else ""
        lines = [
            "c toy planted-SAT fiber oracle CNF",
            f"c fiber_meta target_core {hex(target_core)}",
            f"c fiber_meta target_fiber {hex(target_fiber)}",
            f"c fiber_meta fiber_bits {fiber_bits}",
            f"c fiber_meta bad_low2 {bad_low2}",
            "c fiber_trunk t_core " + " ".join(str(v) for v in core_vars),
            f"c fiber_trunk t_free{role_tok} " + " ".join(str(v) for v in free_vars),
            "c fiber_trigger 0 t_core",
            f"p cnf {nvars} {len(clauses)}",
        ] + clauses
        path.write_text("\n".join(lines) + "\n")
        return set(core_vars), set(free_vars)

    def _make_b3_post_r0_cnf(self, path, u10_lo, u10_span, free_m7_bit=None, include_sum_meta=True):
        sum_val = (B3_CV[0] + B3_MA[0]) & 0xFFFFFFFF
        m7_vars = list(range(1, 33))
        clauses = []
        write_word_units(clauses, m7_vars, B3_MA[7], skip_bit=free_m7_bit)
        lines = [
            "c BLAKE3 post_r0 collision recovery CNF",
            "c fiber_meta post_r0 1",
            f"c fiber_meta flags {B3_FLAGS}",
            f"c fiber_meta cv0_tgt {hex(B3_CV[0])}",
        ]
        if include_sum_meta:
            lines.append(f"c fiber_meta sum_cv0_m0 {hex(sum_val)}")
        if u10_lo is not None:
            lines.append(f"c fiber_meta u10_lo {hex(u10_lo)}")
        if u10_span is not None:
            lines.append(f"c fiber_meta u10_span {u10_span}")
        for i in range(8):
            lines.append(f"c fiber_meta cv{i} {hex(B3_CV[i])}")
        for i in range(16):
            lines.append(f"c fiber_meta m{i} {hex(B3_MA[i])}")
        lines += [
            "c fiber_trunk m7 W1",
            f"p cnf 32 {len(clauses)}",
        ] + clauses
        path.write_text("\n".join(lines) + "\n")

    def test_01_kat_runs_by_default_and_rejects_bad_kat(self):
        with tempfile.TemporaryDirectory() as td:
            cnf = Path(td) / "toy.cnf"
            self._make_toy_cnf(cnf, core_bits=4, free_bits=4, target_core=0x5, target_fiber=0x3, fiber_bits=4)
            # KAT runs by default (even without --fiber-kat).
            r = run_shaman(["-q", "--fiber-plugin", TOY_SO, cnf])
            self.assertEqual(r.returncode, 10, r.stdout + r.stderr)
            self.assertIn("[FIBER-KAT] PASS", r.stdout)

            r_bad = run_shaman(["-q", "--fiber-plugin", TOY_SO, "--fiber-args=bad_kat=1", cnf])
            self.assertEqual(r_bad.returncode, 2, r_bad.stdout + r_bad.stderr)
            self.assertIn("[FIBER-KAT] FAIL", r_bad.stderr)

    def test_02_toy_all_3_tiers_projected_cut_and_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "toy3.cnf"
            ledger = td / "ledger.jsonl"
            audit = td / "cuts.audit"
            core_vars, free_vars = self._make_toy_cnf(
                cnf, core_bits=8, free_bits=12, target_core=0xA5,
                target_fiber=0xB7, fiber_bits=8, bad_low2=3, free_role=True,
            )
            r = run_shaman([
                "-q", "--model", "--fiber-plugin", TOY_SO,
                "--fiber-threads=4", "--fiber-kat",
                "--fiber-ledger", ledger, "--fiber-audit", audit,
                cnf,
            ])
            self.assertEqual(r.returncode, 10, r.stdout + r.stderr)
            self.assertIn("[FIBER-KAT] PASS", r.stdout)
            self.assertIn("s SATISFIABLE", r.stdout)
            self.assertIn("c fiber-claim: source=tier2", r.stdout)
            self.assertIn("source=tier2", r.stdout)
            self.assertIn('"fiber":"0xb7"', r.stdout)
            self.assertIn('"verified":true', r.stdout)
            self.assertTrue(any(ln.startswith("v ") and ln.endswith(" 0") for ln in r.stdout.splitlines()))

            st = parse_stats(r.stdout)
            self.assertGreaterEqual(int(st["t0"].split("(")[0]), 1)
            self.assertGreaterEqual(int(st["t1"].split("(")[0]), 1)
            self.assertGreaterEqual(int(st["alg_cuts"]), 1)
            self.assertEqual(int(st["rej_inv"]), 0)
            self.assertEqual(int(st["rej_big"]), 0)

            # Audit invariant: EVERY projected algebraic cut uses ONLY t_core vars (0 t_free vars!).
            audit_lines = [ln.strip() for ln in audit.read_text().splitlines() if ln.strip()]
            self.assertGreaterEqual(len(audit_lines), 1)
            for ln in audit_lines:
                parts = ln.split()
                self.assertEqual(parts[1], "alg")
                k = int(parts[2])
                lits = [int(x) for x in parts[3:]]
                self.assertEqual(len(lits), k)
                self.assertLessEqual(k, 8)
                for l in lits:
                    self.assertIn(abs(l), core_vars)
                    self.assertNotIn(abs(l), free_vars)

            # Ledger invariant: valid v2 JSONL with HEADER + WIN + SURVIVOR entries and fingerprint.
            rows = [json.loads(ln) for ln in ledger.read_text().splitlines() if ln.strip()]
            statuses = {row["status"] for row in rows}
            self.assertIn("HEADER", statuses)
            self.assertIn("WIN", statuses)
            self.assertIn("SURVIVOR", statuses)
            fps = {row["fp"] for row in rows}
            self.assertEqual(len(fps), 1)
            self.assertEqual(len(next(iter(fps))), 64)
            for row in rows:
                self.assertTrue(row["trunk_hash64"].startswith("0x"))
                self.assertIsInstance(row["metadata"], dict)

    def test_03_cut_gate_rejects_oversize_and_oob_sound_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "gate.cnf"
            self._make_toy_cnf(
                cnf, core_bits=4, free_bits=5, target_core=0xA,
                target_fiber=0xB, fiber_bits=4,
            )
            r_big = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=oversize_test=1,tier0=0",
                "--fiber-max-cut-lits=6",
                cnf,
            ])
            # Soundness (P0-1): satisfiable CNF with kicks/rejected cuts MUST NEVER emit s UNSATISFIABLE!
            self.assertEqual(r_big.returncode, 0, r_big.stdout + r_big.stderr)
            self.assertIn("s UNKNOWN", r_big.stdout)
            self.assertNotIn("s UNSATISFIABLE", r_big.stdout)
            self.assertIn("downgraded UNSAT->UNKNOWN", r_big.stdout)
            st_big = parse_stats(r_big.stdout)
            self.assertGreaterEqual(int(st_big["rej_big"]), 1)

            r_oob = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=oob_test=1,tier0=0",
                "--fiber-max-cut-lits=6",
                cnf,
            ])
            self.assertEqual(r_oob.returncode, 0, r_oob.stdout + r_oob.stderr)
            self.assertIn("s UNKNOWN", r_oob.stdout)
            self.assertNotIn("s UNSATISFIABLE", r_oob.stdout)
            st_oob = parse_stats(r_oob.stdout)
            self.assertGreaterEqual(int(st_oob["rej_inv"]), 1)

    def test_04_unsat_drain_sound_downgrade_and_restart_zero_reopen_dedup(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "dedup.cnf"
            ledger = td / "dedup.jsonl"
            self._make_toy_cnf(
                cnf, core_bits=8, free_bits=2, target_core=0x55,
                target_fiber=0x11, fiber_bits=6, pin_core=0x55,
            )
            r1 = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=no_win=1,delay_ms=20,quotient_hash=1",
                "--fiber-threads=2", "--fiber-ledger", ledger,
                cnf,
            ])
            # P0-1: kicks were emitted -> default MUST downgrade to s UNKNOWN (rc 0), NEVER rc 20.
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            self.assertIn("s UNKNOWN", r1.stdout)
            self.assertNotIn("s UNSATISFIABLE", r1.stdout)
            st1 = parse_stats(r1.stdout)
            self.assertEqual(st1["t2"].split("(")[0], "1/1")
            self.assertGreaterEqual(int(st1["dedup_hits"]), 3)

            rows = [json.loads(ln) for ln in ledger.read_text().splitlines() if ln.strip()]
            self.assertTrue(any(row["status"] == "EXHAUSTED_UNSAT" and row.get("complete") is True for row in rows))

            # Restart with SAME CNF, SAME plugin, SAME args, SAME ledger -> reloads 128-bit key (0/0 Tier-2)!
            r2 = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=no_win=1,delay_ms=20,quotient_hash=1",
                "--fiber-threads=2", "--fiber-ledger", ledger,
                cnf,
            ])
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertIn("s UNKNOWN", r2.stdout)
            st2 = parse_stats(r2.stdout)
            self.assertGreaterEqual(int(st2["dedup_loaded"]), 1)
            self.assertGreaterEqual(int(st2["dedup_hits"]), 4)
            self.assertEqual(st2["t2"].split("(")[0], "0/0")

            # Opt-in --fiber-trust-plugin prints MODULO PLUGIN disclaimer before s UNSATISFIABLE.
            r3 = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=no_win=1,delay_ms=20,quotient_hash=1",
                "--fiber-threads=2", "--fiber-ledger", ledger,
                "--fiber-trust-plugin",
                cnf,
            ])
            self.assertEqual(r3.returncode, 20, r3.stdout + r3.stderr)
            self.assertIn("c fiber: UNSAT is MODULO PLUGIN", r3.stdout)
            self.assertIn("s UNSATISFIABLE", r3.stdout)

    def test_05_blake3_slide_demo_real_r3_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "b3_recover.cnf"
            ledger = td / "b3_ledger.jsonl"
            true_u10 = b3_compute_u10(B3_CV, B3_MA, B3_FLAGS)
            u10_lo = (true_u10 - 137) & 0xFFFFFFFF
            sum_val = (B3_CV[0] + B3_MA[0]) & 0xFFFFFFFF
            shifted_m0 = (B3_MA[0] + 0x12345) & 0xFFFFFFFF
            shifted_cv0 = (sum_val - shifted_m0) & 0xFFFFFFFF

            cv0_vars = list(range(1, 33))
            m0_vars = list(range(33, 65))
            clauses = []
            write_word_units(clauses, cv0_vars, shifted_cv0)
            write_word_units(clauses, m0_vars, shifted_m0)
            lines = [
                "c BLAKE3 R3 slide recovery demo",
                f"c fiber_meta flags {B3_FLAGS}",
                f"c fiber_meta cv0_tgt {hex(B3_CV[0])}",
                f"c fiber_meta sum_cv0_m0 {hex(sum_val)}",
                f"c fiber_meta u10_lo {hex(u10_lo)}",
                "c fiber_meta u10_span 512",
            ]
            for i in range(1, 8):
                lines.append(f"c fiber_meta cv{i} {hex(B3_CV[i])}")
            for i in range(1, 16):
                lines.append(f"c fiber_meta m{i} {hex(B3_MA[i])}")
            lines += [
                "c fiber_trunk cv0 W1",
                "c fiber_trunk m0 W33",
                "c fiber_trigger 0 cv0 m0",
                f"p cnf 64 {len(clauses)}",
            ] + clauses
            cnf.write_text("\n".join(lines) + "\n")

            r = run_shaman([
                "-q", "--fiber-plugin", B3_SO,
                "--fiber-kat", "--fiber-threads=2",
                "--fiber-ledger", ledger,
                cnf,
            ])
            self.assertEqual(r.returncode, 10, r.stdout + r.stderr)
            self.assertIn("[FIBER-KAT] PASS", r.stdout)
            self.assertIn("source=tier2", r.stdout)

            wline = [ln for ln in r.stdout.splitlines() if ln.startswith("c fiber-win:")][0]
            wjson = json.loads(wline.split("witness=", 1)[1])
            got_cv0 = int(wjson["cv0"], 16)
            got_m0 = int(wjson["m0"], 16)
            self.assertEqual(got_cv0, B3_CV[0])
            self.assertEqual(got_m0, B3_MA[0])
            self.assertEqual((got_cv0 + got_m0) & 0xFFFFFFFF, sum_val)
            cand_cv = list(B3_CV)
            cand_cv[0] = got_cv0
            cand_mA = list(B3_MA)
            cand_mA[0] = got_m0
            cand_mB = list(cand_mA)
            for idx, delta in B3_DM.items():
                cand_mB[idx] = (cand_mB[idx] + delta) & 0xFFFFFFFF
            self.assertEqual(
                blake3_ref.compress(cand_cv, cand_mA, 0, 64, B3_FLAGS, 3),
                blake3_ref.compress(cand_cv, cand_mB, 0, 64, B3_FLAGS, 3),
            )

    def test_06_blake3_g4_cone_partial_window_never_unsat_and_projects_m1(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "b3_g4cut.cnf"
            true_u10 = b3_compute_u10(B3_CV, B3_MA, B3_FLAGS)
            dead_u10_lo = (true_u10 + 0x10000000) & 0xFFFFFFFF
            sum_val = (B3_CV[0] + B3_MA[0]) & 0xFFFFFFFF

            lines = [
                "c BLAKE3 exact post-R0 G4-cone projection test (partial window -> sound UNKNOWN)",
                "c fiber_meta post_r0 1",
                f"c fiber_meta flags {B3_FLAGS}",
                f"c fiber_meta cv0_tgt {hex(B3_CV[0])}",
                f"c fiber_meta sum_cv0_m0 {hex(sum_val)}",
                f"c fiber_meta u10_lo {hex(dead_u10_lo)}",
                "c fiber_meta u10_span 64",
            ]
            for i in range(0, 8):
                lines.append(f"c fiber_meta cv{i} {hex(B3_CV[i])}")
            for i in range(0, 16):
                lines.append(f"c fiber_meta m{i} {hex(B3_MA[i])}")
            lines += [
                "c fiber_trunk cv0 1 2",
                "c fiber_trunk m0 3 4",
                "c fiber_trunk m5 5 6",
                "c fiber_trunk m7 7 8",
                "c fiber_trunk m8 9 10",
                "c fiber_trunk m15 11 12",
                "c fiber_trunk m1 13 14",
                "c fiber_trigger 0 cv0 m0",
                "p cnf 14 1",
                "1 -1 0",
            ]
            cnf.write_text("\n".join(lines) + "\n")

            r = run_shaman(["-q", "--fiber-plugin", B3_SO, "--fiber-kat", cnf])
            # P0-1 / P1-8: partial u10 window MUST downgrade to s UNKNOWN (rc 0), NEVER rc 20!
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("s UNKNOWN", r.stdout)
            self.assertNotIn("s UNSATISFIABLE", r.stdout)
            st = parse_stats(r.stdout)
            self.assertGreaterEqual(int(st["t0"].split("(")[0]), 1)
            # 12 excluded bits + 2 cone bits = 16384 assignments; G4-cone projection onto m1
            # kills each 2^12 excluded fiber in 1 projected kick (<= 8 Tier-1 calls total!).
            t1_calls = int(st["t1"].split("(")[0])
            self.assertLessEqual(t1_calls, 8, f"G4-cone kick failed to project away excluded vars: t1={t1_calls}")
            self.assertGreaterEqual(int(st["kicks"]), 1)

    def test_07_async_stress_multiple_threads(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "stress.cnf"
            ledger = td / "stress.jsonl"
            self._make_toy_cnf(
                cnf, core_bits=6, free_bits=4, target_core=0x2A,
                target_fiber=0x1F, fiber_bits=8,
            )
            r = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=tier0=0,delay_ms=5,quotient_hash=0,tier2_kick=1",
                "--fiber-threads=4", "--fiber-ledger", ledger,
                cnf,
            ])
            self.assertEqual(r.returncode, 10, r.stdout + r.stderr)
            self.assertIn("s SATISFIABLE", r.stdout)
            rows = [json.loads(ln) for ln in ledger.read_text().splitlines() if ln.strip()]
            self.assertTrue(any(row["status"] == "WIN" for row in rows))

    def test_08_zero_interference_and_lenient_comments_without_plugin(self):
        with tempfile.TemporaryDirectory() as td:
            cnf = Path(td) / "noplugin.cnf"
            # P3-3: malformed c fiber_trunk comment MUST NOT break plain mode without --fiber-plugin.
            cnf.write_text(
                "c fiber_trunk broken_no_vars\n"
                "c fiber_trigger 999 bogus\n"
                "p cnf 2 1\n"
                "1 2 0\n"
            )
            r = run_shaman(["-q", "--plain", cnf])
            self.assertEqual(r.returncode, 10, r.stdout + r.stderr)
            self.assertNotIn("c fiber stats:", r.stdout)
            self.assertIn("s SATISFIABLE", r.stdout)

            # Same malformed comment MUST fail when --fiber-plugin IS requested.
            r_fib = run_shaman(["-q", "--fiber-plugin", TOY_SO, cnf])
            self.assertEqual(r_fib.returncode, 2, r_fib.stdout + r_fib.stderr)

    def test_09_p0_1_genuine_unsat_preserved_while_tainted_unsat_downgraded(self):
        with tempfile.TemporaryDirectory() as td:
            cnf = Path(td) / "true_unsat.cnf"
            cnf.write_text(
                "c genuinely UNSAT formula\n"
                "c fiber_trunk t_core 1 2\n"
                "p cnf 2 2\n"
                "1 0\n"
                "-1 0\n"
            )
            r = run_shaman(["-q", "--fiber-plugin", TOY_SO, cnf])
            # Zero kicks, zero unverified cuts -> clean UNSAT proof preserved!
            self.assertEqual(r.returncode, 20, r.stdout + r.stderr)
            self.assertIn("s UNSATISFIABLE", r.stdout)

    def test_10_p0_2_ledger_rerun_sigkill_and_cross_instance_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf_a = td / "A.cnf"
            cnf_b = td / "B.cnf"
            ledger = td / "L.jsonl"
            self._make_toy_cnf(
                cnf_a, core_bits=8, free_bits=4, target_core=0x55,
                target_fiber=0x11, fiber_bits=6, pin_core=0x55,
            )
            self._make_toy_cnf(
                cnf_b, core_bits=8, free_bits=4, target_core=0x55,
                target_fiber=0x12, fiber_bits=6, pin_core=0x55,
            )
            # (a) Rerun SAT instance with its own ledger MUST stay SAT (WIN/SURVIVOR never poison dedup).
            r1 = run_shaman(["-q", "--fiber-plugin", TOY_SO, "--fiber-ledger", ledger, cnf_a])
            self.assertEqual(r1.returncode, 10, r1.stdout + r1.stderr)
            r2 = run_shaman(["-q", "--fiber-plugin", TOY_SO, "--fiber-ledger", ledger, cnf_a])
            self.assertEqual(r2.returncode, 10, r2.stdout + r2.stderr)
            st2 = parse_stats(r2.stdout)
            self.assertEqual(int(st2["dedup_loaded"]), 0)

            # (b) SIGKILL mid-scan leaves only HEADER + SURVIVOR -> restart with identical args MUST stay SAT.
            ledger_kill = td / "L_kill.jsonl"
            proc = subprocess.Popen(
                [str(SHAMAN), "-q", "--fiber-plugin", TOY_SO,
                 "--fiber-args=delay_ms=4000", "--fiber-ledger", str(ledger_kill), str(cnf_a)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
            )
            time.sleep(0.35)
            proc.kill()
            proc.communicate(timeout=5)
            self.assertTrue(ledger_kill.exists())
            r_restart = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=delay_ms=1", "--fiber-ledger", ledger_kill, cnf_a,
            ])
            self.assertEqual(r_restart.returncode, 10, r_restart.stdout + r_restart.stderr)

            # (c) Cross-instance ledger isolation: A's EXHAUSTED_UNSAT ledger MUST NOT poison B!
            ledger_x = td / "L_cross.jsonl"
            ra = run_shaman([
                "-q", "--fiber-plugin", TOY_SO, "--fiber-args=no_win=1",
                "--fiber-ledger", ledger_x, cnf_a,
            ])
            self.assertEqual(ra.returncode, 0, ra.stdout + ra.stderr)
            rb = run_shaman(["-q", "--fiber-plugin", TOY_SO, "--fiber-ledger", ledger_x, cnf_b])
            self.assertEqual(rb.returncode, 10, rb.stdout + rb.stderr)
            self.assertIn("ledger fingerprint mismatch", rb.stdout)
            self.assertEqual(int(parse_stats(rb.stdout)["dedup_loaded"]), 0)

    def test_11_p1_1_nonfalsified_cut_no_livelock_honors_time(self):
        with tempfile.TemporaryDirectory() as td:
            cnf = Path(td) / "r16.cnf"
            self._make_toy_cnf(
                cnf, core_bits=8, free_bits=12, target_core=0xA5,
                target_fiber=0xB7, fiber_bits=8,
            )
            t0 = time.monotonic()
            r = run_shaman([
                "-q", "--time=2", "--fiber-plugin", TOY_SO,
                "--fiber-args=oversize_test=1,tier0=0",
                cnf,
            ], timeout=10)
            wall = time.monotonic() - t0
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("s UNKNOWN", r.stdout)
            self.assertLess(wall, 4.0, f"livelock / --time ignored: wall={wall:.2f}s")
            self.assertGreaterEqual(int(parse_stats(r.stdout)["rej_inv"]), 1)

    def test_12_p1_2_fast_cancel_on_win_time_and_sigterm(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "cancel.cnf"
            self._make_toy_cnf(
                cnf, core_bits=4, free_bits=8, target_core=0x5,
                target_fiber=0x3, fiber_bits=4,
            )
            args = "delay_ms=100,quotient_hash=0,tier0=0"
            # (a) WIN cancels remaining ~255 queued 100ms jobs immediately (< 2s instead of 26s).
            ledger_w = td / "Lw.jsonl"
            t0 = time.monotonic()
            rw = run_shaman([
                "-q", "--fiber-plugin", TOY_SO, f"--fiber-args={args}",
                "--fiber-threads=1", "--fiber-ledger", ledger_w, cnf,
            ], timeout=10)
            wall_w = time.monotonic() - t0
            self.assertEqual(rw.returncode, 10, rw.stdout + rw.stderr)
            self.assertLess(wall_w, 2.0, f"WIN exit latency too high: {wall_w:.2f}s")

            # (b) --time=1 cancels remaining jobs immediately (< 2.5s instead of 26s).
            t0 = time.monotonic()
            rt = run_shaman([
                "-q", "--time=1", "--fiber-plugin", TOY_SO, f"--fiber-args=no_win=1,{args}",
                "--fiber-threads=1", cnf,
            ], timeout=10)
            wall_t = time.monotonic() - t0
            self.assertEqual(rt.returncode, 0, rt.stdout + rt.stderr)
            self.assertIn("s UNKNOWN", rt.stdout)
            self.assertLess(wall_t, 2.5, f"--time=1 overrun: {wall_t:.2f}s")

            # (c) SIGTERM exits gracefully with s UNKNOWN and valid flushed JSONL ledger.
            ledger_s = td / "Ls.jsonl"
            t0 = time.monotonic()
            proc = subprocess.Popen(
                [str(SHAMAN), "-q", "--fiber-plugin", TOY_SO, f"--fiber-args=no_win=1,{args}",
                 "--fiber-threads=1", "--fiber-ledger", str(ledger_s), str(cnf)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
            )
            time.sleep(0.35)
            proc.send_signal(signal.SIGTERM)
            out, err = proc.communicate(timeout=5)
            wall_s = time.monotonic() - t0
            self.assertEqual(proc.returncode, 0, out + err)
            self.assertIn("s UNKNOWN", out)
            self.assertLess(wall_s, 3.0)
            for ln in ledger_s.read_text().splitlines():
                if ln.strip():
                    json.loads(ln)

    def test_13_p1_3_p3_5_p3_6_cli_bounds_and_orphan_flags(self):
        with tempfile.TemporaryDirectory() as td:
            cnf = Path(td) / "cli.cnf"
            self._make_toy_cnf(cnf, core_bits=4, free_bits=4)
            bad_cases = [
                ["--fiber-plugin", TOY_SO, "--fiber-max-cut-lits=2000000000", cnf],
                ["--fiber-plugin", TOY_SO, "--fiber-max-cut-lits=0", cnf],
                ["--fiber-plugin", TOY_SO, "--fiber-max-cut-lits=abc", cnf],
                ["--fiber-plugin", TOY_SO, "--fiber-threads=9999", cnf],
                ["--fiber-plugin", TOY_SO, "--fiber-max-queue=0", cnf],
                ["--fiber-args=tier0=0", cnf],
                ["--fiber-threads=2", cnf],
                ["--fiber-kat", cnf],
                ["--fiber-trust-plugin", cnf],
            ]
            for argv in bad_cases:
                r = run_shaman(["-q"] + argv)
                self.assertEqual(r.returncode, 2, f"expected rc 2 for {argv}: got {r.returncode}\n{r.stderr}")

    def test_14_p1_4_tier2_bad_trunk_witness_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            cnf = Path(td) / "tw.cnf"
            self._make_toy_cnf(
                cnf, core_bits=8, free_bits=2, target_core=0x55,
                target_fiber=0x11, fiber_bits=6, pin_core=0x55,
            )
            r = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=bad_trunk_witness=1",
                cnf,
            ])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("Tier-2 claim rejected", r.stdout)
            self.assertIn("s UNKNOWN", r.stdout)
            self.assertNotIn("s SATISFIABLE", r.stdout)

    def test_15_p1_5_incompatible_modes_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "or.cnf"
            cnf.write_text("c fiber_trunk w 1 2 3\np cnf 3 1\n1 2 0\n")
            cl = td / "cl.txt"
            cl.write_text("-1 0\n")
            lit = td / "lit.txt"
            lit.write_text("1\n")
            out = td / "out.txt"
            combos = [
                ["--implied=" + str(cl), "--implied-out=" + str(out), "--conflicts=100"],
                ["--probe=1"],
                ["--assume=" + str(lit)],
                ["--lemmas=" + str(cl)],
                ["--learned=" + str(out)],
                ["--threads=2", "--share=4"],
                ["--keep=4"],
            ]
            for extra in combos:
                r = run_shaman(["-q", "--fiber-plugin", TOY_SO] + extra + [cnf])
                self.assertEqual(r.returncode, 2, f"expected rc 2 for {extra}: got {r.returncode}\n{r.stdout}{r.stderr}")

    def test_16_p1_6_p1_7_p1_8_blake3_post_r0_m7_dedup_and_window_safety(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            true_u10 = b3_compute_u10(B3_CV, B3_MA, B3_FLAGS)
            u10_near = (true_u10 - 137) & 0xFFFFFFFF
            u10_far = (true_u10 + 0x10000000) & 0xFFFFFFFF

            # (a) P1-6: post_r0 recovers the real verified BLAKE3-R3 collision!
            for inc_sum in (True, False):
                cnf = td / f"post_r0_{int(inc_sum)}.cnf"
                self._make_b3_post_r0_cnf(cnf, u10_near, 512, free_m7_bit=None, include_sum_meta=inc_sum)
                r = run_shaman(["-q", "--fiber-plugin", B3_SO, cnf])
                self.assertEqual(r.returncode, 10, r.stdout + r.stderr)
                wline = [ln for ln in r.stdout.splitlines() if ln.startswith("c fiber-win:")][0]
                wjson = json.loads(wline.split("witness=", 1)[1])
                self.assertEqual(int(wjson["cv0"], 16), B3_CV[0])
                self.assertEqual(int(wjson["m0"], 16), B3_MA[0])

            # (b) P1-7: post_r0 with m7 free bit 6 or bit 0 -> order-independent SAT with dedup on AND off!
            for bit in (6, 0):
                cnf = td / f"m7_free_b{bit}.cnf"
                self._make_b3_post_r0_cnf(cnf, u10_near, 512, free_m7_bit=bit)
                for extra in ([], ["--fiber-no-dedup"]):
                    r = run_shaman(["-q", "--fiber-plugin", B3_SO] + extra + [cnf])
                    self.assertEqual(r.returncode, 10, f"bit={bit} extra={extra}:\n{r.stdout}{r.stderr}")
                    self.assertIn("s SATISFIABLE", r.stdout)

            # (c) P1-8: missing u10 window refused (rc 2); far window -> sound s UNKNOWN (rc 0).
            cnf_def = td / "no_win_meta.cnf"
            self._make_b3_post_r0_cnf(cnf_def, None, None)
            r_def = run_shaman(["-q", "--fiber-plugin", B3_SO, cnf_def])
            self.assertEqual(r_def.returncode, 2, r_def.stdout + r_def.stderr)
            self.assertNotIn("s UNSATISFIABLE", r_def.stdout)

            cnf_far = td / "far_win.cnf"
            self._make_b3_post_r0_cnf(cnf_far, u10_far, 512)
            r_far = run_shaman(["-q", "--fiber-plugin", B3_SO, cnf_far])
            self.assertEqual(r_far.returncode, 0, r_far.stdout + r_far.stderr)
            self.assertIn("s UNKNOWN", r_far.stdout)
            self.assertNotIn("s UNSATISFIABLE", r_far.stdout)

    def test_17_p2_1_role_free_rejects_free_algebraic_cut(self):
        with tempfile.TemporaryDirectory() as td:
            cnf = Path(td) / "role.cnf"
            self._make_toy_cnf(cnf, core_bits=4, free_bits=4, free_role=True)
            r = run_shaman([
                "-q", "--fiber-plugin", TOY_SO,
                "--fiber-args=free_cut_test=1,tier0=0",
                cnf,
            ])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("s UNKNOWN", r.stdout)
            st = parse_stats(r.stdout)
            self.assertEqual(int(st["alg_cuts"]), 0)
            self.assertGreaterEqual(int(st["rej_inv"]), 1)

    def test_18_p2_2_torn_ledger_repair_and_io_error_taint(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "torn.cnf"
            ledger = td / "L.jsonl"
            self._make_toy_cnf(
                cnf, core_bits=6, free_bits=4, target_core=0x2A,
                target_fiber=0x15, fiber_bits=6,
            )
            r1 = run_shaman(["-q", "--fiber-plugin", TOY_SO, "--fiber-ledger", ledger, cnf])
            self.assertEqual(r1.returncode, 10, r1.stdout + r1.stderr)
            raw = ledger.read_bytes()
            ledger.write_bytes(raw[:-37])  # simulate mid-row SIGKILL tear
            r2 = run_shaman(["-q", "--fiber-plugin", TOY_SO, "--fiber-ledger", ledger, cnf])
            self.assertEqual(r2.returncode, 10, r2.stdout + r2.stderr)
            for ln in ledger.read_text().splitlines():
                if ln.strip():
                    json.loads(ln)  # EVERY line must be valid JSON after torn-tail repair!

            if os.path.exists("/dev/full") and os.access("/dev/full", os.W_OK):
                cnf_u = td / "ioerr.cnf"
                self._make_toy_cnf(cnf_u, core_bits=4, free_bits=2, pin_core=0x5)
                r_io = run_shaman([
                    "-q", "--fiber-plugin", TOY_SO,
                    "--fiber-args=no_win=1",
                    "--fiber-trust-plugin",
                    "--fiber-ledger", "/dev/full",
                    cnf_u,
                ])
                # Write error MUST taint run and override even --fiber-trust-plugin -> s UNKNOWN!
                self.assertEqual(r_io.returncode, 0, r_io.stdout + r_io.stderr)
                self.assertIn("s UNKNOWN", r_io.stdout)
                self.assertGreaterEqual(int(parse_stats(r_io.stdout)["io_err"]), 1)

    def test_19_p2_3_portfolio_threads_with_fiber(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cnf = td / "port.cnf"
            ledger = td / "port.jsonl"
            self._make_toy_cnf(
                cnf, core_bits=6, free_bits=4, target_core=0x2A,
                target_fiber=0x15, fiber_bits=6,
            )
            r = run_shaman([
                "-q", "--threads=4", "--fiber-plugin", TOY_SO,
                "--fiber-args=delay_ms=2", "--fiber-threads=3",
                "--fiber-ledger", ledger, cnf,
            ])
            self.assertEqual(r.returncode, 10, r.stdout + r.stderr)
            self.assertIn("s SATISFIABLE", r.stdout)
            for ln in ledger.read_text().splitlines():
                if ln.strip():
                    json.loads(ln)


if __name__ == "__main__":
    unittest.main(verbosity=2)
