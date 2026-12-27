#!/usr/bin/env python3
"""Self-contained unit tests for R=40..42 comment-only Q-CNF helper tools.

Zero external fixture paths; safe under `python3 -O -B`.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestR40Tools(unittest.TestCase):
    def test_attach_r40_deltas_selftest(self) -> None:
        script = ROOT / "tools" / "attach_r40_deltas.py"
        if not script.is_file():
            self.fail(f"missing {script}")
        proc = subprocess.run(
            [sys.executable, "-B", str(script), "--self-test"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"attach_r40_deltas --self-test failed (rc={proc.returncode})\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertIn("PASS attach_r40_deltas self-test", proc.stdout)

    def test_attach_fiber_r40_trunks_selftest(self) -> None:
        script = ROOT / "tools" / "attach_fiber_r40_trunks.py"
        if not script.is_file():
            self.fail(f"missing {script}")
        proc = subprocess.run(
            [sys.executable, "-B", str(script), "--self-test", "--no-solver"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"attach_fiber_r40_trunks --self-test failed (rc={proc.returncode})\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertIn("[PASS] synth R=40 sh=0 b=28", proc.stdout)
        self.assertIn("[PASS] synth R=42 sh=2 b=31", proc.stdout)


if __name__ == "__main__":
    unittest.main()
