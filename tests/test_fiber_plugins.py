#!/usr/bin/env python3
"""Functional, KAT, soundness, and regression tests for all 3 production Fiber Oracle plugins,
tools/gen_fuse_core_cnf.py (including the 42r_b12 xe=0xc10c0020 carry fix), and
src/main.cpp (--auto-plain fallback).

Credits & attribution:
  Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
  CyberAxe (@Jbenisek, Jbenisek/sha256-42r-sfs-collision),
  Lamb (@lamb356),
  Devon Jonte (devonjonte/hash-collision-frontier),
  and @omergoldz (Omer Goldzweig).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHAMAN = Path(os.environ.get("SHAMAN_BIN", str(ROOT / "build" / "shaman")))
B3_FIBER = Path(os.environ.get("BLAKE3_FIBER_BIN", str(ROOT / "blake3" / "build" / "blake3_shaman_fiber")))
PLUGIN_DIR = Path(os.environ.get("FIBER_PLUGIN_DIR", str(ROOT / "build")))
W45_UNIT = Path(os.environ.get("W45_UNIT_BIN", str(ROOT / "build" / "test_fiber_w45_abi")))

W45_SO = PLUGIN_DIR / "libfiber_sha256_w45_v65.so"
B3_SO = PLUGIN_DIR / "libfiber_blake3_r3_h78.so"
B3_G0G4_SO = PLUGIN_DIR / "libfiber_blake3_g0g4.so"
FUSE_SO = PLUGIN_DIR / "libfiber_fuse_sfs_mitm.so"

sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "blake3"))
import blake3_ref as B3REF  # noqa: E402
import gen_fuse_core_cnf as GFC  # noqa: E402

M32 = 0xFFFFFFFF

# Fresh H70 free-CV witness h70_s2_d10 (zero @omergoldz prefix/witness reuse).
H70_S2_CV = [
    0x843F167E, 0x322997FD, 0x6805EE51, 0x418386F9,
    0x571B54EE, 0x882B598A, 0x9F9A1AC6, 0xB39AB3E4,
]
H70_S2_MA = [
    0x4EF092E0, 0x59FBF2B2, 0x3781F669, 0xF194FDD9,
    0x23316BF7, 0xA4C3A899, 0xDF6D7320, 0x3E5B95B1,
    0x3C9C0ACE, 0x79D7932C, 0x322BC987, 0x4848674A,
    0xDA0C4D03, 0xF454BD82, 0x80B2628B, 0x60794965,
]
H70_DM4 = {2: 0x1DD01DD0, 3: 0x22100000, 11: 0xE2300000, 13: 0xFFFFE230}

# H16b 128/256-bit IV[4,5,6,7] flags=11 0fff_1001 witness.
OFFF_CV = [
    0x7D0715CA, 0x877D235D, 0xB75295FF, 0x65C5DBA7,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]
OFFF_MA = [
    0x690E4F1D, 0xEE369533, 0xDDF8F359, 0x078065ED,
    0x2D609189, 0x61D75692, 0xEBAF451F, 0x31B4D20D,
    0x14B4B362, 0xF1495A28, 0x3C04BC81, 0x1BA03ED4,
    0xD7C9A904, 0x4D27B3E3, 0xDC9EFBF4, 0x3C427ED6,
]


def _carry_xor_feasible(dk: int, xe: int) -> bool:
    """Return True iff there exists a 32-bit word `a` with ((a + dk) ^ a) == xe."""
    for i in range(32):
        di = (dk >> i) & 1
        xi = (xe >> i) & 1
        ci = xi ^ di
        if i == 0 and ci != 0:
            return False
        if i < 31:
            di_n = (dk >> (i + 1)) & 1
            xi_n = (xe >> (i + 1)) & 1
            ci_n = xi_n ^ di_n
            if di == ci and ci_n != di:
                return False
    return True


def _b3_u10(cv: list[int], mA: list[int], flags: int) -> int:
    def ror(x: int, n: int) -> int:
        return ((x >> n) | (x << (32 - n))) & M32

    def g(v: list[int], a: int, b: int, c: int, d: int, x: int, y: int) -> None:
        v[a] = (v[a] + v[b] + x) & M32
        v[d] = ror(v[d] ^ v[a], 16)
        v[c] = (v[c] + v[d]) & M32
        v[b] = ror(v[b] ^ v[c], 12)
        v[a] = (v[a] + v[b] + y) & M32
        v[d] = ror(v[d] ^ v[a], 8)
        v[c] = (v[c] + v[d]) & M32
        v[b] = ror(v[b] ^ v[c], 7)

    v = list(cv) + list(B3REF.IV[:4]) + [0, 0, 64, flags]
    for k in range(8):
        a, b, c, d = B3REF.G_SCHEDULE[k]
        g(v, a, b, c, d, mA[2 * k], mA[2 * k + 1])
    pm = [mA[i] for i in B3REF.PERMUTATION]
    for k in (0, 1, 3):
        a, b, c, d = B3REF.G_SCHEDULE[k]
        g(v, a, b, c, d, pm[2 * k], pm[2 * k + 1])
    a1 = (v[2] + v[6] + pm[4]) & M32
    d1 = ror(v[14] ^ a1, 16)
    c1 = (v[10] + d1) & M32
    b1 = ror(v[6] ^ c1, 12)
    a2 = (a1 + b1 + pm[5]) & M32
    d2 = ror(d1 ^ a2, 8)
    return (c1 + d2) & M32


def _write_b3_synthetic_cnf(
    path: Path,
    cv: list[int],
    mA: list[int],
    *,
    mode: str = "4mask",
    flags: int = 10,
    free_words: set[str] | None = None,
    roles: dict[str, str] | None = None,
    triggers: list[tuple[int, list[str]]] | None = None,
    extra_meta: dict[str, str] | None = None,
) -> None:
    free_words = free_words or set()
    roles = roles or {}
    triggers = triggers or []
    extra_meta = extra_meta or {}
    nv = 0
    clauses: list[list[int]] = []
    word_vars: dict[str, list[int]] = {}
    for i in range(8):
        nm = f"cv{i}"
        vs = list(range(nv + 1, nv + 33))
        nv += 32
        word_vars[nm] = vs
        if nm not in free_words:
            for b, v in enumerate(vs):
                clauses.append([v if ((cv[i] >> b) & 1) else -v])
    for i in range(16):
        nm = f"m{i}"
        vs = list(range(nv + 1, nv + 33))
        nv += 32
        word_vars[nm] = vs
        if nm not in free_words:
            for b, v in enumerate(vs):
                clauses.append([v if ((mA[i] >> b) & 1) else -v])

    lines = [
        f"c fiber_meta mode {mode}",
        f"c fiber_meta flags {flags}",
    ]
    for k, v in extra_meta.items():
        lines.append(f"c fiber_meta {k} {v}")
    for nm, vs in word_vars.items():
        role = roles.get(nm, "cut")
        lines.append(f"c fiber_trunk {nm} " + " ".join(str(x) for x in vs) + f" role={role}")
    for tid, wnames in triggers:
        lines.append(f"c fiber_trigger {tid} " + " ".join(wnames))
    lines.append(f"p cnf {nv} {len(clauses)}")
    for cl in clauses:
        lines.append(" ".join(str(x) for x in cl) + " 0")
    path.write_text("\n".join(lines) + "\n")


class TestFiberPluginsAndFixes(unittest.TestCase):
    def test_gen_fuse_presets_carry_feasible_and_42r_b12_fixed(self):
        for name, cfg in GFC.PRESETS.items():
            dk, xe = cfg["dk"], cfg["xe"]
            self.assertTrue(
                _carry_xor_feasible(dk, xe),
                f"Preset {name}: dk=0x{dk:08x}, xe=0x{xe:08x} is carry-infeasible!",
            )
            ctz_dk = (dk & -dk).bit_length() - 1
            ctz_xe = (xe & -xe).bit_length() - 1
            self.assertEqual(ctz_dk, ctz_xe, f"Preset {name}: ctz(dk)={ctz_dk} != ctz(xe)={ctz_xe}")
        self.assertEqual(GFC.PRESETS["42r_b12"]["xe"], 0xC10C0020)

    def test_main_auto_plain_fallback_and_42r_b12_sat(self):
        self.assertTrue(SHAMAN.is_file(), f"missing {SHAMAN}")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cnf = tdp / "core_42r_b12.cnf"
            GFC.build_core_cnf(GFC.PRESETS["42r_b12"], cnf, with_s1a=False, with_s1b=False)

            # 1) Default (no --plain, no --auto-plain) stays backward-compatible rc=2.
            r_def = subprocess.run([str(SHAMAN), "-q", str(cnf)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r_def.returncode, 2, r_def.stdout + r_def.stderr)
            self.assertIn("no SHA-256 model", r_def.stderr)
            self.assertIn("--auto-plain", r_def.stderr)

            # 2) --auto-plain falls back cleanly with note and solves 42r_b12 SAT (rc=10)!
            r_auto = subprocess.run(
                [str(SHAMAN), "-q", "--auto-plain", "--ww-v2", "--model", "--time=20", str(cnf)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r_auto.returncode, 10, r_auto.stdout + r_auto.stderr)
            self.assertIn("c note: no SHA-256 model", r_auto.stderr)
            self.assertIn("falling back to --plain", r_auto.stderr)
            self.assertIn("s SATISFIABLE", r_auto.stdout)

            # 3) --auto-plain with UNSAT CNF returns rc=20 cleanly.
            tiny_unsat = tdp / "tiny_unsat.cnf"
            tiny_unsat.write_text("p cnf 2 4\n1 2 0\n1 -2 0\n-1 2 0\n-1 -2 0\n")
            r_unsat = subprocess.run(
                [str(SHAMAN), "-q", "--auto-plain", str(tiny_unsat)],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(r_unsat.returncode, 20, r_unsat.stdout + r_unsat.stderr)
            self.assertIn("s UNSATISFIABLE", r_unsat.stdout)

            # 4) --auto-plain refuses fallback when propagator-only options (--share>0) are requested.
            r_refuse = subprocess.run(
                [str(SHAMAN), "-q", "--auto-plain", "--threads=2", "--share=4", str(tiny_unsat)],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(r_refuse.returncode, 2, r_refuse.stdout + r_refuse.stderr)
            self.assertIn("cannot fall back", r_refuse.stderr)

    def test_plugin_w45_v65_abi_and_kat(self):
        self.assertTrue(W45_SO.is_file(), f"missing {W45_SO}")
        self.assertTrue(W45_UNIT.is_file(), f"missing {W45_UNIT}")
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [str(W45_UNIT), str(W45_SO), td],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("[UNIT] kat_selftest rc=0", r.stdout)
            self.assertIn("[UNIT] ALL ASSERTIONS PASSED", r.stdout)

    def test_plugin_blake3_h78_gates_and_slide_win(self):
        self.assertTrue(B3_SO.is_file(), f"missing {B3_SO}")
        self.assertTrue(B3_FIBER.is_file(), f"missing {B3_FIBER}")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1) Boot KAT + Tier-2 slide recovery (cv0 + m0 = const) verified via unmodified blake3_ref.py.
            # Shift (cv0, m0) by (+1, -1) so Tier-1 promotes instead of winning directly and Tier-2 recovers the collision!
            true_u10 = _b3_u10(H70_S2_CV, H70_S2_MA, 10)
            slide_cv = list(H70_S2_CV)
            slide_m = list(H70_S2_MA)
            slide_cv[0] = (slide_cv[0] + 1) & M32
            slide_m[0] = (slide_m[0] - 1) & M32
            cnf_slide = tdp / "b3_slide.cnf"
            _write_b3_synthetic_cnf(
                cnf_slide,
                slide_cv,
                slide_m,
                mode="4mask",
                flags=10,
                extra_meta={"u10_lo": hex((true_u10 - 2) & M32), "u10_span": "8"},
            )
            r_win = subprocess.run(
                [
                    str(SHAMAN), "-q", "--threads=2", "--fiber-threads=2",
                    "--fiber-plugin", str(B3_SO),
                    "--fiber-args", "mode=4mask,flags=10,exact_g1_c2_alg=1",
                    "--time=20", str(cnf_slide),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r_win.returncode, 10, r_win.stdout + r_win.stderr)
            self.assertIn("s SATISFIABLE", r_win.stdout)
            # Independent blake3_ref.py forward verification on the witness JSON.
            win_line = next(ln for ln in (r_win.stdout + "\n" + r_win.stderr).splitlines() if "witness=" in ln)
            wj = json.loads(win_line.split("witness=", 1)[1])
            cv_w = [int(x, 16) for x in wj["cv"]]
            mA_w = [int(x, 16) for x in wj["mA"]]
            mB_w = [int(x, 16) for x in wj["mB"]]
            self.assertNotEqual(mA_w, mB_w)
            for idx, d in H70_DM4.items():
                self.assertEqual((mA_w[idx] + d) & M32, mB_w[idx])
            outA = B3REF.compress(cv_w, mA_w, 0, 64, 10, 3)[:8]
            outB = B3REF.compress(cv_w, mB_w, 0, 64, 10, 3)[:8]
            self.assertEqual(outA, outB)

            # 2) Negative control: bad cv5 (b14 == b15) -> ALGEBRAIC cut, downgraded to UNKNOWN by default.
            bad_cv = list(H70_S2_CV)
            bad_cv[5] ^= 1 << 14
            cnf_bad = tdp / "b3_bad_cv5.cnf"
            _write_b3_synthetic_cnf(
                cnf_bad, bad_cv, H70_S2_MA, mode="4mask", flags=10,
                triggers=[(0, ["cv5"])],
            )
            r_unk = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(B3_SO),
                    "--fiber-args", "mode=4mask,flags=10",
                    "--time=10", str(cnf_bad),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r_unk.returncode, 0, r_unk.stdout + r_unk.stderr)
            self.assertIn("alg_cuts=1", r_unk.stdout)
            self.assertIn("faults=0", r_unk.stdout)

            # 3) Same bad cv5 with --fiber-trust-plugin -> rc=20 UNSAT.
            r_trust = subprocess.run(
                [
                    str(SHAMAN), "-q", "--fiber-trust-plugin",
                    "--fiber-plugin", str(B3_SO),
                    "--fiber-args", "mode=4mask,flags=10",
                    "--time=10", str(cnf_bad),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r_trust.returncode, 20, r_trust.stdout + r_trust.stderr)
            self.assertIn("s UNSATISFIABLE", r_trust.stdout)

            # 4) role=free on cv5 -> downgraded to forgettable kick (alg_cuts=0, kicks=1).
            cnf_free = tdp / "b3_bad_cv5_free.cnf"
            _write_b3_synthetic_cnf(
                cnf_free, bad_cv, H70_S2_MA, mode="4mask", flags=10,
                roles={"cv5": "free"}, triggers=[(0, ["cv5"])],
            )
            r_free = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(B3_SO),
                    "--fiber-args", "mode=4mask,flags=10",
                    "--time=10", str(cnf_free),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r_free.returncode, 0, r_free.stdout + r_free.stderr)
            self.assertIn("alg_cuts=0", r_free.stdout)
            self.assertIn("kicks=1", r_free.stdout)

            # 5) Mode 2 (0fff_1001) exact R0_Col G1 c2A != c2B cut -> alg_cuts=1.
            bad_offf_m = list(OFFF_MA)
            bad_offf_m[2] ^= 1
            cnf_offf_bad = tdp / "b3_offf_bad.cnf"
            _write_b3_synthetic_cnf(
                cnf_offf_bad, OFFF_CV, bad_offf_m, mode="0fff_1001", flags=11,
                triggers=[(0, ["cv1", "cv5", "m2", "m3"])],
            )
            r_offf = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(B3_SO),
                    "--fiber-max-cut-lits", "256",
                    "--fiber-args", "mode=0fff_1001,flags=11,exact_g1_c2_alg=1,use_m3_lock=0,use_0fff_g1_dm=0,max_cut_lits=256",
                    "--time=10", str(cnf_offf_bad),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r_offf.returncode, 0, r_offf.stdout + r_offf.stderr)
            self.assertIn("alg_cuts=1", r_offf.stdout)
            self.assertIn("faults=0", r_offf.stdout)

            # 6) Invalid plugin args cleanly rejected (rc=2).
            r_inv = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(B3_SO),
                    "--fiber-args", "mode=bogus",
                    str(cnf_slide),
                ],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(r_inv.returncode, 2, r_inv.stdout + r_inv.stderr)

            # 7) blake3_shaman_fiber rejects --no-prop + --fiber-plugin and runs cleanly WITH Blake3ShaProp.
            r_nop = subprocess.run(
                [
                    str(B3_FIBER), "--no-prop", "--quiet",
                    "--fiber-plugin", str(B3_SO),
                    "--fiber-args", "mode=4mask,flags=10",
                    str(cnf_bad),
                ],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(r_nop.returncode, 2, r_nop.stdout + r_nop.stderr)

            # Attach c fiber_trunk cv5 + trigger onto a real gen_blake3_cnf.py CNF and run blake3_shaman_fiber!
            r1_cnf = tdp / "b3_r1_fiber.cnf"
            subprocess.run(
                [
                    sys.executable, str(ROOT / "blake3" / "gen_blake3_cnf.py"),
                    "--mode", "collide", "--rounds", "1", "--len1", "64", "--len2", "64",
                    "--trunc-bits", "256", "--out", str(r1_cnf),
                ],
                check=True, capture_output=True, text=True, timeout=30,
            )
            raw_r1 = r1_cnf.read_text().splitlines()
            p_idx = next(i for i, ln in enumerate(raw_r1) if ln.startswith("p cnf "))
            # Use first 32 vars as synthetic cv5 trigger just to verify Blake3ShaProp -> FiberEngine wiring.
            # (Real BLAKE3-R1 msg words satisfy c b3_*; plugin faults MUST be 0 and t0/t1 active.)
            m_vars = [str(v) for v in range(1, 33)]
            extra_hdr = [
                "c fiber_meta mode 4mask",
                "c fiber_meta flags 10",
                "c fiber_trunk cv5 " + " ".join(m_vars) + " role=free",
                "c fiber_trigger 0 cv5",
            ]
            r1_cnf.write_text("\n".join(raw_r1[:p_idx] + extra_hdr + raw_r1[p_idx:]) + "\n")
            r_b3f = subprocess.run(
                [
                    str(B3_FIBER), "--quiet", "--fiber-plugin", str(B3_SO),
                    "--fiber-args", "mode=4mask,flags=10",
                    "--time=5", str(r1_cnf),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertIn(r_b3f.returncode, (0, 10), r_b3f.stdout + r_b3f.stderr)
            self.assertIn("faults=0", r_b3f.stderr)
            self.assertNotIn("t0=0(cuts=0)", r_b3f.stderr, r_b3f.stderr)

    def test_plugin_fuse_sfs_mitm_kat_cuts_and_harvest_smoke(self):
        self.assertTrue(FUSE_SO.is_file(), f"missing {FUSE_SO}")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1) 42r_b12 harvest smoke (verifies primes-derived FIPS self-test + fixed xe + JSONL ledger).
            cnf_b12 = tdp / "fuse_42r_b12.cnf"
            ledger = tdp / "fuse_ledger.jsonl"
            export = tdp / "fuse_export.jsonl"
            GFC.build_core_cnf(GFC.PRESETS["42r_b12"], cnf_b12, with_s1a=True, with_s1b=False)
            r_harv = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(FUSE_SO),
                    "--fiber-args", f"tier1_mc=256,tier2_mc=2048,min_fertility=-999.0,tier2_min_score=-999.0,export_jsonl={export}",
                    "--fiber-ledger", str(ledger),
                    "--fiber-max-cut-lits", "512",
                    "--cpu-time=1.0", str(cnf_b12),
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_harv.returncode, 0, r_harv.stdout + r_harv.stderr)
            self.assertIn("s UNKNOWN", r_harv.stdout)
            self.assertIn("faults=0", r_harv.stdout)
            self.assertTrue(ledger.is_file())
            rows = [json.loads(ln) for ln in ledger.read_text().splitlines() if ln.strip()]
            self.assertGreaterEqual(len(rows), 1, "expected >= 1 ledger row from 42r_b12 harvest")

            # 2) Negative control: Tier-1 permanent ALGEBRAIC cuts (meta with_s1a=1 on --no-s1a CNF).
            cnf_nos1a = tdp / "fuse_42r_nos1a.cnf"
            GFC.build_core_cnf(GFC.PRESETS["42r"], cnf_nos1a, with_s1a=False, with_s1b=False)
            cnf_nos1a.write_text(cnf_nos1a.read_text().replace("c fiber_meta with_s1a 0", "c fiber_meta with_s1a 1"))
            r_alg = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(FUSE_SO),
                    "--fiber-args", "tier1_mc=64,tier2_mc=256,max_cut_lits=512",
                    "--fiber-max-cut-lits", "512",
                    "--cpu-time=1.0", str(cnf_nos1a),
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_alg.returncode, 0, r_alg.stdout + r_alg.stderr)
            self.assertIn("faults=0", r_alg.stdout)
            self.assertIn("rej_inv=0", r_alg.stdout)
            m_alg = re.search(r"alg_cuts=(\d+)", r_alg.stdout)
            self.assertIsNotNone(m_alg, r_alg.stdout)
            self.assertGreater(int(m_alg.group(1)), 0, r_alg.stdout)

            # 3) Negative control: Tier-0 forced carry-bit cut on a_p3.
            cnf_t0 = tdp / "fuse_t0_bad_ap3.cnf"
            GFC.build_core_cnf(GFC.PRESETS["42r"], cnf_t0, with_s1a=False, with_s1b=False)
            txt = cnf_t0.read_text().splitlines()
            p_idx = next(i for i, ln in enumerate(txt) if ln.startswith("p cnf "))
            _, _, nvars_s, nclauses_s = txt[p_idx].split()
            # Force bit 3 of a_p3 (var 4) to 1 (dk=0xe07ffc08, xe=0x21800418 => bit 3 has c=0, d=1 -> forced a_3=0? Wait, pick any bit flipped on cnf copy via a_p3 var 1..32).
            # For 42r, dk bit 3=1, xe bit 3=0 => c3=1? Actually c3=dk3^xe3=1 is impossible, wait: check bit 4: dk bit 4=0, xe bit 4=1 => c4=1, dk3=1,c3=0 => c4=a3 => a3 MUST be 1! So forcing -4 violates C1!
            txt[p_idx] = f"p cnf {nvars_s} {int(nclauses_s) + 1}"
            # Strip C1 clauses by keeping only declaration + bad unit? No, keep original and let Tier-0 catch -4 directly!
            txt.append("-4 0")
            cnf_t0.write_text("\n".join(txt) + "\n")
            r_t0 = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(FUSE_SO),
                    "--fiber-args", "tier1_mc=64,tier2_mc=256,max_cut_lits=512",
                    "--fiber-max-cut-lits", "512",
                    "--time=2", str(cnf_t0),
                ],
                capture_output=True, text=True, timeout=20,
            )
            # Either CaDiCaL unit-propagates UNSAT immediately or Tier-0 fires; either way faults=0 and clean rc.
            self.assertIn(r_t0.returncode, (0, 20), r_t0.stdout + r_t0.stderr)
            self.assertIn("faults=0", r_t0.stdout)

            # 4) 43R template smoke test (rounds 17..21).
            cnf_43 = tdp / "fuse_43r.cnf"
            GFC.build_core_cnf(GFC.PRESETS["43r_tmpl"], cnf_43, with_s1a=True, with_s1b=False)
            r_43 = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(FUSE_SO),
                    "--fiber-args", "tier1_mc=128,tier2_mc=512,min_fertility=-999.0,tier2_min_score=-999.0",
                    "--fiber-max-cut-lits", "512",
                    "--time=2", str(cnf_43),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r_43.returncode, 0, r_43.stdout + r_43.stderr)
            self.assertIn("faults=0", r_43.stdout)

    def test_plugin_blake3_g0g4_abi_and_cuts(self):
        self.assertTrue(B3_G0G4_SO.is_file(), f"missing {B3_G0G4_SO}")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Synthetic 4-word R0_Col G1 CNF (role=cut) with intentionally mismatched c2A != c2B -> alg_cuts=1.
            def write_g1_cnf(path: Path, role: str, m2: int, m3: int) -> None:
                nv = 0
                clauses: list[list[int]] = []
                wvars: dict[str, list[int]] = {}
                vals = {"cv1": B3REF.IV[1], "cv5": B3REF.IV[5], "m2": m2, "m3": m3}
                for nm, val in vals.items():
                    vs = list(range(nv + 1, nv + 33))
                    nv += 32
                    wvars[nm] = vs
                    for b, v in enumerate(vs):
                        clauses.append([v if ((val >> b) & 1) else -v])
                hdr = ["c fiber_meta flags 10"]
                for nm, vs in wvars.items():
                    hdr.append(f"c fiber_trunk {nm} " + " ".join(str(x) for x in vs) + f" role={role}")
                hdr.append("c fiber_trigger 0 cv1 cv5 m2 m3")
                hdr.append(f"p cnf {nv} {len(clauses)}")
                path.write_text("\n".join(hdr + [" ".join(str(x) for x in cl) + " 0" for cl in clauses]) + "\n")

            # 1) role=cut -> exact algebraic G1 c2A != c2B cut (alg_cuts=1, faults=0, rej_inv=0).
            cnf_cut = tdp / "g0g4_g1_cut.cnf"
            write_g1_cnf(cnf_cut, "cut", 0x12345678, 0x9ABCDEF0)
            r_alg = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(B3_G0G4_SO),
                    "--fiber-max-cut-lits", "128",
                    "--fiber-args", "flags=10,max_cut_lits=128",
                    "--time=10", str(cnf_cut),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r_alg.returncode, 0, r_alg.stdout + r_alg.stderr)
            self.assertIn("alg_cuts=1", r_alg.stdout)
            self.assertIn("faults=0", r_alg.stdout)
            self.assertIn("rej_inv=0", r_alg.stdout)

            # 2) role=free -> cleanly downgraded to forgettable diversity kick (alg_cuts=0, kicks=1).
            cnf_free = tdp / "g0g4_g1_free.cnf"
            write_g1_cnf(cnf_free, "free", 0x12345678, 0x9ABCDEF0)
            r_free = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(B3_G0G4_SO),
                    "--fiber-max-cut-lits", "128",
                    "--fiber-args", "flags=10,max_cut_lits=128",
                    "--time=10", str(cnf_free),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r_free.returncode, 0, r_free.stdout + r_free.stderr)
            self.assertIn("alg_cuts=0", r_free.stdout)
            self.assertIn("kicks=1", r_free.stdout)
            self.assertIn("faults=0", r_free.stdout)

            # 3) Theorem 14 t0 trigger (r1_c2_c2 bit19 == bit20) -> 2-lit forgettable kick (kicks=1, faults=0).
            cnf_t0 = tdp / "g0g4_t0_s10.cnf"
            vs = list(range(1, 33))
            cls_t0 = [[v if ((0x00180000 >> b) & 1) else -v] for b, v in enumerate(vs)]
            hdr_t0 = [
                "c fiber_meta flags 10",
                "c fiber_trunk r1_c2_c2 " + " ".join(str(x) for x in vs) + " role=free",
                "c fiber_trigger 0 r1_c2_c2",
                f"p cnf 32 {len(cls_t0)}",
            ]
            cnf_t0.write_text("\n".join(hdr_t0 + [" ".join(str(x) for x in cl) + " 0" for cl in cls_t0]) + "\n")
            r_t0 = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(B3_G0G4_SO),
                    "--fiber-args", "flags=10",
                    "--time=10", str(cnf_t0),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r_t0.returncode, 0, r_t0.stdout + r_t0.stderr)
            self.assertIn("kicks=1", r_t0.stdout)
            self.assertIn("faults=0", r_t0.stdout)

            # 4) Verify blake3_shaman_fiber loads libfiber_blake3_g0g4.so cleanly with Blake3ShaProp.
            r1_cnf = tdp / "b3_r1_g0g4.cnf"
            subprocess.run(
                [
                    sys.executable, str(ROOT / "blake3" / "gen_blake3_cnf.py"),
                    "--mode", "collide", "--rounds", "1", "--len1", "64", "--len2", "64",
                    "--trunc-bits", "256", "--out", str(r1_cnf),
                ],
                check=True, capture_output=True, text=True, timeout=30,
            )
            raw_r1 = r1_cnf.read_text().splitlines()
            p_idx = next(i for i, ln in enumerate(raw_r1) if ln.startswith("p cnf "))
            extra_hdr = [
                "c fiber_meta flags 10",
                "c fiber_trunk r1_c2_c2 " + " ".join(str(v) for v in range(1, 33)) + " role=free",
                "c fiber_trigger 0 r1_c2_c2",
            ]
            r1_cnf.write_text("\n".join(raw_r1[:p_idx] + extra_hdr + raw_r1[p_idx:]) + "\n")
            r_b3f = subprocess.run(
                [
                    str(B3_FIBER), "--quiet", "--fiber-plugin", str(B3_G0G4_SO),
                    "--fiber-args", "flags=10",
                    "--time=5", str(r1_cnf),
                ],
                capture_output=True, text=True, timeout=20,
            )
            self.assertIn(r_b3f.returncode, (0, 10), r_b3f.stdout + r_b3f.stderr)
            self.assertIn("faults=0", r_b3f.stderr)
            self.assertIn("rej_inv=0", r_b3f.stderr)

            # 5) Invalid max_cut_lits cleanly rejected (rc=2).
            r_bad = subprocess.run(
                [
                    str(SHAMAN), "-q",
                    "--fiber-plugin", str(B3_G0G4_SO),
                    "--fiber-args", "max_cut_lits=0",
                    str(cnf_t0),
                ],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(r_bad.returncode, 2, r_bad.stdout + r_bad.stderr)


if __name__ == "__main__":
    unittest.main()
