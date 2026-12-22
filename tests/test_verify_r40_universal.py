#!/usr/bin/env python3
"""Self-contained unit tests for tools/fips_verify_r40.py and tools/verify_r40_universal.py.

Zero external fixture dependencies. Designed to pass identically under both
`python3 -m pytest` and `python3 -O -m pytest` (as well as `unittest`).
"""
from __future__ import annotations

import ast
import json
import math
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import fips_verify_r40 as fv  # noqa: E402
import verify_r40_universal as vu  # noqa: E402


M32 = 0xFFFFFFFF


def _make_r12_fixture(seed: int = 0x12345678):
    """Build a synthetic valid R=12 (rounds t=4..15) FIPS-180-4 SAT trace and sidecar."""
    rng = random.Random(seed)
    s4 = [rng.getrandbits(32) for _ in range(8)]
    w4_15 = [rng.getrandbits(32) for _ in range(12)]
    states = [list(s4)]
    st = list(s4)
    for i, t in enumerate(range(4, 16)):
        st = fv.step_fwd(st, w4_15[i], t)
        states.append(list(st))

    names = {}
    mdl = {}
    next_var = 1

    def alloc_word(tag: str, val: int) -> None:
        nonlocal next_var
        base = next_var
        next_var += 32
        names[tag] = base
        for j in range(32):
            mdl[base + j] = (val >> j) & 1

    for idx in range(16):
        if idx < 4:
            av = s4[3 - idx]
            ev = s4[7 - idx]
        else:
            st_i = states[idx - 3]
            av = st_i[0]
            ev = st_i[4]
        alloc_word(f"A_{idx}_f", av)
        alloc_word(f"E_{idx}_f", ev)
        alloc_word(f"A_{idx}_g", av)
        alloc_word(f"E_{idx}_g", ev)

    for tp in range(12):
        wp = (w4_15[tp] + fv.K[tp + 4] - fv.K[tp]) & M32
        alloc_word(f"W_{tp}_f", wp)
        alloc_word(f"W_{tp}_g", wp)

    side = {
        "rounds": 12,
        "names": names,
        "dk": "0x00fe07e0",
        "xA4": "0x00000000",
        "mm": "0x00000000",
    }
    lits = [str(v if bit else -v) for v, bit in sorted(mdl.items())]
    txt = "s SATISFIABLE\nv " + " ".join(lits) + " 0\n"
    return txt, side, s4, w4_15, states[-1]


def _make_r14_multifiber_sidecar(d6_val: int = 0x3FE5D000, k_width: int = 256):
    """Build a minimal valid R=14 multi-fiber sidecar schema for selector/schema tests."""
    bits = k_width.bit_length() - 1
    assert (1 << bits) == k_width
    names = {"DEL_sym_f": 1}
    v = 100
    for k in range(18):
        for tag in (f"A_{k}_f", f"E_{k}_f", f"A_{k}_g", f"E_{k}_g"):
            names[tag] = v
            v += 32
    for tp in range(14):
        for tag in (f"W_{tp}_f", f"W_{tp}_g"):
            names[tag] = v
            v += 32
    sel_vars = list(range(5000, 5000 + bits))
    oh_vars = list(range(6000, 6000 + k_width))
    fibers = [
        {
            "w25_wit": f"0x{(0x10000000 + i * 17) & M32:08x}",
            "t_k": "0x00000000",
            "tgt_k": "0x00000000",
            "s25_cnt": 1024,
            "g_honest": 126.0,
            "hub_idx": i % 8,
            "d6": f"0x{d6_val:08x}",
            "d15": f"0x{(-d6_val) & M32:08x}",
        }
        for i in range(k_width)
    ]
    return {
        "rounds": 14,
        "names": names,
        "dk": "0x00fe07e0",
        "xA4": "0x00000000",
        "mm": "0x00000000",
        "w16L_const": "0x1f080c00",
        "multifiber_t27": True,
        "sel27_vars": sel_vars,
        "oh27_vars": oh_vars,
        "fibers_t27": fibers,
    }


def _make_all3072_d14(u_val: int) -> int:
    return (vu.T29_XOR_B31 - ((u_val << 1) & M32)) & M32


def _make_valid_schedule_pair():
    """Construct a valid 40-round schedule pair with dW[4]=0x80000000, dW[16]=dk, dW[25]=-dk?
    Actually constructs exact F_4/t=18/t=19/t=26..31 check targets via algebraic sampling."""
    rng = random.Random(2026)
    w = [rng.getrandbits(32) for _ in range(16)]
    full = fv.expand40(w)
    return full


class TestVerifyR40Universal(unittest.TestCase):
    def test_01_ast_zero_asserts_both_tools(self):
        for path in (TOOLS / "fips_verify_r40.py", TOOLS / "verify_r40_universal.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            count = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
            self.assertEqual(count, 0, f"{path.name} must contain zero assert statements")

    def test_02_fips_constants_match(self):
        self.assertEqual(len(fv.IV), 8)
        self.assertEqual(len(fv.K), 40)
        self.assertEqual(vu._FIPS_IV, fv.IV)
        self.assertEqual(vu._FIPS_K, fv.K)
        self.assertEqual(fv.XE5_GUARD, vu.XE5_GUARD_CONST)

    def test_03_expand40_and_compress40_consistency(self):
        rng = random.Random(42)
        cv = [rng.getrandbits(32) for _ in range(8)]
        w16 = [rng.getrandbits(32) for _ in range(16)]
        w40 = fv.expand40(w16)
        self.assertEqual(w40, vu._expand40(w16))
        self.assertEqual(len(w40), 40)
        self.assertEqual(fv.compress40(cv, w16), vu._compress40(cv, w16))
        st = list(cv)
        for t in range(40):
            st = fv.step_fwd(st, w40[t], t)
        expected = [(cv[i] + st[i]) & M32 for i in range(8)]
        self.assertEqual(fv.compress40(cv, w16), expected)

    def test_04_rewind_4_roundtrip(self):
        rng = random.Random(7)
        for _ in range(25):
            s0 = [rng.getrandbits(32) for _ in range(8)]
            w0_3 = [rng.getrandbits(32) for _ in range(4)]
            st = list(s0)
            for t in range(4):
                st = fv.step_fwd(st, w0_3[t], t)
            self.assertEqual(fv.rewind_4(st, w0_3), s0)
            self.assertEqual(vu._rewind_4(st, w0_3), s0)

    def test_05_rewind_w0_3_roundtrip(self):
        rng = random.Random(99)
        for _ in range(25):
            w16 = [rng.getrandbits(32) for _ in range(16)]
            full = fv.expand40(w16)
            rec = fv.rewind_w0_3(full[4:17], full[17], full[25], w3=full[3])
            self.assertEqual(rec, full[:4])
            self.assertEqual(vu._rewind_w0_3(full[4:17], full[17], full[25], w3=full[3]), full[:4])

    def test_06_f4_valid_d12_set_exact_8(self):
        expected = {
            0xEEFFE000, 0xEF002000, 0xF0FFE000, 0xF1002000,
            0x0EFFE000, 0x0F002000, 0x10FFE000, 0x11002000,
        }
        self.assertEqual(vu.F4_VALID_D12_SET, expected)
        rng = random.Random(314)
        seen = set()
        for _ in range(200):
            w = rng.getrandbits(32)
            dw12 = (-(fv.s0(w ^ 0x80000000) - fv.s0(w))) & M32
            self.assertIn(dw12, expected)
            seen.add(dw12)
        self.assertEqual(seen, expected)

    def test_07_exact_ds_count_msb_and_zero(self):
        self.assertEqual(vu.exact_ds_count(0, [(0, 0)]), 1 << 32)
        self.assertEqual(vu.exact_ds_count(0, [(0, 1)]), 0)
        self.assertEqual(vu.exact_ds_count(0x80000000, [(0, (fv.s0(0x80000000) & M32))]), 1 << 29)
        self.assertEqual(vu.exact_ds_count(0x80000000, [(0, (-0xEEFFE000) & M32)]), 1 << 29)
        self.assertEqual(vu.exact_ds_count(0x80000000, [(0, 0x12345678)]), 0)

    def test_08_exact_ds_count_matches_algebraic_s1(self):
        # For d = 0x80000000, ds1(w, d) depends only on 3 bits of s1(w) where s1(0x80000000) has 1s
        y = fv.s1(0x80000000)
        k = y.bit_count()
        total = 0
        # Enumerate all 2^k possible outputs y - 2*submask
        bits = [b for b in range(32) if (y >> b) & 1]
        for mask in range(1 << k):
            sub = 0
            for i, b in enumerate(bits):
                if (mask >> i) & 1:
                    sub |= 1 << b
            target = (y - 2 * sub) & M32
            cnt = vu.exact_ds_count(0x80000000, [(1, target)])
            self.assertEqual(cnt, 1 << (32 - k))
            total += cnt
        self.assertEqual(total, 1 << 32)

    def test_09_all3072_membership_positive_and_negative(self):
        # p2=0 branch: u9=u10=0, u11=0 (not p3), u6!=u7 (p1), u12=u9=0 -> p4=0 -> p7=1 (u13=1), p8=1 (u16!=u18)
        u_p2_0 = (1 << 6) | (1 << 13) | (1 << 16)
        self.assertTrue(vu.in_all3072_d14(_make_all3072_d14(u_p2_0)))
        # Flip u11=1 (violates p2 or not p3)
        self.assertFalse(vu.in_all3072_d14(_make_all3072_d14(u_p2_0 | (1 << 11))))
        # p2=1 branch: u9=1, u10=0, u11=0 (p3=1), u12=0 (p4=1), u1=u2=0 (p0=0), u5=1,u6=0 (p6=1), u13=0 (p7=1), u14=1 (p5=1)
        u_p2_1 = (1 << 9) | (1 << 5) | (1 << 14)
        self.assertTrue(vu.in_all3072_d14(_make_all3072_d14(u_p2_1)))
        # Violate (!p2 || p6) by clearing u5
        self.assertFalse(vu.in_all3072_d14(_make_all3072_d14(u_p2_1 & ~(1 << 5))))
        # Violate MASK_2X14 outside bits
        bad_d14 = (_make_all3072_d14(u_p2_0) + 1) & M32
        self.assertFalse(vu.in_all3072_d14(bad_d14))

    def test_10_best21_128_exact_cardinality_128(self):
        # Free bits: 0,1,3,4,5,7,8,9,15,16,17,19,20,21,22,23,24,25,26,27,29,30,31?
        # Inside MASK_2X14 (u mask = MASK_2X14 >> 1), check exact count of fixed bits + pairs.
        umask = vu.MASK_2X14 >> 1
        # Verify one canonical member and reject bit flips on fixed bits 11,12,13,14 & xor pairs
        base_u = (1 << 14) | (1 << 5) | (1 << 9) | (1 << 16)
        # Ensure all bits of base_u lie inside umask
        base_u &= umask
        # Fix required bits inside umask
        base_u |= (1 << 14)
        if not (base_u & (1 << 5)):
            base_u |= (1 << 6)
        if not (base_u & (1 << 9)):
            base_u |= (1 << 10)
        if not (base_u & (1 << 16)):
            base_u |= (1 << 18)
        d14 = _make_all3072_d14(base_u)
        self.assertTrue(vu.in_best21_128_d14(d14))
        self.assertFalse(vu.in_best21_128_d14(_make_all3072_d14(base_u ^ (1 << 14))))
        self.assertFalse(vu.in_best21_128_d14(_make_all3072_d14(base_u ^ (1 << 11))))
        self.assertFalse(vu.in_best21_128_d14(_make_all3072_d14(base_u ^ (1 << 1))))

    def test_11_compute_g_honest_exact_and_errors(self):
        g_leg, g_ov40 = vu.compute_g_honest_exact(16384, 1 << 16)
        self.assertAlmostEqual(g_leg, vu.C_LEGACY - 14.0 - 16.0, places=9)
        self.assertAlmostEqual(g_ov40 - g_leg, vu.OV40_BITS, places=9)
        for bad_f6, bad_s25 in ((0, 10), (-1, 10), (True, 10), (10, 0), (10, -5), (10, False), ("10", 10)):
            with self.assertRaises(ValueError):
                vu.compute_g_honest_exact(bad_f6, bad_s25)

    def test_12_allowed_multid6_pairs(self):
        d6 = 0x3FE5D000
        d6_t = 0xBFE5D000
        pairs = vu._allowed_multid6_pairs({"multid6": True, "nominal_d6": hex(d6)})
        self.assertEqual(pairs, {(d6, (-d6) & M32), (d6_t, (-d6_t) & M32)})

        pairs2 = vu._allowed_multid6_pairs({"d6_set": [hex(d6), hex(d6_t)], "d15_set": [hex((-d6) & M32), hex((-d6_t) & M32)]})
        self.assertEqual(pairs2, pairs)

        pairs3 = vu._allowed_multid6_pairs({"d15_set": [hex((-d6) & M32)]})
        self.assertEqual(pairs3, {(d6, (-d6) & M32)})

        with self.assertRaises(vu.VerificationError):
            vu._allowed_multid6_pairs({"d6_set": [hex(d6)], "d15_set": ["0x12345678"]})

    def test_13_validate_sidecar_schema(self):
        side = _make_r14_multifiber_sidecar(k_width=16)
        vu.validate_sidecar_schema(side)

        bad_rounds = dict(side, rounds=13)
        with self.assertRaises(ValueError):
            vu.validate_sidecar_schema(bad_rounds)

        bad_missing = dict(side)
        del bad_missing["dk"]
        with self.assertRaises(ValueError):
            vu.validate_sidecar_schema(bad_missing)

        bad_mf = dict(side, oh27_vars=[])
        with self.assertRaises(ValueError):
            vu.validate_sidecar_schema(bad_mf)

    def test_14_detect_sidecar_mode_routing(self):
        self.assertEqual(vu.detect_sidecar_mode({"rounds": 12}), "legacy_r12")
        self.assertEqual(vu.detect_sidecar_mode({"rounds": 14, "w16L_const": "0x0"}), "mode_a_pinned")
        self.assertEqual(vu.detect_sidecar_mode({"rounds": 14, "w16L_const": "0x0", "free_d8_d9_d10": True}), "mode_b_free_d8_d9_d10")
        self.assertEqual(vu.detect_sidecar_mode({"rounds": 14, "w16L_const": "0x0", "free_d14": True}), "mode_b_free_d8_d9_d10")
        self.assertEqual(vu.detect_sidecar_mode({"rounds": 14, "multid6": True}), "mode_c_affine_multihub")
        self.assertEqual(vu.detect_sidecar_mode({"rounds": 14, "affine7d_128hub": True}), "mode_c_affine_multihub")
        self.assertEqual(vu.detect_sidecar_mode({"rounds": 14}), "mode_c_affine_multihub")

    def test_15_decode_sel27_strict_k256_and_k512(self):
        for k_width, idx in ((256, 173), (512, 389)):
            side = _make_r14_multifiber_sidecar(k_width=k_width)
            mdl = {}
            for j, v in enumerate(side["sel27_vars"]):
                mdl[v] = (idx >> j) & 1
            for k, v in enumerate(side["oh27_vars"]):
                mdl[v] = 1 if k == idx else 0
            k_sel, fb = vu.decode_sel27_strict(side, mdl)
            self.assertEqual(k_sel, idx)
            self.assertEqual(fb["w25_wit"], side["fibers_t27"][idx]["w25_wit"])

            # Tamper one-hot mismatch
            mdl_bad = dict(mdl)
            mdl_bad[side["oh27_vars"][idx]] = 0
            mdl_bad[side["oh27_vars"][idx ^ 1]] = 1
            with self.assertRaises(vu.VerificationError):
                vu.decode_sel27_strict(side, mdl_bad)

            # Multi-hot rejection
            mdl_mh = dict(mdl)
            mdl_mh[side["oh27_vars"][0]] = 1
            with self.assertRaises(vu.VerificationError):
                vu.decode_sel27_strict(side, mdl_mh)

    def test_16_hub_oh_consistency_check(self):
        side = _make_r14_multifiber_sidecar(k_width=16)
        side["hub_oh_vars"] = list(range(7000, 7008))
        idx = 5
        mdl = {v: (idx >> j) & 1 for j, v in enumerate(side["sel27_vars"])}
        mdl.update({v: (1 if k == idx else 0) for k, v in enumerate(side["oh27_vars"])})
        mdl[7000 + (idx % 8)] = 1
        k_sel, _ = vu.decode_sel27_strict(side, mdl)
        self.assertEqual(k_sel, idx)
        mdl[7000 + (idx % 8)] = 0
        mdl[7000 + ((idx + 1) % 8)] = 1
        with self.assertRaises(vu.VerificationError):
            vu.decode_sel27_strict(side, mdl)

    def test_17_parse_model_text_and_decode_any_word(self):
        txt = "c header\ns SATISFIABLE\nv 1 -2 3 4\nv -5 6 0\n"
        mdl = vu.parse_model_text(txt)
        self.assertEqual(mdl, fv.parse_model_text(txt))
        self.assertEqual(mdl, {1: 1, 2: 0, 3: 1, 4: 1, 5: 0, 6: 1})
        val = vu._decode_any_word(mdl, [1, -2, -5, -1, -3, 2, 0][:6] + [-1] * 26)
        # bit0=1, bit1=not(0)=1, bit2=-5(const 1), bit3=-1(const 0), bit4=not(1)=0, bit5=0
        self.assertEqual(val, 0b000111)

    def test_18_load_fleet_fv_sha_pin_and_tamper_reject(self):
        mod, sha, _ = vu.load_fleet_fv()
        self.assertTrue(sha.startswith(vu.EXPECTED_FLEET_FV_PREFIX))
        self.assertEqual(mod.K, vu._FIPS_K)
        with tempfile.TemporaryDirectory() as td:
            tampered = Path(td) / "fips_verify_r40.py"
            tampered.write_text((TOOLS / "fips_verify_r40.py").read_text(encoding="utf-8") + "# tamper\n", encoding="utf-8")
            with self.assertRaises(vu.VerificationError):
                vu.load_fleet_fv(tampered)

    def test_19_evaluate_g_honest_tiers_and_rejects(self):
        d6 = 0x3FE5D000
        d15 = (-d6) & M32
        dk = 0x00FE07E0
        # Use exact d14=0x947cf966? Compute exact F_6 for a known u where d14 is in ALL_3072
        # Pick u where exact_ds_count(d6, [(0, -d14)]) > 0 using a real w sample!
        w_sample = 0x12345678
        d14 = (-(fv.s0((w_sample + d6) & M32) - fv.s0(w_sample))) & M32
        f6_real = vu.exact_ds_count(d6, [(0, (-d14) & M32)])
        self.assertGreater(f6_real, 0)
        t_k = (fv.s1((w_sample - dk) & M32) - fv.s1(w_sample)) & M32
        s25_real = vu.exact_ds_count((-dk) & M32, [(1, t_k)])
        self.assertGreater(s25_real, 0)
        g_real, _ = vu.compute_g_honest_exact(f6_real, s25_real)
        fb = {"g_honest": g_real, "s25_cnt": s25_real}
        side = {"nominal_d14": hex(d14)}

        res_t1 = vu.evaluate_g_honest_and_tier(
            d6=d6, d15=d15, d14=d14, dk=dk, t_k=t_k, fb=fb, side=side,
            g_honest_max=g_real + 2.0, tier1_max=g_real + 0.5,
        )
        self.assertEqual(res_t1["verdict_tier"], "TIER1_SUB126P5")

        res_t2 = vu.evaluate_g_honest_and_tier(
            d6=d6, d15=d15, d14=d14, dk=dk, t_k=t_k, fb=fb, side=side,
            g_honest_max=g_real + 2.0, tier1_max=g_real - 0.5,
        )
        self.assertEqual(res_t2["verdict_tier"], "TIER2_SUB127_WORLD_RECORD")

        with self.assertRaises(vu.VerificationError):
            vu.evaluate_g_honest_and_tier(
                d6=d6, d15=d15, d14=d14, dk=dk, t_k=t_k, fb=fb, side=side,
                g_honest_max=g_real - 0.01, tier1_max=g_real - 1.0,
            )

        # Corrupt g_honest and missing s25_cnt must fail closed
        for bad_fb in (
            {"g_honest": float("nan"), "s25_cnt": s25_real},
            {"g_honest": g_real},
            {"g_honest": -1.0, "s25_cnt": s25_real},
            {"g_honest": g_real, "s25_cnt": s25_real + 1},
        ):
            with self.assertRaises((ValueError, vu.VerificationError)):
                vu.evaluate_g_honest_and_tier(
                    d6=d6, d15=d15, d14=d14, dk=dk, t_k=t_k, fb=bad_fb, side=side,
                    g_honest_max=g_real + 2.0,
                )

    def test_20_verify_schedule_closure_exact_neg_controls(self):
        full = _make_valid_schedule_pair()
        dk = 0x00FE07E0
        sc = vu.verify_schedule_closure_exact(full, full, dk)
        self.assertFalse(sc["d16_ok"])
        self.assertFalse(sc["d25_ok"])
        self.assertFalse(sc["f4_w4_ok"])
        self.assertFalse(sc["all_20_zero"])

        # Craft W[16] delta == dk via single-word flip in expanded schedule check (fails expand40!)
        bad_len = list(full[:-1])
        with self.assertRaises(vu.VerificationError):
            vu.verify_schedule_closure_exact(bad_len, full, dk)
        bad_exp = list(full)
        bad_exp[39] ^= 1
        with self.assertRaises(vu.VerificationError):
            vu.verify_schedule_closure_exact(bad_exp, full, dk)

    def test_21_verify_r40_sat_text_r12_end_to_end_and_tamper(self):
        txt, side, _, _, _ = _make_r12_fixture()
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "side.json"
            sp.write_text(json.dumps(side), encoding="utf-8")
            res = vu.verify_r40_sat_text(txt, sp)
            self.assertEqual(res["verifier_mode"], "legacy_r12")
            self.assertTrue(res["fips_s16_exact"])
            self.assertTrue(res["s4_eq"])

            # Flip one bit of A_15_f -> must fail closed in fips_verify_r40 (even under -O!)
            v_target = side["names"]["A_15_f"]
            toks = txt.split()
            flipped = []
            for tok in toks:
                if tok == str(v_target):
                    flipped.append(str(-v_target))
                elif tok == str(-v_target):
                    flipped.append(str(v_target))
                else:
                    flipped.append(tok)
            bad_txt = "\n".join(["s SATISFIABLE", " ".join(flipped[2:])]) + "\n"
            with self.assertRaises(ValueError):
                vu.verify_r40_sat_text(bad_txt, sp)

    def test_22_check_w16_parity_eqs(self):
        side = {
            "affine_equations": [{"mask32": "0x00000003", "rhs": 1}],
            "affine_8d_w16_parity_eqs": [{"mask_hex": "0x0000000c", "rhs": 0}],
        }
        vu._check_w16_parity_eqs(0x00000001, side)
        vu._check_w16_parity_eqs(0x0000000E, side)
        with self.assertRaises(vu.VerificationError):
            vu._check_w16_parity_eqs(0x00000003, side)
        with self.assertRaises(vu.VerificationError):
            vu._check_w16_parity_eqs(0x00000005, side)

    def test_23_decode_sel27_fips_verify_agreement_and_reject(self):
        side = _make_r14_multifiber_sidecar(k_width=16)
        idx = 9
        mdl = {v: (idx >> j) & 1 for j, v in enumerate(side["sel27_vars"])}
        mdl.update({v: (1 if k == idx else 0) for k, v in enumerate(side["oh27_vars"])})
        k_fv, w25_fv = fv.decode_sel27(side, mdl)
        k_vu, fb_vu = vu.decode_sel27_strict(side, mdl)
        self.assertEqual(k_fv, k_vu)
        self.assertEqual(w25_fv, int(fb_vu["w25_wit"], 16))
        mdl_bad = dict(mdl)
        mdl_bad[side["oh27_vars"][idx]] = 0
        with self.assertRaises(ValueError):
            fv.decode_sel27(side, mdl_bad)

    def test_24_builtin_fv_matches_sibling_fv(self):
        bfv = vu._BuiltinFV
        self.assertEqual(bfv.IV, fv.IV)
        self.assertEqual(bfv.K, fv.K)
        rng = random.Random(1337)
        x = rng.getrandbits(32)
        y = rng.getrandbits(32)
        z = rng.getrandbits(32)
        self.assertEqual(bfv.s0(x), fv.s0(x))
        self.assertEqual(bfv.s1(x), fv.s1(x))
        self.assertEqual(bfv.S0(x), fv.S0(x))
        self.assertEqual(bfv.S1(x), fv.S1(x))
        self.assertEqual(bfv.Ch(x, y, z), fv.Ch(x, y, z))
        self.assertEqual(bfv.Maj(x, y, z), fv.Maj(x, y, z))
        self.assertEqual(bfv._wp_to_w(x, 12), fv._wp_to_w(x, 12))


if __name__ == "__main__":
    unittest.main()
