#!/usr/bin/env python3
"""Unit tests for keccak/keccak_p32_lin_struct.py.

Checks:
  (a) Exact FIPS-202 round equivalence against unmodified keccak/keccak_ref.py on
      period-32 symmetric and asymmetric states (theta, rho, pi, chi preserve
      period-32 symmetry while iota breaks it in exact DRC32 bit positions).
  (b) Linear-structure subspace invariants across SHA3-224/256/384 (raw, zero-
      defect padded, and Round-1 theta-suppressed) over deterministic random draws.
  (c) Exact chi5 weight-4 truth table across all 32 x 32 (in, diff) pairs and
      state-level scoring consistency with keccak_ref.py.
  (d) DIMACS CNF export formatting, variable/clause bounds, full Boolean
      equivalence of chi5 clause templates, and SAT/UNSAT on tiny caps via an
      embedded pure-Python DPLL solver.
"""

from __future__ import annotations

import hashlib
import random
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
KECCAK_DIR = ROOT / "keccak"
if str(KECCAK_DIR) not in sys.path:
    sys.path.insert(0, str(KECCAK_DIR))

import keccak_p32_lin_struct as kp32  # noqa: E402
import keccak_ref  # noqa: E402


def parse_dimacs(text: str) -> Tuple[int, List[Tuple[int, ...]]]:
    num_vars: Optional[int] = None
    expected_clauses: Optional[int] = None
    clauses: List[Tuple[int, ...]] = []
    cur: List[int] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("p "):
            parts = line.split()
            if len(parts) != 4 or parts[1] != "cnf":
                raise AssertionError(f"invalid DIMACS header: {line!r}")
            num_vars = int(parts[2])
            expected_clauses = int(parts[3])
            continue
        if num_vars is None:
            raise AssertionError(f"clause appeared before header: {line!r}")
        for tok in line.split():
            lit = int(tok)
            if lit == 0:
                clauses.append(tuple(cur))
                cur = []
            else:
                if abs(lit) < 1 or abs(lit) > num_vars:
                    raise AssertionError(f"literal {lit} out of range 1..{num_vars}")
                cur.append(lit)
    if cur:
        raise AssertionError("unterminated DIMACS clause")
    if num_vars is None or expected_clauses is None:
        raise AssertionError("missing DIMACS header")
    if len(clauses) != expected_clauses:
        raise AssertionError(f"clause count mismatch: header={expected_clauses}, got={len(clauses)}")
    return num_vars, clauses


def dpll_solve(num_vars: int, clauses: Sequence[Tuple[int, ...]]) -> Optional[Dict[int, bool]]:
    """Tiny pure-Python DPLL solver for small DIMACS CNF unit tests."""
    assign: Dict[int, bool] = {}

    def _simplify_and_propagate(cur_assign: Dict[int, bool]) -> Optional[Tuple[Dict[int, bool], List[Tuple[int, ...]]]]:
        st = dict(cur_assign)
        while True:
            changed = False
            remaining: List[Tuple[int, ...]] = []
            for cl in clauses:
                sat = False
                unassigned: List[int] = []
                for lit in cl:
                    v = abs(lit)
                    if v in st:
                        val = st[v] if lit > 0 else (not st[v])
                        if val:
                            sat = True
                            break
                    else:
                        unassigned.append(lit)
                if sat:
                    continue
                if not unassigned:
                    return None
                if len(unassigned) == 1:
                    ulit = unassigned[0]
                    uv = abs(ulit)
                    st[uv] = ulit > 0
                    changed = True
                else:
                    remaining.append(tuple(unassigned))
            if not changed:
                return st, remaining

    def _search(cur_assign: Dict[int, bool]) -> Optional[Dict[int, bool]]:
        res = _simplify_and_propagate(cur_assign)
        if res is None:
            return None
        st, rem = res
        if not rem:
            for v in range(1, num_vars + 1):
                st.setdefault(v, False)
            return st
        # Branch on shortest clause first
        target = min(rem, key=len)
        var = abs(target[0])
        for val in (False, True):
            nxt = dict(st)
            nxt[var] = val
            ans = _search(nxt)
            if ans is not None:
                return ans
        return None

    return _search(assign)


def eval_clauses_exact(clauses: Sequence[Tuple[int, ...]], model: Mapping_like) -> bool:
    for cl in clauses:
        if not any((model[abs(l)] if l > 0 else (not model[abs(l)])) for l in cl):
            return False
    return True


Mapping_like = Dict[int, bool]


class TestPeriod32SymmetryAndRef(unittest.TestCase):
    def test_step_and_round_equivalence_with_keccak_ref(self) -> None:
        rng = random.Random(4269)
        for _ in range(12):
            half = [rng.getrandbits(32) for _ in range(25)]
            sym_state = kp32.half_to_period32_state(half)
            self.assertTrue(kp32.is_period32_sym(sym_state))
            self.assertEqual(kp32.period32_sym_defect_weight(sym_state), 0)
            self.assertEqual(kp32.period32_defect_bits(sym_state), [])

            th = keccak_ref.apply_theta(sym_state)
            rp = keccak_ref.apply_rho_pi(th)
            ch = keccak_ref.apply_chi(rp)
            self.assertEqual(th, kp32.apply_theta64(sym_state))
            self.assertEqual(rp, kp32.apply_rho_pi64(th))
            self.assertEqual(ch, kp32.apply_chi64(rp))

            self.assertTrue(kp32.is_period32_sym(th))
            self.assertTrue(kp32.is_period32_sym(rp))
            self.assertTrue(kp32.is_period32_sym(ch))

            # Verify lower-32 half matches 32-bit helpers exactly
            self.assertEqual([w & kp32.MASK32 for w in th], kp32.apply_theta32(half))
            self.assertEqual([w & kp32.MASK32 for w in rp], kp32.apply_L32(half))
            self.assertEqual([w & kp32.MASK32 for w in ch], kp32.apply_chi32(kp32.apply_L32(half)))

            # Verify iota breaks period-32 symmetry in exact known DRC32 bits
            for r in range(24):
                post_iota = list(ch)
                post_iota[0] ^= keccak_ref.ROUND_CONSTANTS[r]
                expected_defect = kp32.iota_period32_defect(r)
                self.assertEqual(kp32.period32_sym_defect(post_iota), expected_defect)
                expected_bits = [(0, 0, z) for z in range(32) if (kp32.DRC32[r] >> z) & 1]
                self.assertEqual(kp32.period32_defect_bits(post_iota), expected_bits)
                self.assertEqual(kp32.period32_sym_defect_weight(post_iota), kp32.DRC32[r].bit_count())
                self.assertFalse(kp32.is_period32_sym(post_iota))

            # Verify asymmetric L defect commutation & full R=5/6/7 equivalence
            asym = [rng.getrandbits(64) for _ in range(25)]
            self.assertEqual(
                kp32.period32_sym_defect(keccak_ref.apply_L(asym)),
                kp32.apply_L32(kp32.period32_sym_defect(asym)),
            )
            for rounds in (5, 6, 7):
                self.assertEqual(kp32.permute64(sym_state, rounds), keccak_ref.permute_lanes(sym_state, rounds))
                self.assertEqual(kp32.permute64(asym, rounds), keccak_ref.permute_lanes(asym, rounds))

        # Specifically check Round 3 has 1-bit defect at z=15
        self.assertEqual(kp32.DRC32[3], 0x00008000)
        res = kp32.verify_against_keccak_ref((5, 6, 7))
        self.assertTrue(res["ok"])

    def test_zero_defect_sha3_padding_matches_hashlib(self) -> None:
        cases = (
            (1152, hashlib.sha3_224),
            (1088, hashlib.sha3_256),
            (832, hashlib.sha3_384),
        )
        rng = random.Random(69420)
        for rate_bits, fn in cases:
            rate_bytes = rate_bits // 8
            rate_lanes = rate_bits // 64
            prefix = bytearray()
            for _ in range(rate_lanes - 1):
                w = rng.getrandbits(32)
                lane = w | (w << 32)
                prefix.extend(lane.to_bytes(8, "little"))
            msg = bytes(prefix) + bytes([0x06, 0x00, 0x00, 0x80])
            self.assertEqual(len(msg), rate_bytes - 4)
            # Build padded FIPS-202 state directly and verify period-32 symmetry + digest parity
            padded = bytearray(msg)
            padded.append(0x06)
            padded.extend(bytes((-len(padded)) % rate_bytes))
            padded[-1] |= 0x80
            state = [int.from_bytes(padded[8 * i:8 * i + 8], "little") for i in range(rate_lanes)] + [0] * (25 - rate_lanes)
            self.assertTrue(kp32.is_period32_sym(state))
            self.assertEqual(state[rate_lanes - 1], kp32.ZERO_DEFECT_SHA3_PAD_LANE)
            out = kp32.permute64(state, 24)
            digest_len = len(fn(b"").digest())
            got = b"".join(w.to_bytes(8, "little") for w in out)[:digest_len]
            self.assertEqual(got, fn(msg).digest())


class TestLinearStructureSubspaces(unittest.TestCase):
    def test_cp_kernel_dimensions_and_invariants(self) -> None:
        expected = {
            (1152, False): 416,
            (1152, True): 384,
            (1088, False): 384,
            (1088, True): 352,
            (832, False): 256,
            (832, True): 224,
        }
        rng = random.Random(42)
        for (rate_bits, with_pad), exp_dim in expected.items():
            sub = kp32.build_period32_linear_structure(
                rate_bits, mode="cp_kernel", with_padding=with_pad
            )
            self.assertEqual(sub.dim, exp_dim)
            self.assertEqual(sub.r0_theta_defect_bits, 0)
            for _ in range(16):
                c = rng.getrandbits(sub.dim)
                chk = sub.check_invariants(c)
                self.assertTrue(chk["capacity_zero"])
                self.assertTrue(chk["period32_sym"])
                self.assertTrue(chk["padding_ok"])
                self.assertEqual(chk["r0_theta_defect_weight"], 0)
                st = sub.eval_state(c)
                self.assertEqual(keccak_ref.apply_theta(st), st)

    def test_lin_struct_r0_and_r1_theta_suppression(self) -> None:
        rng = random.Random(69)
        for rate_bits, min_r0_dim in ((1152, 160), (1088, 160), (832, 64)):
            for with_pad in (False, True):
                sub = kp32.build_period32_linear_structure(
                    rate_bits, mode="lin_struct_r0", with_padding=with_pad
                )
                self.assertGreaterEqual(sub.dim, min_r0_dim)
                self.assertEqual(sub.r0_theta_defect_bits, 0)
                self.assertTrue(sub.r0_chi_is_affine)
                for _ in range(20):
                    c1 = rng.getrandbits(sub.dim)
                    c2 = rng.getrandbits(sub.dim)
                    chk = sub.check_invariants(c1, partner_coeffs=c2)
                    self.assertTrue(chk["capacity_zero"])
                    self.assertTrue(chk["period32_sym"])
                    self.assertTrue(chk["padding_ok"])
                    self.assertEqual(chk["r0_theta_defect_weight"], 0)
                    self.assertTrue(chk["r0_chi_affine_check"])

                sub_r1 = kp32.build_period32_linear_structure(
                    rate_bits,
                    mode="lin_struct_r0",
                    with_padding=with_pad,
                    suppress_r1_theta=True,
                )
                self.assertEqual(sub_r1.dim, sub.r1_theta_kernel_dim)
                if not (rate_bits == 832 and with_pad):
                    self.assertGreater(sub_r1.dim, 0)
                else:
                    self.assertEqual(sub_r1.dim, 0)
                for _ in range(20):
                    c1 = rng.getrandbits(sub_r1.dim)
                    c2 = rng.getrandbits(sub_r1.dim)
                    chk = sub_r1.check_invariants(c1, partner_coeffs=c2)
                    self.assertTrue(chk["capacity_zero"])
                    self.assertTrue(chk["period32_sym"])
                    self.assertTrue(chk["padding_ok"])
                    self.assertEqual(chk["r0_theta_defect_weight"], 0)
                    self.assertEqual(chk["r1_theta_var_defect_weight"], 0)
                    if not with_pad:
                        self.assertEqual(chk["r1_theta_defect_weight"], 0)
                    else:
                        self.assertEqual(
                            chk["r1_theta_defect_weight"],
                            chk["r1_theta_base_defect_weight"],
                        )
                    self.assertTrue(chk["r0_chi_affine_check"])

    def test_lin_struct_with_controlled_theta_defect(self) -> None:
        sub0 = kp32.build_period32_linear_structure(1088, mode="lin_struct_r0", max_theta_defect=0)
        sub4 = kp32.build_period32_linear_structure(1088, mode="lin_struct_r0", max_theta_defect=4)
        self.assertGreaterEqual(sub4.dim, sub0.dim)
        self.assertLessEqual(sub4.r0_theta_defect_bits, 4)
        rng = random.Random(42069)
        for _ in range(12):
            c1 = rng.getrandbits(sub4.dim)
            c2 = rng.getrandbits(sub4.dim)
            chk = sub4.check_invariants(c1, partner_coeffs=c2)
            self.assertTrue(chk["period32_sym"])
            self.assertTrue(chk["capacity_zero"])
            self.assertLessEqual(chk["r0_theta_defect_weight"], 4)
            self.assertTrue(chk["r0_chi_affine_check"])


class TestChi5WeightTruthTable(unittest.TestCase):
    def test_exhaustive_32x32_chi5_weight_profile(self) -> None:
        # Cross-check chi5 and full 32x32 DDT across every (x, d) pair
        ref_ddt = [[0] * 32 for _ in range(32)]
        for x in range(32):
            self.assertEqual(kp32.chi5(x), keccak_ref.chi5(x))
            for d in range(32):
                o = kp32.chi5(x) ^ kp32.chi5(x ^ d)
                self.assertEqual(o, keccak_ref.chi5(x) ^ keccak_ref.chi5(x ^ d))
                ref_ddt[d][o] += 1

        self.assertEqual(sum(ref_ddt[d][o] for d in range(32) for o in range(32)), 1024)
        for d in range(32):
            expected_min = 5
            for o in range(32):
                self.assertEqual(kp32.CHI5_DDT[d][o], ref_ddt[d][o])
                self.assertEqual(kp32.CHI5_DDT[d][o], keccak_ref.DDT[d][o])
                if ref_ddt[d][o] == 0:
                    self.assertIsNone(kp32.chi5_transition_weight(d, o))
                    self.assertFalse(kp32.chi5_is_w4_transition(d, o))
                else:
                    w = 5 - (ref_ddt[d][o].bit_length() - 1)
                    self.assertEqual(kp32.chi5_transition_weight(d, o), w)
                    self.assertEqual(kp32.chi5_is_w4_transition(d, o), w == 4)
                    expected_min = min(expected_min, w)
            self.assertEqual(kp32.CHI5_W_IN[d], expected_min)
            # Exact combinatorial characterization: W_IN[d]==4 iff hw>=4 or 3 cyclic adjacent bits
            consec3 = any(
                ((d >> i) & 1) and ((d >> ((i + 1) % 5)) & 1) and ((d >> ((i + 2) % 5)) & 1)
                for i in range(5)
            )
            self.assertEqual(kp32.chi5_is_w4_input(d), (d.bit_count() >= 4) or (d.bit_count() == 3 and consec3))

        self.assertEqual(kp32.CHI5_W4_INPUTS, (7, 14, 15, 19, 23, 25, 27, 28, 29, 30, 31))

    def test_state_chi_weight_profile_matches_keccak_ref(self) -> None:
        rng = random.Random(1337)
        beta = [rng.getrandbits(64) for _ in range(25)]
        # Construct a valid chi output difference by applying chi to two states differing by beta
        x_base = [rng.getrandbits(64) for _ in range(25)]
        x_pair = [a ^ b for a, b in zip(x_base, beta)]
        alpha_next = [a ^ b for a, b in zip(keccak_ref.apply_chi(x_base), keccak_ref.apply_chi(x_pair))]

        prof = kp32.chi_sbox_weight_profile(beta, alpha_next, period32=False)
        self.assertTrue(prof["valid_ddt"])
        self.assertEqual(prof["total_exact_weight"], keccak_ref.state_chi_weight(beta, alpha_next))
        self.assertGreaterEqual(prof["total_exact_weight"], prof["total_min_weight"])
        self.assertEqual(prof["w4_input_count"], len(prof["weight4_rows"]))
        self.assertEqual(prof["w4_transition_count"], len(prof["exact_weight4_rows"]))

        # Force a guaranteed-impossible DDT transition (d=0, o=1) on row (y=0, z=0)
        beta_bad = list(beta)
        for x in range(5):
            beta_bad[x] &= ~1
        x_pair_bad = [a ^ b for a, b in zip(x_base, beta_bad)]
        alpha_bad = [a ^ b for a, b in zip(keccak_ref.apply_chi(x_base), keccak_ref.apply_chi(x_pair_bad))]
        alpha_bad[0] ^= 1
        prof_bad = kp32.chi_sbox_weight_profile(beta_bad, alpha_bad, period32=False)
        self.assertFalse(prof_bad["valid_ddt"])
        self.assertIsNone(prof_bad["total_exact_weight"])
        self.assertEqual(prof_bad["invalid_transitions"], [(0, 0, 0, 1)])


class TestDimacsExportAndSat(unittest.TestCase):
    def test_chi5_clause_templates_exact_over_all_assignments(self) -> None:
        w4_in = kp32.derive_chi5_w4_input_cnf()
        for mask in range(1 << 6):
            model = {i + 1: bool((mask >> i) & 1) for i in range(6)}
            d = mask & 31
            w4 = (mask >> 5) & 1
            expected = w4 == (1 if kp32.CHI5_W_IN[d] == 4 else 0)
            self.assertEqual(eval_clauses_exact(w4_in, model), expected, f"d={d} w4={w4}")

        ddt_cl = kp32.derive_chi5_ddt_cnf()
        for d in range(32):
            for o in range(32):
                mask = d | (o << 5)
                model = {i + 1: bool((mask >> i) & 1) for i in range(10)}
                self.assertEqual(eval_clauses_exact(ddt_cl, model), kp32.CHI5_DDT[d][o] > 0)

        w4_tr = kp32.derive_chi5_w4_transition_cnf()
        for d in range(32):
            for o in range(32):
                for w4 in (0, 1):
                    mask = d | (o << 5) | (w4 << 10)
                    model = {i + 1: bool((mask >> i) & 1) for i in range(11)}
                    expected = (kp32.CHI5_DDT[d][o] > 0) and (
                        w4 == (1 if kp32.CHI5_DDT[d][o] == 2 else 0)
                    )
                    self.assertEqual(eval_clauses_exact(w4_tr, model), expected)

    def test_dimacs_sat_unsat_on_tiny_caps(self) -> None:
        # 1 slice = 5 rows; pin two forced weight-4 inputs (d=7, d=15) and three non-w4 inputs
        fixed = {(0, 0): 7, (1, 0): 15, (2, 0): 1, (3, 0): 3, (4, 0): 0}
        cnf_unsat = kp32.export_penultimate_w4_cnf(
            rounds=6, max_w4=1, num_slices=1, mode="input_min", fixed_d_rows=fixed
        )
        nv, cl = parse_dimacs(cnf_unsat.to_dimacs())
        self.assertEqual(nv, cnf_unsat.num_vars)
        self.assertIsNone(dpll_solve(nv, cl))

        cnf_sat = kp32.export_penultimate_w4_cnf(
            rounds=6, max_w4=2, num_slices=1, mode="input_min", fixed_d_rows=fixed
        )
        nv, cl = parse_dimacs(cnf_sat.to_dimacs())
        model = dpll_solve(nv, cl)
        self.assertIsNotNone(model)
        assert model is not None
        w4_vars = cnf_sat.var_map["w4_vars"]
        assert isinstance(w4_vars, list)
        self.assertEqual(sum(1 for v in w4_vars if model[v]), 2)

        # Transition mode: pin d=7 (forced w4) and d=3 (never w4), cap=0 UNSAT, cap=1 SAT
        tr_unsat = kp32.export_penultimate_w4_cnf(
            rounds=5,
            max_w4=0,
            num_slices=1,
            mode="transition",
            fixed_d_rows={(0, 0): 7, (1, 0): 3, (2, 0): 0, (3, 0): 0, (4, 0): 0},
        )
        nv, cl = parse_dimacs(tr_unsat.to_dimacs())
        self.assertIsNone(dpll_solve(nv, cl))

        tr_sat = kp32.export_penultimate_w4_cnf(
            rounds=5,
            max_w4=1,
            num_slices=1,
            mode="transition",
            fixed_d_rows={(0, 0): 7, (1, 0): 3, (2, 0): 0, (3, 0): 0, (4, 0): 0},
            fixed_o_rows={(1, 0): kp32.chi5(0) ^ kp32.chi5(3)},
        )
        nv, cl = parse_dimacs(tr_sat.to_dimacs())
        model = dpll_solve(nv, cl)
        self.assertIsNotNone(model)

        # Impossible DDT output on d=0, o=1 must be UNSAT even with generous cap
        tr_bad = kp32.export_penultimate_w4_cnf(
            rounds=7,
            max_w4=5,
            num_slices=1,
            mode="transition",
            fixed_d_rows={(0, 0): 0},
            fixed_o_rows={(0, 0): 1},
        )
        nv, cl = parse_dimacs(tr_bad.to_dimacs())
        self.assertIsNone(dpll_solve(nv, cl))

    def test_full_r567_dimacs_and_cli(self) -> None:
        for rounds in (5, 6, 7):
            cnf = kp32.export_penultimate_w4_cnf(
                rounds=rounds,
                max_w4=3,
                period32=True,
                mode="transition",
                include_transition_round=True,
                require_nonzero=True,
            )
            dimacs = cnf.to_dimacs()
            nv, cl = parse_dimacs(dimacs)
            self.assertEqual(nv, cnf.num_vars)
            self.assertEqual(len(cl), len(cnf.clauses))
            self.assertIn(f"target_round={rounds - 2}", dimacs)
            self.assertIn(f"drc32_prev_iota=0x{kp32.DRC32[rounds - 3]:08x}", dimacs)

        # Regression: R=6 (target_round=4) must inject iota_3 (DRC32[3]=0x00008000), not DRC32[4].
        cnf6 = kp32.export_penultimate_w4_cnf(
            rounds=6,
            max_w4=32,
            period32=True,
            mode="transition",
            include_transition_round=True,
            require_nonzero=False,
        )
        self.assertIn("drc32_prev_iota=0x00008000", "\n".join(cnf6.comments))
        self.assertNotIn("0x0000808b", "\n".join(cnf6.comments))
        a_pre_vars = cnf6.var_map["a_pre_vars"]
        beta_vars = cnf6.var_map["beta_vars"]
        assert isinstance(a_pre_vars, list) and isinstance(beta_vars, list)
        # Pin a_pre = 0 and run unit propagation: beta must equal apply_L32(iota_period32_defect(3)).
        assigned: Dict[int, bool] = {v: False for v in a_pre_vars}
        changed = True
        while changed:
            changed = False
            for cl in cnf6.clauses:
                sat = False
                unassigned: List[int] = []
                for lit in cl:
                    v = abs(lit)
                    if v in assigned:
                        if assigned[v] == (lit > 0):
                            sat = True
                            break
                    else:
                        unassigned.append(lit)
                if sat:
                    continue
                self.assertTrue(unassigned, "unexpected conflict with a_pre=0")
                if len(unassigned) == 1:
                    ulit = unassigned[0]
                    assigned[abs(ulit)] = ulit > 0
                    changed = True
        expected_beta = kp32.apply_L32(kp32.iota_period32_defect(3))
        got_beta = [0] * 25
        for lane in range(25):
            for z in range(32):
                v = beta_vars[32 * lane + z]
                self.assertIn(v, assigned)
                if assigned[v]:
                    got_beta[lane] |= 1 << z
        self.assertEqual(got_beta, expected_beta)

        script = KECCAK_DIR / "keccak_p32_lin_struct.py"
        for rate in (832, 1088, 1152):
            proc = subprocess.run(
                [sys.executable, "-B", str(script), "--rate", str(rate), "--rounds", "6", "--verify-ref"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn(kp32.SUPPORTED_RATES[rate], proc.stdout)
            self.assertIn("'ok': True", proc.stdout)


if __name__ == "__main__":
    unittest.main()
