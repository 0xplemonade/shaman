#!/usr/bin/env python3
"""Period-32 internal-differential linear-structure and min-weight-4 chi helper
for round-reduced SHA-3 / Keccak-f[1600].

Pure Python 3 standard-library, clean-room implementation covering:
  1. Period-32 internal-differential symmetry checkers and round-level linear /
     nonlinear propagation helpers over the 5x5x64 Keccak-f[1600] state.
  2. Rate-constrained affine linear-structure subspace builder for SHA3-224
     (r=1152), SHA3-256 (r=1088), and SHA3-384 (r=832), preserving period-32
     internal symmetry while minimizing active theta column-parity defects
     (conceptually inspired by Lin, Cui, Qin, Dong, ePrint 2026/3635, Dec 2026).
  3. Exact 5-bit chi S-box differential weight profiler and DIMACS CNF
     exporter for minimizing weight-4 S-boxes in the penultimate round (R-2),
     plus an R=5/6/7 diagnostic CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import sys
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1

# FIPS-202 Keccak-f[1600] round constants (rounds 0..23)
ROUND_CONSTANTS: Tuple[int, ...] = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A,
    0x8000000080008000, 0x000000000000808B, 0x0000000080000001,
    0x8000000080008081, 0x8000000000008009, 0x000000000000008A,
    0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089,
    0x8000000000008003, 0x8000000000008002, 0x8000000000000080,
    0x000000000000800A, 0x800000008000000A, 0x8000000080008081,
    0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)

# Period-32 internal-differential round-constant defects: RC[r] ^ (RC[r] >> 32)
DRC32: Tuple[int, ...] = tuple((rc ^ (rc >> 32)) & MASK32 for rc in ROUND_CONSTANTS)

# FIPS-202 rho lane rotation offsets indexed by x + 5*y
RHO_OFFSETS: Tuple[int, ...] = (
    0, 1, 62, 28, 27,
    36, 44, 6, 55, 20,
    3, 10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2, 61, 56, 14,
)

SUPPORTED_RATES: Dict[int, str] = {
    1152: "SHA3-224",
    1088: "SHA3-256",
    832: "SHA3-384",
}

# Last 4 bytes of a single-block period-32 symmetric SHA-3 message of length
# (rate_bytes - 4): lo32 = [0x06, 0x00, 0x00, 0x80] mirrors FIPS-202 hi32 pad.
ZERO_DEFECT_SHA3_PAD_LANE = 0x8000000680000006


# ---------------------------------------------------------------------------
# 1. Period-32 internal-differential & Keccak-f[1600] state helpers
# ---------------------------------------------------------------------------

def _validate_state25(state: Sequence[int], name: str = "state") -> None:
    if len(state) != 25:
        raise ValueError(f"{name} must contain exactly 25 lanes, got {len(state)}")


def _validate_rate(rate_bits: int) -> Tuple[str, int]:
    if rate_bits not in SUPPORTED_RATES:
        supported = ", ".join(str(r) for r in sorted(SUPPORTED_RATES))
        raise ValueError(f"unsupported rate_bits={rate_bits}; expected one of: {supported}")
    return SUPPORTED_RATES[rate_bits], rate_bits // 64


def rotate_lane_z(x: int, shift: int = 32) -> int:
    """Circularly rotate a 64-bit Keccak lane toward increasing z by shift bits."""
    v = x & MASK64
    r = shift & 63
    if r == 0:
        return v
    return ((v << r) | (v >> (64 - r))) & MASK64


def rot32(x: int, shift: int) -> int:
    """Circularly rotate a 32-bit half-lane toward increasing z by shift bits."""
    v = x & MASK32
    r = shift & 31
    if r == 0:
        return v
    return ((v << r) | (v >> (32 - r))) & MASK32


def period32_sym_defect(state: Sequence[int]) -> List[int]:
    """Return the 25-lane 32-bit period-32 defect vector: S[lo32] ^ S[hi32]."""
    _validate_state25(state)
    return [((w ^ rotate_lane_z(w, 32)) & MASK32) for w in state]


def period32_sym_defect_weight(state: Sequence[int]) -> int:
    """Count broken period-32 half-lane bit pairs (x, y, z) for z in 0..31."""
    return sum(d.bit_count() for d in period32_sym_defect(state))


def period32_defect_bits(state: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Return sorted (x, y, z) coordinates (0 <= z < 32) where bit z != bit z+32."""
    defects = period32_sym_defect(state)
    out: List[Tuple[int, int, int]] = []
    for y in range(5):
        for x in range(5):
            word = defects[x + 5 * y]
            if not word:
                continue
            for z in range(32):
                if (word >> z) & 1:
                    out.append((x, y, z))
    return out


def is_period32_sym(state: Sequence[int]) -> bool:
    """Return True iff every lane satisfies lane[z] == lane[z + 32]."""
    return all(d == 0 for d in period32_sym_defect(state))


def half_to_period32_state(half_lanes: Sequence[int]) -> List[int]:
    """Lift a 25-lane 32-bit half-state into a period-32 symmetric 25x64 state."""
    _validate_state25(half_lanes, "half_lanes")
    out: List[int] = []
    for w in half_lanes:
        lo = w & MASK32
        out.append(lo | (lo << 32))
    return out


def iota_period32_defect(round_idx: int) -> List[int]:
    """Return the exact 25-lane 32-bit period-32 defect introduced by iota(round_idx)."""
    if not (0 <= round_idx < len(ROUND_CONSTANTS)):
        raise ValueError(f"round_idx out of range: {round_idx}")
    out = [0] * 25
    out[0] = DRC32[round_idx]
    return out


def theta_col_parity64(lanes: Sequence[int]) -> List[int]:
    """Return the 5 column-parity 64-bit lanes C[x] = XOR_y A[x, y]."""
    _validate_state25(lanes, "lanes")
    return [
        (lanes[x] ^ lanes[x + 5] ^ lanes[x + 10] ^ lanes[x + 15] ^ lanes[x + 20]) & MASK64
        for x in range(5)
    ]


def theta_col_parity32(half_lanes: Sequence[int]) -> List[int]:
    """Return the 5 column-parity 32-bit half-lanes C[x] = XOR_y a[x, y]."""
    _validate_state25(half_lanes, "half_lanes")
    return [
        (half_lanes[x] ^ half_lanes[x + 5] ^ half_lanes[x + 10]
         ^ half_lanes[x + 15] ^ half_lanes[x + 20]) & MASK32
        for x in range(5)
    ]


def theta_parity_defect_weight(lanes: Sequence[int], *, period32: bool = False) -> int:
    """Count nonzero column-parity bits (320 bits if full 64-bit, 160 if period32)."""
    if period32:
        par = theta_col_parity32([w & MASK32 for w in lanes])
    else:
        par = theta_col_parity64(lanes)
    return sum(c.bit_count() for c in par)


def apply_theta64(lanes: Sequence[int]) -> List[int]:
    c = theta_col_parity64(lanes)
    d = [(c[(x - 1) % 5] ^ rotate_lane_z(c[(x + 1) % 5], 1)) & MASK64 for x in range(5)]
    return [(lanes[x + 5 * y] ^ d[x]) & MASK64 for y in range(5) for x in range(5)]


def apply_rho_pi64(lanes: Sequence[int]) -> List[int]:
    _validate_state25(lanes, "lanes")
    out = [0] * 25
    for y in range(5):
        for x in range(5):
            idx = x + 5 * y
            out[y + 5 * ((2 * x + 3 * y) % 5)] = rotate_lane_z(lanes[idx], RHO_OFFSETS[idx])
    return out


def apply_L64(lanes: Sequence[int]) -> List[int]:
    return apply_rho_pi64(apply_theta64(lanes))


def apply_chi64(lanes: Sequence[int]) -> List[int]:
    _validate_state25(lanes, "lanes")
    out = [0] * 25
    for y in range(5):
        base = 5 * y
        for x in range(5):
            out[base + x] = (
                lanes[base + x]
                ^ ((~lanes[base + ((x + 1) % 5)]) & lanes[base + ((x + 2) % 5)])
            ) & MASK64
    return out


def apply_iota64(lanes: Sequence[int], round_idx: int) -> List[int]:
    _validate_state25(lanes, "lanes")
    if not (0 <= round_idx < len(ROUND_CONSTANTS)):
        raise ValueError(f"round_idx out of range: {round_idx}")
    out = [w & MASK64 for w in lanes]
    out[0] ^= ROUND_CONSTANTS[round_idx]
    return out


def apply_round64(lanes: Sequence[int], round_idx: int) -> List[int]:
    return apply_iota64(apply_chi64(apply_L64(lanes)), round_idx)


def permute64(lanes: Sequence[int], rounds: int = 24) -> List[int]:
    if not (0 <= rounds <= len(ROUND_CONSTANTS)):
        raise ValueError(f"rounds out of range: {rounds}")
    st = [w & MASK64 for w in lanes]
    for r in range(rounds):
        st = apply_round64(st, r)
    return st


def apply_theta32(half_lanes: Sequence[int]) -> List[int]:
    c = theta_col_parity32(half_lanes)
    d = [(c[(x - 1) % 5] ^ rot32(c[(x + 1) % 5], 1)) & MASK32 for x in range(5)]
    return [(half_lanes[x + 5 * y] ^ d[x]) & MASK32 for y in range(5) for x in range(5)]


def apply_rho_pi32(half_lanes: Sequence[int]) -> List[int]:
    _validate_state25(half_lanes, "half_lanes")
    out = [0] * 25
    for y in range(5):
        for x in range(5):
            idx = x + 5 * y
            out[y + 5 * ((2 * x + 3 * y) % 5)] = rot32(half_lanes[idx], RHO_OFFSETS[idx])
    return out


def apply_L32(half_lanes: Sequence[int]) -> List[int]:
    return apply_rho_pi32(apply_theta32(half_lanes))


def apply_chi32(half_lanes: Sequence[int]) -> List[int]:
    _validate_state25(half_lanes, "half_lanes")
    out = [0] * 25
    for y in range(5):
        base = 5 * y
        for x in range(5):
            out[base + x] = (
                half_lanes[base + x]
                ^ ((~half_lanes[base + ((x + 1) % 5)]) & half_lanes[base + ((x + 2) % 5)])
            ) & MASK32
    return out


def apply_iota32(half_lanes: Sequence[int], round_idx: int) -> List[int]:
    _validate_state25(half_lanes, "half_lanes")
    if not (0 <= round_idx < len(ROUND_CONSTANTS)):
        raise ValueError(f"round_idx out of range: {round_idx}")
    out = [w & MASK32 for w in half_lanes]
    out[0] ^= DRC32[round_idx]
    return out


def apply_round32(half_lanes: Sequence[int], round_idx: int) -> List[int]:
    """Advance a 25x32 half-state through chi o L and XOR DRC32[round_idx] into lane 0."""
    return apply_iota32(apply_chi32(apply_L32(half_lanes)), round_idx)


def verify_against_keccak_ref(rounds_list: Sequence[int] = (5, 6, 7)) -> Dict[str, object]:
    """Cross-check step and round propagation against sibling keccak_ref.py."""
    ref_path = Path(__file__).resolve().parent / "keccak_ref.py"
    if not ref_path.is_file():
        return {"ok": False, "reason": "keccak_ref.py not found"}
    spec = importlib.util.spec_from_file_location("_keccak_ref_check", str(ref_path))
    if spec is None or spec.loader is None:
        return {"ok": False, "reason": "failed to load keccak_ref.py spec"}
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

    if tuple(ref.ROUND_CONSTANTS) != ROUND_CONSTANTS:
        raise ValueError("ROUND_CONSTANTS mismatch against keccak_ref.py")
    if tuple(ref.RHO_OFFSETS) != RHO_OFFSETS:
        raise ValueError("RHO_OFFSETS mismatch against keccak_ref.py")

    sample_half = [((0x13579BDF * (i + 3)) ^ (0x2468ACE1 * (i * i + 1))) & MASK32 for i in range(25)]
    sample_sym = half_to_period32_state(sample_half)
    sample_asym = [((0x0123456789ABCDEF * (i + 5)) ^ (i << 33)) & MASK64 for i in range(25)]

    for st in (sample_sym, sample_asym):
        if apply_theta64(st) != ref.apply_theta(st):
            raise ValueError("theta64 mismatch against keccak_ref.py")
        if apply_rho_pi64(st) != ref.apply_rho_pi(st):
            raise ValueError("rho_pi64 mismatch against keccak_ref.py")
        if apply_L64(st) != ref.apply_L(st):
            raise ValueError("L64 mismatch against keccak_ref.py")
        if apply_chi64(st) != ref.apply_chi(st):
            raise ValueError("chi64 mismatch against keccak_ref.py")

    # Verify linear defect propagation on asymmetric state
    if period32_sym_defect(ref.apply_L(sample_asym)) != apply_L32(period32_sym_defect(sample_asym)):
        raise ValueError("period-32 L defect propagation mismatch")

    # Verify symmetric state preserves symmetry through theta, rho_pi, chi, and iota breaks exactly at DRC32
    chi_out = ref.apply_chi(ref.apply_L(sample_sym))
    if not is_period32_sym(chi_out):
        raise ValueError("chi o L broke period-32 symmetry")
    for r in rounds_list:
        if permute64(sample_sym, r) != ref.permute_lanes(sample_sym, r):
            raise ValueError(f"permute64 mismatch for rounds={r}")
        if permute64(sample_asym, r) != ref.permute_lanes(sample_asym, r):
            raise ValueError(f"permute64 asymmetric mismatch for rounds={r}")
        st_iota = ref.apply_chi(ref.apply_L(sample_sym))
        st_iota[0] ^= ref.ROUND_CONSTANTS[r - 1]
        if period32_sym_defect(st_iota) != iota_period32_defect(r - 1):
            raise ValueError(f"iota defect mismatch at round_idx={r - 1}")

    return {
        "ok": True,
        "rounds_checked": list(rounds_list),
        "constants_match": True,
        "linear_defect_commutes": True,
    }


# ---------------------------------------------------------------------------
# 2. Exact 5-bit chi S-box tables & differential weight profiling
# ---------------------------------------------------------------------------

def chi5(v: int) -> int:
    """Apply the 5-bit Keccak chi S-box to integer v in 0..31."""
    val = v & 31
    out = 0
    for i in range(5):
        b0 = (val >> i) & 1
        b1 = (val >> ((i + 1) % 5)) & 1
        b2 = (val >> ((i + 2) % 5)) & 1
        out |= (b0 ^ ((1 ^ b1) & b2)) << i
    return out


def _build_chi5_tables() -> Tuple[
    Tuple[Tuple[int, ...], ...],
    Tuple[int, ...],
    Tuple[int, ...],
    Tuple[int, ...],
    Tuple[int, ...],
]:
    ddt_mut = [[0] * 32 for _ in range(32)]
    for d in range(32):
        for x in range(32):
            ddt_mut[d][chi5(x) ^ chi5(x ^ d)] += 1
    w_in: List[int] = []
    for d in range(32):
        best = 5
        for o in range(32):
            cnt = ddt_mut[d][o]
            if cnt:
                w = 5 - (cnt.bit_length() - 1)
                if w < best:
                    best = w
        w_in.append(best)
    w_out_min: List[int] = []
    for o in range(32):
        best = 5
        for d in range(32):
            if ddt_mut[d][o] and w_in[d] < best:
                best = w_in[d]
        w_out_min.append(best)
    # Free digest bits on last-round y=0 row (x=0..3 are in digest, x=4 is outside)
    k4_in: List[int] = []
    for d in range(32):
        out_masks = set()
        for o in range(32):
            if ddt_mut[d][o]:
                out_masks.add(o & 0x0F)
        cnt = len(out_masks)
        k4_in.append(cnt.bit_length() - 1)
    w4_inputs = tuple(d for d in range(32) if w_in[d] == 4)
    return (
        tuple(tuple(row) for row in ddt_mut),
        tuple(w_in),
        tuple(w_out_min),
        tuple(k4_in),
        w4_inputs,
    )


CHI5_DDT, CHI5_W_IN, CHI5_W_OUT_MIN, CHI5_K4_IN, CHI5_W4_INPUTS = _build_chi5_tables()


def chi5_transition_weight(d: int, o: int) -> Optional[int]:
    """Return exact differential weight -log2(DDT[d][o]/32), or None if impossible."""
    cnt = CHI5_DDT[d & 31][o & 31]
    if cnt == 0:
        return None
    return 5 - (cnt.bit_length() - 1)


def chi5_is_w4_input(d: int) -> bool:
    """Return True iff input difference d forces weight-4 (DDT=2) in chi5."""
    return CHI5_W_IN[d & 31] == 4


def chi5_is_w4_transition(d: int, o: int) -> bool:
    """Return True iff (d -> o) is a valid weight-4 transition (DDT[d][o] == 2)."""
    return CHI5_DDT[d & 31][o & 31] == 2


def row_val(lanes: Sequence[int], y: int, z: int) -> int:
    """Extract the 5-bit chi row value at (y, z) from a 25-lane state."""
    v = 0
    base = 5 * y
    for x in range(5):
        if (lanes[base + x] >> z) & 1:
            v |= 1 << x
    return v


def chi_sbox_weight_profile(
    beta_lanes: Sequence[int],
    alpha_next_lanes: Optional[Sequence[int]] = None,
    *,
    period32: bool = False,
) -> Dict[str, object]:
    """Score per-row chi5 differential/activity weights across a state slice.

    When alpha_next_lanes is omitted, scores minimum input weights CHI5_W_IN[d].
    When alpha_next_lanes is supplied, additionally verifies DDT compatibility
    and reports exact transition weights and weight-4 transitions.
    """
    _validate_state25(beta_lanes, "beta_lanes")
    if alpha_next_lanes is not None:
        _validate_state25(alpha_next_lanes, "alpha_next_lanes")
    n_slices = 32 if period32 else 64
    min_counts = {0: 0, 2: 0, 3: 0, 4: 0}
    weight4_rows: List[Tuple[int, int, int]] = []
    active_rows = 0
    total_min_weight = 0

    exact_counts = {0: 0, 2: 0, 3: 0, 4: 0}
    exact_weight4_rows: List[Tuple[int, int, int, int]] = []
    invalid_transitions: List[Tuple[int, int, int, int]] = []
    total_exact_weight: Optional[int] = 0 if alpha_next_lanes is not None else None

    for y in range(5):
        for z in range(n_slices):
            d = row_val(beta_lanes, y, z)
            if d:
                active_rows += 1
            wm = CHI5_W_IN[d]
            min_counts[wm] += 1
            total_min_weight += wm
            if wm == 4:
                weight4_rows.append((y, z, d))
            if alpha_next_lanes is not None:
                o = row_val(alpha_next_lanes, y, z)
                we = chi5_transition_weight(d, o)
                if we is None:
                    invalid_transitions.append((y, z, d, o))
                    total_exact_weight = None
                else:
                    exact_counts[we] += 1
                    if total_exact_weight is not None:
                        total_exact_weight += we
                    if we == 4:
                        exact_weight4_rows.append((y, z, d, o))

    profile: Dict[str, object] = {
        "period32": period32,
        "num_sboxes": 5 * n_slices,
        "active_rows": active_rows,
        "min_weight_counts": min_counts,
        "total_min_weight": total_min_weight,
        "w4_input_count": min_counts[4],
        "weight4_rows": weight4_rows,
    }
    if alpha_next_lanes is not None:
        profile["valid_ddt"] = len(invalid_transitions) == 0
        profile["invalid_transitions"] = invalid_transitions
        profile["exact_weight_counts"] = exact_counts
        profile["total_exact_weight"] = total_exact_weight
        profile["w4_transition_count"] = exact_counts[4]
        profile["exact_weight4_rows"] = exact_weight4_rows
    return profile


# ---------------------------------------------------------------------------
# 3. Period-32 affine linear-structure subspace builder over SHA-3 rate
# ---------------------------------------------------------------------------

def _gf2_rank(col_masks: Sequence[int]) -> int:
    pivots: Dict[int, int] = {}
    for col in col_masks:
        x = col
        while x:
            msb = x.bit_length() - 1
            if msb in pivots:
                x ^= pivots[msb]
            else:
                pivots[msb] = x
                break
    return len(pivots)


def _gf2_nullspace_masks(col_masks: Sequence[int]) -> List[int]:
    """Return basis vectors of {v in F2^k : XOR_{i: v_i=1} col_masks[i] == 0}.

    Each returned integer is a k-bit coefficient mask over col_masks.
    """
    k = len(col_masks)
    # Row-reduce matrix M (rows = bit positions present in col_masks, cols = 0..k-1)
    max_row = 0
    for c in col_masks:
        if c:
            max_row = max(max_row, c.bit_length())
    rows: List[int] = []
    for r in range(max_row):
        rm = 0
        for j, c in enumerate(col_masks):
            if (c >> r) & 1:
                rm |= 1 << j
        if rm:
            rows.append(rm)

    pivot_col_to_row_idx: Dict[int, int] = {}
    row_idx = 0
    for col in range(k):
        piv = -1
        for i in range(row_idx, len(rows)):
            if (rows[i] >> col) & 1:
                piv = i
                break
        if piv == -1:
            continue
        rows[row_idx], rows[piv] = rows[piv], rows[row_idx]
        prow = rows[row_idx]
        for i in range(len(rows)):
            if i != row_idx and ((rows[i] >> col) & 1):
                rows[i] ^= prow
        pivot_col_to_row_idx[col] = row_idx
        row_idx += 1

    pivot_cols = set(pivot_col_to_row_idx)
    basis: List[int] = []
    for free_col in range(k):
        if free_col in pivot_cols:
            continue
        vec = 1 << free_col
        for pcol, ridx in pivot_col_to_row_idx.items():
            if (rows[ridx] >> free_col) & 1:
                vec |= 1 << pcol
        basis.append(vec)
    return basis


def _pack_half_parity(half_lanes: Sequence[int]) -> int:
    par = theta_col_parity32(half_lanes)
    vec = 0
    for x in range(5):
        vec |= par[x] << (32 * x)
    return vec


def _xor_states(a: Sequence[int], b: Sequence[int]) -> List[int]:
    return [(x ^ y) & MASK64 for x, y in zip(a, b)]


def _nonzero_half_positions_after_rho_pi(half_lanes: Sequence[int]) -> List[Tuple[int, int, int]]:
    b = apply_rho_pi32(half_lanes)
    pts: List[Tuple[int, int, int]] = []
    for y in range(5):
        for x in range(5):
            word = b[x + 5 * y]
            if not word:
                continue
            for z in range(32):
                if (word >> z) & 1:
                    pts.append((x, y, z))
    return pts


def _padding_balance_lane(rate_lanes: int) -> Optional[int]:
    """Choose a non-pad free lane in the padding column, avoiding rows y=0 and y=2."""
    pad_lane = rate_lanes - 1
    px = pad_lane % 5
    py = pad_lane // 5
    for y in (1, 3, 4, 0, 2):
        if y != py and (px + 5 * y) < rate_lanes:
            return px + 5 * y
    return None


def make_period32_sha3_padding_base(rate_bits: int, *, balance_column: bool = True) -> List[int]:
    """Construct a period-32 symmetric base state with FIPS-202 SHA-3 padding.

    Places 0x8000000680000006 in lane (rate_lanes - 1), corresponding to a
    single-block SHA-3 message of length (rate_bytes - 4) whose final four
    bytes are [0x06, 0x00, 0x00, 0x80]. When balance_column is True, mirrors
    that word into one free lane in the same column (preferring rows outside
    y in {0, 2}) so C_0(base) == 0.
    """
    _, rate_lanes = _validate_rate(rate_bits)
    st = [0] * 25
    pad_lane = rate_lanes - 1
    st[pad_lane] = ZERO_DEFECT_SHA3_PAD_LANE
    if balance_column:
        bal_lane = _padding_balance_lane(rate_lanes)
        if bal_lane is not None:
            st[bal_lane] = ZERO_DEFECT_SHA3_PAD_LANE
    return st


@dataclass
class LinearStructureSubspace:
    """Affine period-32 symmetric subspace base_state + span(basis) over SHA-3 rate."""

    rate_bits: int
    variant: str
    mode: str
    with_padding: bool
    base_state: List[int]
    basis: List[List[int]]
    r0_theta_defect_bits: int
    r0_chi_is_affine: bool
    r1_theta_rank: int
    r1_theta_kernel_dim: int
    reserved_lanes: Tuple[int, ...] = field(default_factory=tuple)

    @property
    def dim(self) -> int:
        return len(self.basis)

    @property
    def rate_lanes(self) -> int:
        return self.rate_bits // 64

    def eval_state(self, coeffs: int) -> List[int]:
        """Evaluate base_state XOR (XOR_{i: (coeffs >> i) & 1} basis[i])."""
        st = list(self.base_state)
        c = coeffs
        while c:
            lsb = c & -c
            i = lsb.bit_length() - 1
            if i >= len(self.basis):
                raise ValueError(f"coefficient bit {i} out of range for dim={len(self.basis)}")
            bv = self.basis[i]
            for lane in range(25):
                st[lane] ^= bv[lane]
            c ^= lsb
        return st

    def check_invariants(self, coeffs: int, *, partner_coeffs: Optional[int] = None) -> Dict[str, object]:
        """Verify rate-only support, padding, period-32 symmetry, theta parity, and affinity."""
        st = self.eval_state(coeffs)
        cap_zero = all(st[i] == 0 for i in range(self.rate_lanes, 25))
        sym_ok = is_period32_sym(st)
        pad_ok = True
        if self.with_padding:
            pad_lane = self.rate_lanes - 1
            pad_ok = st[pad_lane] == ZERO_DEFECT_SHA3_PAD_LANE
        r0_theta_wt = theta_parity_defect_weight(st, period32=True)
        r0_base_out = apply_chi64(apply_L64(self.base_state))
        r0_st_out = apply_chi64(apply_L64(st))
        r1_theta_wt = theta_parity_defect_weight(r0_st_out, period32=True)
        r1_theta_base_wt = theta_parity_defect_weight(r0_base_out, period32=True)
        r1_theta_var_wt = theta_parity_defect_weight(
            _xor_states(r0_st_out, r0_base_out), period32=True
        )

        affine_ok: Optional[bool] = None
        if self.r0_chi_is_affine and partner_coeffs is not None:
            st_p = self.eval_state(partner_coeffs)
            st_xor = self.eval_state(coeffs ^ partner_coeffs)
            lhs = _xor_states(apply_chi64(apply_L64(st_xor)), r0_base_out)
            rhs = _xor_states(
                _xor_states(r0_st_out, r0_base_out),
                _xor_states(apply_chi64(apply_L64(st_p)), r0_base_out),
            )
            affine_ok = lhs == rhs

        return {
            "capacity_zero": cap_zero,
            "period32_sym": sym_ok,
            "padding_ok": pad_ok,
            "r0_theta_defect_weight": r0_theta_wt,
            "r1_theta_defect_weight": r1_theta_wt,
            "r1_theta_base_defect_weight": r1_theta_base_wt,
            "r1_theta_var_defect_weight": r1_theta_var_wt,
            "r0_chi_affine_check": affine_ok,
        }


def _compute_r1_theta_stats(
    base_state: Sequence[int],
    basis: Sequence[Sequence[int]],
) -> Tuple[int, int, List[int]]:
    """Compute Round-1 period-32 theta parity rank, nullity, and nullspace masks."""
    if not basis:
        return 0, 0, []
    base_r0 = apply_chi64(apply_L64(base_state))
    cols: List[int] = []
    for bv in basis:
        st = _xor_states(base_state, bv)
        diff = _xor_states(apply_chi64(apply_L64(st)), base_r0)
        cols.append(_pack_half_parity([w & MASK32 for w in diff]))
    rank = _gf2_rank(cols)
    ns = _gf2_nullspace_masks(cols)
    return rank, len(ns), ns


def _combine_basis_from_mask(basis: Sequence[Sequence[int]], mask: int) -> List[int]:
    out = [0] * 25
    m = mask
    while m:
        lsb = m & -m
        i = lsb.bit_length() - 1
        bv = basis[i]
        for lane in range(25):
            out[lane] ^= bv[lane]
        m ^= lsb
    return out


def build_period32_linear_structure(
    rate_bits: int = 1088,
    *,
    mode: str = "lin_struct_r0",
    with_padding: bool = False,
    suppress_r1_theta: bool = False,
    max_theta_defect: int = 0,
    base_state: Optional[Sequence[int]] = None,
) -> LinearStructureSubspace:
    """Build a period-32 symmetric affine subspace over a SHA-3 rate.

    Modes:
      - "cp_kernel": full rate theta32 column-parity kernel (384 / 416 / 256 raw;
        352 / 384 / 224 with zero-defect padding).
      - "lin_struct_r0": exact Round-0 linear structure whose basis vectors have
        no pairwise adjacent bits after rho o pi (so Round-0 chi is strictly
        affine over the whole subspace) and theta column-parity defect bounded
        by max_theta_defect. When suppress_r1_theta is True, further intersects
        with the GF(2) kernel of the variable Round-1 theta32 column-parity map
        C_1(chi(L(base + v)) ^ chi(L(base))) = 0 (strictly zero Round-1 parity
        when base_state is zero, constant across the subspace otherwise).
    """
    variant, rate_lanes = _validate_rate(rate_bits)
    if mode not in ("cp_kernel", "lin_struct_r0"):
        raise ValueError(f"unknown mode={mode!r}; expected 'cp_kernel' or 'lin_struct_r0'")
    if max_theta_defect < 0:
        raise ValueError("max_theta_defect must be >= 0")

    reserved: List[int] = []
    if base_state is None:
        if with_padding:
            base = make_period32_sha3_padding_base(rate_bits, balance_column=True)
            reserved.append(rate_lanes - 1)
            bal_lane = _padding_balance_lane(rate_lanes)
            if mode == "lin_struct_r0" and bal_lane is not None:
                reserved.append(bal_lane)
        else:
            base = [0] * 25
    else:
        _validate_state25(base_state, "base_state")
        base = [w & MASK64 for w in base_state]
        if not is_period32_sym(base):
            raise ValueError("base_state must be period-32 symmetric")
        if any(base[i] != 0 for i in range(rate_lanes, 25)):
            raise ValueError("base_state must have all-zero capacity lanes")
        if with_padding:
            pad_lane = rate_lanes - 1
            if base[pad_lane] != ZERO_DEFECT_SHA3_PAD_LANE:
                raise ValueError("with_padding=True requires base_state[rate_lanes-1] == ZERO_DEFECT_SHA3_PAD_LANE")
            reserved.append(pad_lane)

    reserved_set = set(reserved)
    free_rows_by_col: List[List[int]] = [
        [y for y in range(5) if (x + 5 * y) < rate_lanes and (x + 5 * y) not in reserved_set]
        for x in range(5)
    ]

    basis_half: List[List[int]] = []
    r0_chi_is_affine = False

    if mode == "cp_kernel":
        for x in range(5):
            ys = free_rows_by_col[x]
            if len(ys) < 2:
                continue
            ref_y = ys[0]
            for y in ys[1:]:
                for z in range(32):
                    hv = [0] * 25
                    hv[x + 5 * ref_y] = 1 << z
                    hv[x + 5 * y] = 1 << z
                    basis_half.append(hv)
        if suppress_r1_theta:
            raise ValueError("suppress_r1_theta is only supported in mode='lin_struct_r0'")
    else:
        r0_chi_is_affine = True
        occupied: set[Tuple[int, int, int]] = set()

        def _can_place(pts: Sequence[Tuple[int, int, int]]) -> bool:
            for px, py, pz in pts:
                if (px, py, pz) in occupied:
                    return False
                if ((px + 1) % 5, py, pz) in occupied or ((px - 1) % 5, py, pz) in occupied:
                    return False
            # Also reject self-adjacency within the same generator vector
            pt_set = set(pts)
            for px, py, pz in pts:
                if ((px + 1) % 5, py, pz) in pt_set or ((px - 1) % 5, py, pz) in pt_set:
                    return False
            return True

        # Stage 1: zero-theta-defect column-parity pairs (prefer non-adjacent rows (0, 2))
        for x in range(5):
            ys = free_rows_by_col[x]
            if len(ys) < 2:
                continue
            pair_order = [
                (0, 2), (1, 3), (0, 3), (1, 4), (2, 4),
                (0, 1), (1, 2), (2, 3), (3, 4), (0, 4),
            ]
            chosen_pair: Optional[Tuple[int, int]] = None
            for y0, y1 in pair_order:
                if y0 in ys and y1 in ys:
                    chosen_pair = (y0, y1)
                    break
            if chosen_pair is None:
                continue
            y0, y1 = chosen_pair
            for z in range(32):
                hv = [0] * 25
                hv[x + 5 * y0] = 1 << z
                hv[x + 5 * y1] = 1 << z
                pts = _nonzero_half_positions_after_rho_pi(hv)
                if _can_place(pts):
                    basis_half.append(hv)
                    occupied.update(pts)

        # Stage 2: optional single-bit rate vars allowing up to max_theta_defect active parity bits
        used_defect = 0
        if max_theta_defect > 0:
            for lane in range(rate_lanes):
                if lane in reserved_set or used_defect >= max_theta_defect:
                    continue
                for z in range(32):
                    if used_defect >= max_theta_defect:
                        break
                    hv = [0] * 25
                    hv[lane] = 1 << z
                    pts = _nonzero_half_positions_after_rho_pi(hv)
                    if _can_place(pts):
                        basis_half.append(hv)
                        occupied.update(pts)
                        used_defect += 1

    basis = [half_to_period32_state(hv) for hv in basis_half]

    r1_rank = -1
    r1_null = -1
    if r0_chi_is_affine:
        r1_rank, r1_null, ns_masks = _compute_r1_theta_stats(base, basis)
        if suppress_r1_theta:
            basis = [_combine_basis_from_mask(basis, m) for m in ns_masks]
            r1_rank = 0
            r1_null = len(basis)

    # Measure maximum Round-0 theta column-parity defect weight over the basis
    base_par = _pack_half_parity([w & MASK32 for w in base])
    if mode == "cp_kernel":
        r0_theta_defect = base_par.bit_count()
    else:
        union_par = base_par
        for bv in basis:
            union_par |= _pack_half_parity([w & MASK32 for w in bv])
        r0_theta_defect = union_par.bit_count()

    return LinearStructureSubspace(
        rate_bits=rate_bits,
        variant=variant,
        mode=mode,
        with_padding=with_padding,
        base_state=base,
        basis=basis,
        r0_theta_defect_bits=r0_theta_defect,
        r0_chi_is_affine=r0_chi_is_affine,
        r1_theta_rank=r1_rank,
        r1_theta_kernel_dim=r1_null,
        reserved_lanes=tuple(reserved),
    )


# ---------------------------------------------------------------------------
# 4. Exact Boolean CNF derivation & DIMACS exporter for R-2 min-weight-4 chi
# ---------------------------------------------------------------------------

def _minimize_false_cubes_to_cnf(num_vars: int, false_minterms: Sequence[int]) -> List[Tuple[int, ...]]:
    """Derive a compact exact CNF blocking false_minterms via Quine-McCluskey + greedy cover.

    Variable k (0-indexed) corresponds to DIMACS literal +(k+1) / -(k+1).
    A cube (val, mask) matches assignment x iff (x & ~mask) == val, where mask has
    1-bits at don't-care positions. Blocking it emits clause OR_{k: ~mask_k} (lit).
    """
    if not false_minterms:
        return []
    full_set = set(false_minterms)
    # Group by popcount of val
    groups: Dict[int, set[Tuple[int, int]]] = {}
    for m in full_set:
        groups.setdefault(m.bit_count(), set()).add((m, 0))

    primes: set[Tuple[int, int]] = set()
    while groups:
        next_groups: Dict[int, set[Tuple[int, int]]] = {}
        used: set[Tuple[int, int]] = set()
        keys = sorted(groups)
        for k in keys:
            if (k + 1) not in groups:
                continue
            for v1, m1 in groups[k]:
                for v2, m2 in groups[k + 1]:
                    if m1 != m2:
                        continue
                    diff = v1 ^ v2
                    if diff and (diff & (diff - 1)) == 0:
                        used.add((v1, m1))
                        used.add((v2, m2))
                        nv = v1 & ~diff
                        nm = m1 | diff
                        next_groups.setdefault(nv.bit_count(), set()).add((nv, nm))
        for g in groups.values():
            for cube in g:
                if cube not in used:
                    primes.add(cube)
        groups = next_groups

    def _covers(cube: Tuple[int, int], m: int) -> bool:
        val, mask = cube
        return (m & ~mask) == val

    # Sort primes deterministically: widest cubes (shortest clauses) first
    prime_list = sorted(primes, key=lambda c: (-c[1].bit_count(), c[1], c[0]))
    prime_cov = [{m for m in full_set if _covers(c, m)} for c in prime_list]

    uncovered = set(full_set)
    selected: List[Tuple[int, int]] = []
    # Pick essential primes first
    minterm_to_primes: Dict[int, List[int]] = {m: [] for m in uncovered}
    for pi, cov in enumerate(prime_cov):
        for m in cov:
            minterm_to_primes[m].append(pi)
    for m, pis in sorted(minterm_to_primes.items()):
        if m in uncovered and len(pis) == 1:
            pi = pis[0]
            selected.append(prime_list[pi])
            uncovered -= prime_cov[pi]
    # Greedy cover for remaining minterms
    while uncovered:
        best_pi = -1
        best_gain = -1
        for pi, cov in enumerate(prime_cov):
            gain = len(cov & uncovered)
            if gain > best_gain:
                best_gain = gain
                best_pi = pi
        if best_gain <= 0:
            raise RuntimeError("failed to cover Boolean false minterms")
        selected.append(prime_list[best_pi])
        uncovered -= prime_cov[best_pi]

    clauses: List[Tuple[int, ...]] = []
    for val, mask in selected:
        cl: List[int] = []
        for bit in range(num_vars):
            if (mask >> bit) & 1:
                continue
            # Assignment has bit == 1 -> negate literal to block it
            cl.append(-(bit + 1) if ((val >> bit) & 1) else (bit + 1))
        clauses.append(tuple(cl))
    return clauses


@lru_cache(maxsize=1)
def derive_chi5_w4_input_cnf() -> Tuple[Tuple[int, ...], ...]:
    """Return exact CNF clauses for w4 <-> (CHI5_W_IN[d] == 4).

    Local vars: 1..5 = d0..d4 (LSB first), 6 = w4 indicator.
    """
    false_minterms: List[int] = []
    for d in range(32):
        expected = 1 if CHI5_W_IN[d] == 4 else 0
        for w4 in (0, 1):
            if w4 != expected:
                false_minterms.append(d | (w4 << 5))
    return tuple(_minimize_false_cubes_to_cnf(6, false_minterms))


@lru_cache(maxsize=1)
def derive_chi5_ddt_cnf() -> Tuple[Tuple[int, ...], ...]:
    """Return exact CNF clauses for CHI5_DDT[d][o] > 0.

    Local vars: 1..5 = d0..d4, 6..10 = o0..o4.
    """
    false_minterms: List[int] = []
    for d in range(32):
        for o in range(32):
            if CHI5_DDT[d][o] == 0:
                false_minterms.append(d | (o << 5))
    return tuple(_minimize_false_cubes_to_cnf(10, false_minterms))


@lru_cache(maxsize=1)
def derive_chi5_w4_transition_cnf() -> Tuple[Tuple[int, ...], ...]:
    """Return exact CNF clauses for CHI5_DDT[d][o] > 0 AND (w4 <-> (DDT[d][o] == 2)).

    Local vars: 1..5 = d0..d4, 6..10 = o0..o4, 11 = w4 indicator.
    Note: for chi5, DDT[d][o] == 2 holds iff DDT[d][o] > 0 and CHI5_W_IN[d] == 4,
    so the exact conjunction is compact without needing 11-var minimization.
    """
    clauses: List[Tuple[int, ...]] = list(derive_chi5_ddt_cnf())
    for cl in derive_chi5_w4_input_cnf():
        remapped: List[int] = []
        for lit in cl:
            v = abs(lit)
            nv = 11 if v == 6 else v
            remapped.append(nv if lit > 0 else -nv)
        clauses.append(tuple(remapped))
    return tuple(clauses)


def _instantiate_clause_template(
    template: Sequence[Tuple[int, ...]],
    local_vars: Sequence[int],
) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []
    for cl in template:
        out.append(tuple(local_vars[abs(l) - 1] if l > 0 else -local_vars[abs(l) - 1] for l in cl))
    return out


def encode_at_most_k_seq(
    lits: Sequence[int],
    k: int,
    next_var: int,
) -> Tuple[List[Tuple[int, ...]], int]:
    """Encode sum(lits) <= k using Sinz's sequential counter encoding.

    Returns (clauses, updated_next_var).
    """
    n = len(lits)
    if k < 0:
        return [()], next_var
    if k >= n:
        return [], next_var
    if k == 0:
        return [(-lit,) for lit in lits], next_var

    clauses: List[Tuple[int, ...]] = []
    # s[i][j] for i in 0..n-2, j in 0..k-1 means sum(lits[0..i]) >= j+1
    s: List[List[int]] = []
    for _ in range(n - 1):
        row = list(range(next_var, next_var + k))
        next_var += k
        s.append(row)

    clauses.append((-lits[0], s[0][0]))
    for j in range(1, k):
        clauses.append((-s[0][j],))

    for i in range(1, n - 1):
        clauses.append((-lits[i], s[i][0]))
        clauses.append((-s[i - 1][0], s[i][0]))
        for j in range(1, k):
            clauses.append((-lits[i], -s[i - 1][j - 1], s[i][j]))
            clauses.append((-s[i - 1][j], s[i][j]))
        clauses.append((-lits[i], -s[i - 1][k - 1]))

    clauses.append((-lits[n - 1], -s[n - 2][k - 1]))
    return clauses, next_var


def _add_xor2_lit(clauses: List[Tuple[int, ...]], a: int, b: int, out: int) -> None:
    clauses.append((-a, -b, -out))
    clauses.append((-a, b, out))
    clauses.append((a, -b, out))
    clauses.append((a, b, -out))


def _add_xor3_lit(clauses: List[Tuple[int, ...]], a: int, b: int, c: int, out: int) -> None:
    clauses.append((a, b, c, -out))
    clauses.append((a, b, -c, out))
    clauses.append((a, -b, c, out))
    clauses.append((a, -b, -c, -out))
    clauses.append((-a, b, c, out))
    clauses.append((-a, b, -c, -out))
    clauses.append((-a, -b, c, -out))
    clauses.append((-a, -b, -c, out))


@dataclass
class CnfExport:
    """Self-contained DIMACS CNF instance with metadata comments and variable map."""

    num_vars: int
    clauses: List[Tuple[int, ...]]
    comments: List[str]
    var_map: Dict[str, object]

    def to_dimacs(self) -> str:
        lines = [f"c {msg}" for msg in self.comments]
        lines.append(f"p cnf {self.num_vars} {len(self.clauses)}")
        for cl in self.clauses:
            if cl:
                lines.append(" ".join(str(lit) for lit in cl) + " 0")
            else:
                lines.append("0")
        return "\n".join(lines) + "\n"


def export_penultimate_w4_cnf(
    rounds: int = 6,
    max_w4: int = 4,
    *,
    period32: bool = True,
    rate_bits: int = 1088,
    mode: str = "input_min",
    num_slices: Optional[int] = None,
    include_transition_round: bool = False,
    require_nonzero: bool = False,
    fixed_d_rows: Optional[Mapping[Tuple[int, int], int]] = None,
    fixed_o_rows: Optional[Mapping[Tuple[int, int], int]] = None,
) -> CnfExport:
    """Export a DIMACS CNF capping weight-4 chi5 S-boxes in penultimate round R-2.

    Uses 0-indexed rounds 0..R-1, so the penultimate round is target_round = R - 2
    (e.g., 3 for R=5, 4 for R=6, 5 for R=7).

    Modes:
      - "input_min": models exact w4_var <-> (CHI5_W_IN[d] == 4) on beta_{R-2}.
      - "transition": models exact CHI5_DDT[d][o] > 0 and w4_var <-> (DDT == 2)
        between beta_{R-2} and pre-iota alpha_{R-1}.
    """
    variant, _ = _validate_rate(rate_bits)
    if not (3 <= rounds <= len(ROUND_CONSTANTS)):
        raise ValueError(f"rounds must be in 3..{len(ROUND_CONSTANTS)}, got {rounds}")
    if mode not in ("input_min", "transition"):
        raise ValueError(f"unknown mode={mode!r}; expected 'input_min' or 'transition'")

    target_round = rounds - 2
    full_slices = 32 if period32 else 64
    if num_slices is None:
        n_slices = full_slices
    else:
        if include_transition_round and num_slices != full_slices:
            raise ValueError("include_transition_round=True requires full slice count")
        if not (1 <= num_slices <= full_slices):
            raise ValueError(f"num_slices must be in 1..{full_slices}, got {num_slices}")
        n_slices = num_slices

    clauses: List[Tuple[int, ...]] = []
    next_var = 1

    def _alloc(n: int) -> List[int]:
        nonlocal next_var
        vs = list(range(next_var, next_var + n))
        next_var += n
        return vs

    def _bidx(x: int, y: int, z: int) -> int:
        return n_slices * (x + 5 * y) + z

    a_pre_vars: Optional[List[int]] = None
    if include_transition_round:
        if target_round < 1:
            raise ValueError(f"include_transition_round requires target_round >= 1, got {target_round}")
        state_bits = 25 * full_slices
        a_pre_vars = _alloc(state_bits)
        # For period-32 internal diff, round R-2 input passes through iota_{R-3} (DRC32[target_round - 1]).
        a_in_lits = list(a_pre_vars)
        if period32:
            drc = DRC32[target_round - 1]
            for z in range(32):
                if (drc >> z) & 1:
                    a_in_lits[z] = -a_pre_vars[z]

        col_h = _alloc(5 * full_slices)
        col_c = _alloc(5 * full_slices)
        col_d = _alloc(5 * full_slices)
        for x in range(5):
            for z in range(full_slices):
                cz = full_slices * x + z
                _add_xor3_lit(
                    clauses,
                    a_in_lits[_bidx(x, 0, z)],
                    a_in_lits[_bidx(x, 1, z)],
                    a_in_lits[_bidx(x, 2, z)],
                    col_h[cz],
                )
                _add_xor3_lit(
                    clauses,
                    col_h[cz],
                    a_in_lits[_bidx(x, 3, z)],
                    a_in_lits[_bidx(x, 4, z)],
                    col_c[cz],
                )
        for x in range(5):
            xm1 = (x + 4) % 5
            xp1 = (x + 1) % 5
            for z in range(full_slices):
                _add_xor2_lit(
                    clauses,
                    col_c[full_slices * xm1 + z],
                    col_c[full_slices * xp1 + ((z - 1) % full_slices)],
                    col_d[full_slices * x + z],
                )
        beta_vars = _alloc(state_bits)
        for y in range(5):
            for x in range(5):
                lane = x + 5 * y
                nx = y
                ny = (2 * x + 3 * y) % 5
                rot = RHO_OFFSETS[lane] % full_slices
                for z in range(full_slices):
                    _add_xor2_lit(
                        clauses,
                        a_in_lits[_bidx(x, y, z)],
                        col_d[full_slices * x + z],
                        beta_vars[_bidx(nx, ny, (z + rot) % full_slices)],
                    )
        if require_nonzero:
            clauses.append(tuple(a_in_lits))
    else:
        beta_vars = _alloc(25 * n_slices)
        if require_nonzero:
            clauses.append(tuple(beta_vars))

    alpha_vars: Optional[List[int]] = None
    if mode == "transition":
        alpha_vars = _alloc(25 * n_slices)

    w4_vars = _alloc(5 * n_slices)
    if mode == "input_min":
        w4_tmpl = derive_chi5_w4_input_cnf()
        for y in range(5):
            for z in range(n_slices):
                row_id = n_slices * y + z
                local = [beta_vars[_bidx(x, y, z)] for x in range(5)] + [w4_vars[row_id]]
                clauses.extend(_instantiate_clause_template(w4_tmpl, local))
    else:
        assert alpha_vars is not None
        wt_tmpl = derive_chi5_w4_transition_cnf()
        for y in range(5):
            for z in range(n_slices):
                row_id = n_slices * y + z
                local = (
                    [beta_vars[_bidx(x, y, z)] for x in range(5)]
                    + [alpha_vars[_bidx(x, y, z)] for x in range(5)]
                    + [w4_vars[row_id]]
                )
                clauses.extend(_instantiate_clause_template(wt_tmpl, local))

    if fixed_d_rows:
        for (y, z), pat in sorted(fixed_d_rows.items()):
            if not (0 <= y < 5 and 0 <= z < n_slices and 0 <= pat < 32):
                raise ValueError(f"invalid fixed_d_rows entry {(y, z)}: {pat}")
            for x in range(5):
                v = beta_vars[_bidx(x, y, z)]
                clauses.append((v,) if ((pat >> x) & 1) else (-v,))

    if fixed_o_rows:
        if alpha_vars is None:
            raise ValueError("fixed_o_rows requires mode='transition'")
        for (y, z), pat in sorted(fixed_o_rows.items()):
            if not (0 <= y < 5 and 0 <= z < n_slices and 0 <= pat < 32):
                raise ValueError(f"invalid fixed_o_rows entry {(y, z)}: {pat}")
            for x in range(5):
                v = alpha_vars[_bidx(x, y, z)]
                clauses.append((v,) if ((pat >> x) & 1) else (-v,))

    card_clauses, next_var = encode_at_most_k_seq(w4_vars, max_w4, next_var)
    clauses.extend(card_clauses)

    num_vars = next_var - 1
    comments = [
        f"Keccak-f[1600] {variant} (rate={rate_bits}) penultimate-round min-weight-4 chi CNF",
        f"rounds={rounds} target_round={target_round} (0-indexed R-2) period32={period32} slices={n_slices}",
        f"mode={mode} max_w4={max_w4} include_transition_round={include_transition_round} require_nonzero={require_nonzero}",
        f"drc32_prev_iota=0x{DRC32[target_round - 1]:08x}",
        f"beta_vars={beta_vars[0]}..{beta_vars[-1]} w4_vars={w4_vars[0]}..{w4_vars[-1]}",
    ]
    if alpha_vars is not None:
        comments.append(f"alpha_next_vars={alpha_vars[0]}..{alpha_vars[-1]}")
    if a_pre_vars is not None:
        comments.append(f"a_pre_vars={a_pre_vars[0]}..{a_pre_vars[-1]}")

    var_map: Dict[str, object] = {
        "a_pre_vars": a_pre_vars,
        "beta_vars": beta_vars,
        "alpha_next_vars": alpha_vars,
        "w4_vars": w4_vars,
        "n_slices": n_slices,
        "target_round": target_round,
    }
    return CnfExport(num_vars=num_vars, clauses=clauses, comments=comments, var_map=var_map)


# ---------------------------------------------------------------------------
# 5. Diagnostic report & CLI (--rate, --rounds)
# ---------------------------------------------------------------------------

def diagnose_config(
    rate_bits: int = 1088,
    rounds: int = 6,
    *,
    max_w4: int = 4,
    cnf_mode: str = "input_min",
    with_padding: bool = False,
    verify_ref: bool = False,
) -> Dict[str, object]:
    """Compute a diagnostic summary for round-reduced SHA-3 period-32 analysis."""
    variant, rate_lanes = _validate_rate(rate_bits)
    if not (3 <= rounds <= len(ROUND_CONSTANTS)):
        raise ValueError(f"rounds must be in 3..{len(ROUND_CONSTANTS)}, got {rounds}")

    cp = build_period32_linear_structure(rate_bits, mode="cp_kernel", with_padding=with_padding)
    ls = build_period32_linear_structure(rate_bits, mode="lin_struct_r0", with_padding=with_padding)
    ls_r1 = build_period32_linear_structure(
        rate_bits, mode="lin_struct_r0", with_padding=with_padding, suppress_r1_theta=True
    )
    cnf = export_penultimate_w4_cnf(
        rounds=rounds, max_w4=max_w4, period32=True, rate_bits=rate_bits, mode=cnf_mode
    )

    chi_in_dist = {w: CHI5_W_IN.count(w) for w in (0, 2, 3, 4)}
    ddt_dist = {0: 0, 2: 0, 3: 0, 4: 0}
    for d in range(32):
        for o in range(32):
            w = chi5_transition_weight(d, o)
            if w is not None:
                ddt_dist[w] += 1

    drc_info = [
        {"round": r, "drc32": f"0x{DRC32[r]:08x}", "hw": DRC32[r].bit_count()}
        for r in range(rounds)
    ]

    report: Dict[str, object] = {
        "variant": variant,
        "rate_bits": rate_bits,
        "capacity_bits": 1600 - rate_bits,
        "rate_lanes": rate_lanes,
        "rounds": rounds,
        "penultimate_round": rounds - 2,
        "with_padding": with_padding,
        "drc32_schedule": drc_info,
        "cp_kernel_dim": cp.dim,
        "lin_struct_r0": {
            "dim": ls.dim,
            "r0_theta_defect_bits": ls.r0_theta_defect_bits,
            "r0_chi_is_affine": ls.r0_chi_is_affine,
            "r1_theta_rank": ls.r1_theta_rank,
            "r1_theta_kernel_dim": ls.r1_theta_kernel_dim,
            "r1_zero_theta_dim": ls_r1.dim,
        },
        "chi5_summary": {
            "input_min_weight_counts": chi_in_dist,
            "transition_weight_counts": ddt_dist,
            "w4_input_patterns": list(CHI5_W4_INPUTS),
            "w4_input_cnf_clauses": len(derive_chi5_w4_input_cnf()),
            "ddt_cnf_clauses": len(derive_chi5_ddt_cnf()),
            "w4_transition_cnf_clauses": len(derive_chi5_w4_transition_cnf()),
        },
        "penultimate_w4_cnf": {
            "mode": cnf_mode,
            "max_w4": max_w4,
            "num_vars": cnf.num_vars,
            "num_clauses": len(cnf.clauses),
        },
    }
    if verify_ref:
        report["keccak_ref_check"] = verify_against_keccak_ref((rounds,))
    return report


def _format_report(report: Dict[str, object]) -> str:
    ls = report["lin_struct_r0"]
    chi = report["chi5_summary"]
    cnf = report["penultimate_w4_cnf"]
    assert isinstance(ls, dict) and isinstance(chi, dict) and isinstance(cnf, dict)
    drc_str = ", ".join(
        f"r{e['round']}:{e['drc32']}(hw={e['hw']})"
        for e in report["drc32_schedule"]  # type: ignore[union-attr]
    )
    lines = [
        f"=== {report['variant']} (rate={report['rate_bits']}, cap={report['capacity_bits']}, "
        f"R={report['rounds']}, R-2={report['penultimate_round']}, pad={report['with_padding']}) ===",
        f"dRC32: {drc_str}",
        f"CP-kernel dim (period-32, zero theta0 defect): {report['cp_kernel_dim']}",
        f"Lin-struct R0 dim: {ls['dim']} (theta0_defect={ls['r0_theta_defect_bits']}, "
        f"chi0_affine={ls['r0_chi_is_affine']}, theta1_rank={ls['r1_theta_rank']}, "
        f"theta1_zero_dim={ls['r1_zero_theta_dim']})",
        f"chi5 W_IN dist: {chi['input_min_weight_counts']} | DDT dist: {chi['transition_weight_counts']} | "
        f"forced-w4={len(chi['w4_input_patterns'])} patterns",
        f"chi5 CNF templates: w4_in={chi['w4_input_cnf_clauses']} cl, "
        f"ddt={chi['ddt_cnf_clauses']} cl, w4_trans={chi['w4_transition_cnf_clauses']} cl",
        f"R-2 w4 CNF ({cnf['mode']}, max_w4={cnf['max_w4']}): "
        f"vars={cnf['num_vars']}, clauses={cnf['num_clauses']}",
    ]
    if "keccak_ref_check" in report:
        lines.append(f"keccak_ref check: {report['keccak_ref_check']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Keccak-f[1600] period-32 linear-structure and R-2 min-weight-4 chi diagnostic tool."
    )
    parser.add_argument(
        "--rate",
        type=int,
        default=1088,
        choices=sorted(SUPPORTED_RATES),
        help="SHA-3 rate in bits: 832 (SHA3-384), 1088 (SHA3-256), 1152 (SHA3-224).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=6,
        help="Number of Keccak rounds (3..24; primary targets: 5, 6, 7).",
    )
    parser.add_argument(
        "--max-w4",
        type=int,
        default=4,
        help="Weight-4 S-box cap for penultimate-round DIMACS CNF stats/export.",
    )
    parser.add_argument(
        "--cnf-mode",
        choices=("input_min", "transition"),
        default="input_min",
        help="Penultimate-round weight-4 CNF encoding mode.",
    )
    parser.add_argument(
        "--with-padding",
        action="store_true",
        help="Reserve last rate lane for zero-defect period-32 SHA-3 padding.",
    )
    parser.add_argument(
        "--export-cnf",
        type=str,
        default="",
        help="Write R-2 DIMACS CNF to path, or '-' for stdout.",
    )
    parser.add_argument(
        "--verify-ref",
        action="store_true",
        help="Cross-check round propagation against sibling keccak_ref.py.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit diagnostic report as JSON.",
    )
    args = parser.parse_args(argv)

    if args.export_cnf:
        cnf = export_penultimate_w4_cnf(
            rounds=args.rounds,
            max_w4=args.max_w4,
            period32=True,
            rate_bits=args.rate,
            mode=args.cnf_mode,
        )
        dimacs = cnf.to_dimacs()
        if args.export_cnf == "-":
            sys.stdout.write(dimacs)
        else:
            Path(args.export_cnf).write_text(dimacs, encoding="utf-8")
        return 0

    report = diagnose_config(
        rate_bits=args.rate,
        rounds=args.rounds,
        max_w4=args.max_w4,
        cnf_mode=args.cnf_mode,
        with_padding=args.with_padding,
        verify_ref=args.verify_ref,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
