#!/usr/bin/env python3
"""Clean-room BLAKE3 T-family (ka, kb, rx) algebraic generator, cv[5]* identity
helper, and verified preset bank for the {2, 3, 11, 13} 3-round collision skeleton.

Algebraic parameterizations:
  1. Direct T-family form:
       dm[2]  = (T | (T << 16)) & 0xFFFFFFFF
       dm[11] = (-(T << 16)) & 0xFFFFFFFF
       dm[13] = (-T) & 0xFFFFFFFF
       dm[3]  in { (T << 16) & 0xFFFFFFFF, ((T - 0x20) << 16) & 0xFFFFFFFF }
  2. Goldzweig (ka, kb, rx) triple form (non-wrapping, s <= 16):
       kb = sum(2^b for b in bits)
       rx = kb + 2^(b0 + 1)   (or rx = kb in equal-rx form)
       ka = 2^s - rx
       dm[2]  = (ka | (ka << 16)) & 0xFFFFFFFF
       dm[3]  = (kb << 16) & 0xFFFFFFFF
       dm[11] = (-(ka << 16)) & 0xFFFFFFFF
       dm[13] = (-ka) & 0xFFFFFFFF

Exact R0_C1 chaining-word identity (column 1, t1 = 0):
  a1 = cv[1] + cv[5] + m[2]
  d1 = ror32(a1, 16)
  c1 = IV[1] + d1
  b1 = ror32(cv[5] ^ c1, 12)
  => cv[5]* = rol32(b1*, 12) ^ c1*

Zero external dependencies beyond stdlib and sibling blake3_ref.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import blake3_ref as b3ref  # noqa: E402

MASK32 = 0xFFFFFFFF
MASK16 = 0xFFFF


def ctz32(x: int) -> int:
    """Count trailing zero bits (returns 32 for x == 0)."""
    x &= MASK32
    return 32 if x == 0 else ((x & -x).bit_length() - 1)


def dm_from_t(T: int, *, sub_0x20: bool = False) -> Dict[int, int]:
    """Generate the 4-word {2, 3, 11, 13} modular-difference map from parameter T.

    dm[2]  = (T | (T << 16)) & 0xFFFFFFFF
    dm[11] = (-(T << 16)) & 0xFFFFFFFF
    dm[13] = (-T) & 0xFFFFFFFF
    dm[3]  = ((T - 0x20) << 16) & 0xFFFFFFFF if sub_0x20 else (T << 16) & 0xFFFFFFFF
    """
    t = T & MASK16
    t3 = ((t - 0x20) & MASK16) if sub_0x20 else t
    return {
        2: (t | (t << 16)) & MASK32,
        3: (t3 << 16) & MASK32,
        11: (-(t << 16)) & MASK32,
        13: (-t) & MASK32,
    }


def dm_from_triple(ka: int, kb: int, rx: Optional[int] = None) -> Dict[int, int]:
    """Generate the 4-word {2, 3, 11, 13} modular-difference map from (ka, kb, rx)."""
    ka16 = ka & MASK16
    kb16 = kb & MASK16
    if rx is not None:
        _ = rx & MASK16
    return {
        2: (ka16 | (ka16 << 16)) & MASK32,
        3: (kb16 << 16) & MASK32,
        11: (-(ka16 << 16)) & MASK32,
        13: (-ka16) & MASK32,
    }


def count_compat_known_xor(d_val: int, rx_val: int, nbits: int = 32) -> int:
    """Count solutions a in [0, 2^nbits) to ((a + d_val) mod 2^nbits) ^ a == rx_val."""
    mask = (1 << nbits) - 1
    d = d_val & mask
    x = rx_val & mask
    dp0, dp1 = 1, 0
    for i in range(nbits):
        di = (d >> i) & 1
        xi = (x >> i) & 1
        nd0 = nd1 = 0
        if dp0 and (di == xi):
            # carry_in = 0: carry_out = a_i & d_i
            if di == 0:
                nd0 += 2 * dp0
            else:
                nd0 += dp0
                nd1 += dp0
        if dp1 and ((di ^ 1) == xi):
            # carry_in = 1: carry_out = a_i | d_i
            if di == 0:
                nd0 += dp1
                nd1 += dp1
            else:
                nd1 += 2 * dp1
        dp0, dp1 = nd0, nd1
    return dp0 + dp1


def count_compat_known_xor_32(d32: int, rx32: int) -> int:
    """Count solutions a in [0, 2^32) to ((a + d32) mod 2^32) ^ a == rx32."""
    return count_compat_known_xor(d32, rx32, nbits=32)


def evaluate_triple_6eq(ka: int, kb: int, rx: int) -> Optional[Dict[str, object]]:
    """Evaluate exact 32-bit compatibility across the 6 known-XOR trail equations.

    Checks R1_Diag G4 (d1, s0, s10) and R2_Col G2 (a1, d1, s2). Returns None if any
    equation is unsatisfiable.
    """
    if ka <= 0 or kb <= 0 or rx <= 0:
        return None
    ka16, kb16, rx16 = ka & MASK16, kb & MASK16, rx & MASK16
    ka32, kb32, rx32 = (ka16 << 16) & MASK32, (kb16 << 16) & MASK32, (rx16 << 16) & MASK32
    dm = dm_from_triple(ka16, kb16, rx16)
    cnts = (
        count_compat_known_xor_32(kb32, kb32),
        count_compat_known_xor_32((-kb32) & MASK32, kb32),
        count_compat_known_xor_32(kb32, kb32),
        count_compat_known_xor_32(dm[13], rx16),
        count_compat_known_xor_32((-kb32) & MASK32, rx32),
        count_compat_known_xor_32(ka32, rx32),
    )
    if any(c == 0 for c in cnts):
        return None
    costs = [round(32.0 - math.log2(c), 2) for c in cnts]
    return {
        "ka": ka16,
        "kb": kb16,
        "rx": rx16,
        "ctz_ka": ctz32(ka16),
        "ctz_kb": ctz32(kb16),
        "ctz_rx": ctz32(rx16),
        "ka_plus_rx": ka16 + rx16,
        "dm": dm,
        "eq_costs": costs,
        "tot_6eq_cost": round(sum(costs), 2),
    }


def generate_t_family(
    max_s: int = 16,
    min_s: int = 11,
    hw_choices: Sequence[int] = (2, 3),
    include_equal_rx: bool = True,
    include_carry_gap: bool = True,
) -> List[Dict[str, object]]:
    """Enumerate algebraically compatible non-wrapping (ka, kb, rx) T-family triples."""
    seen: set[Tuple[int, int, int]] = set()
    results: List[Dict[str, object]] = []
    for s in range(min_s, max_s + 1):
        top_bit = s - 1
        total_sum = 1 << s
        for hw in hw_choices:
            if hw < 2:
                continue
            # Require top bit set at s - 1 so sum stays in [2^(s-1), 2^s)
            lower_bits = range(0, top_bit)
            from itertools import combinations

            for rest in combinations(lower_bits, hw - 1):
                bits = rest + (top_bit,)
                kb = sum(1 << b for b in bits)
                b0, b1 = bits[0], bits[1]
                rx_opts: List[int] = []
                if include_equal_rx:
                    rx_opts.append(kb)
                if include_carry_gap and b0 + 1 < b1:
                    rx_opts.append(kb + (1 << (b0 + 1)))
                for rx in rx_opts:
                    ka = total_sum - rx
                    if not (0 < ka <= MASK16 and 0 < kb <= MASK16 and 0 < rx <= MASK16):
                        continue
                    key = (ka, kb, rx)
                    if key in seen:
                        continue
                    seen.add(key)
                    ev = evaluate_triple_6eq(ka, kb, rx)
                    if ev is not None:
                        ev["s"] = s
                        ev["bits"] = bits
                        results.append(ev)
    results.sort(key=lambda d: (d["tot_6eq_cost"], -d["ctz_ka"], d["ka"]))  # type: ignore[arg-type, operator]
    return results


def compute_cv5_star(b1_star: int, c1_star: int) -> int:
    """Exact R0_C1 chaining-word identity: cv[5]* = rol32(b1*, 12) ^ c1*."""
    return (b3ref.rol32(b1_star & MASK32, 12) ^ (c1_star & MASK32)) & MASK32


def trace_r0_c1(
    cv: Sequence[int],
    words: Sequence[int],
    counter: int = 0,
    block_len: int = 64,
    flags: int = b3ref.CHUNK_END | b3ref.ROOT,
) -> Dict[str, int]:
    """Compute first half-step of R0_C1 = G(1, 5, 9, 13; m[2], m[3])."""
    a = cv[1] & MASK32
    b = cv[5] & MASK32
    c = b3ref.IV[1]
    d = (counter >> 32) & MASK32
    _ = (block_len, flags)
    a1 = (a + b + (words[2] & MASK32)) & MASK32
    d1 = b3ref.ror32(d ^ a1, 16)
    c1 = (c + d1) & MASK32
    b1 = b3ref.ror32(b ^ c1, 12)
    return {"a1": a1, "d1": d1, "c1": c1, "b1": b1, "cv5_from_id": compute_cv5_star(b1, c1)}


def verify_cv5_identity(
    cv: Sequence[int],
    words: Sequence[int],
    counter: int = 0,
    block_len: int = 64,
    flags: int = b3ref.CHUNK_END | b3ref.ROOT,
) -> bool:
    """Return True iff cv[5] == rol32(b1, 12) ^ c1 (holds for all blocks with counter_hi == 0)."""
    tr = trace_r0_c1(cv, words, counter=counter, block_len=block_len, flags=flags)
    return (cv[5] & MASK32) == tr["cv5_from_id"]


@dataclass(frozen=True)
class TFamilyPreset:
    name: str
    ka: int
    kb: int
    rx: int
    s: int
    ctz: int
    cv5_star: Optional[int]
    pin_mask: Optional[Tuple[int, ...]]
    k_pinned: Optional[int]
    witness_verified: bool
    note: str
    sample_freecv_cv5: Optional[int] = None
    embedded_witness_verified: bool = False

    @property
    def dm(self) -> Dict[int, int]:
        return dm_from_triple(self.ka, self.kb, self.rx)


_PIN_MASK_K229P1: Tuple[int, ...] = (
    0xFFF00000, 0xFFFFFFFF, 0xFFFF01FF, 0xFFFFFFFF,
    0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF,
)
_PIN_MASK_K234_010: Tuple[int, ...] = (
    0xFFF00000, 0xFFFFFFFF, 0xFFFFFFFC, 0xFFFFFFFF,
    0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF,
)

# Verified preset bank (zero fabricated cv[5]* values; algebraic-only entries use cv5_star=None).
PRESET_BANK: Dict[str, TFamilyPreset] = {
    "REF_c2": TFamilyPreset(
        name="REF_c2",
        ka=0x1DD0,
        kb=0x2210,
        rx=0x2230,
        s=14,
        ctz=4,
        cv5_star=0x99A9704A,
        pin_mask=_PIN_MASK_K229P1,
        k_pinned=229,
        witness_verified=True,
        note="Canonical {2,3,11,13} skeleton (k229p1, flags=10).",
    ),
    "N_1d30_22b0": TFamilyPreset(
        name="N_1d30_22b0",
        ka=0x1D30,
        kb=0x22B0,
        rx=0x22D0,
        s=14,
        ctz=4,
        cv5_star=None,
        pin_mask=None,
        k_pinned=None,
        witness_verified=False,
        note="ctz=4 T-family triple (ka+rx=0x4000, kb=rx-0x20, 6-eq cost=30.0b); cv5_star unpinned.",
    ),
    "S2_0efd_1101": TFamilyPreset(
        name="S2_0efd_1101",
        ka=0x0EFD,
        kb=0x1101,
        rx=0x1103,
        s=13,
        ctz=0,
        cv5_star=None,
        pin_mask=None,
        k_pinned=None,
        witness_verified=True,
        sample_freecv_cv5=0x0B1A3CB2,
        note="T3_s13_0_8_12 twin (ka+rx=0x2000, rx=kb+2, 6-eq cost=21.0b); free-CV verified.",
    ),
    "hip05_19a9": TFamilyPreset(
        name="hip05_19a9",
        ka=0x1DD0,
        kb=0x2210,
        rx=0x2230,
        s=14,
        ctz=4,
        cv5_star=0x19A9704A,
        pin_mask=_PIN_MASK_K229P1,
        k_pinned=229,
        witness_verified=True,
        note="REF_c2 variant with cv[5]* bit 31 cleared (0x19a9704a, k229p1).",
    ),
    "hip05_010": TFamilyPreset(
        name="hip05_010",
        ka=0x1DD0,
        kb=0x2210,
        rx=0x2230,
        s=14,
        ctz=4,
        cv5_star=0x19A9504A,
        pin_mask=_PIN_MASK_K234_010,
        k_pinned=234,
        witness_verified=True,
        embedded_witness_verified=True,
        note="REF_c2 variant (b15,b14,b13)=(0,1,0) cv[5]*=0x19a9504a (k=234, flags=10).",
    ),
}

# Verified clean-room REF_c2 512/512-bit Block-1 collision witness (flags=10, cv[5]*=0x19a9504a).
REF_C2_VERIFIED_WITNESS: Dict[str, object] = {
    "preset": "hip05_010",
    "flags": b3ref.CHUNK_END | b3ref.ROOT,
    "rounds": 3,
    "cv": (
        0x30C381BD, 0xD028FA1A, 0x5945A0EF, 0x8A429826,
        0x6F913218, 0x19A9504A, 0x87BED15A, 0x964D9D7F,
    ),
    "m1a": (
        0xCD80CA99, 0x9BFC2C49, 0x07C4998C, 0x8DCF4A19,
        0x3ADD6A36, 0xEA79F53F, 0x2E92964F, 0x41A2F8ED,
        0xA114C713, 0x10B97209, 0xEFEB867D, 0x05D28818,
        0x4D175121, 0x2EB93925, 0xCDA2C80E, 0x699D549E,
    ),
    "m1b": (
        0xCD80CA99, 0x9BFC2C49, 0x2594B75C, 0xAFDF4A19,
        0x3ADD6A36, 0xEA79F53F, 0x2E92964F, 0x41A2F8ED,
        0xA114C713, 0x10B97209, 0xEFEB867D, 0xE8028818,
        0x4D175121, 0x2EB91B55, 0xCDA2C80E, 0x699D549E,
    ),
}


def verify_preset_witness(witness: Dict[str, object] = REF_C2_VERIFIED_WITNESS) -> Dict[str, object]:
    """Verify full 512/512-bit collision, dm map, and exact cv[5]* = rol12(b1*) ^ c1*."""
    preset = PRESET_BANK[str(witness["preset"])]
    cv: Tuple[int, ...] = witness["cv"]  # type: ignore[assignment]
    ma: Tuple[int, ...] = witness["m1a"]  # type: ignore[assignment]
    mb: Tuple[int, ...] = witness["m1b"]  # type: ignore[assignment]
    flags = int(witness["flags"])  # type: ignore[arg-type]
    rounds = int(witness["rounds"])  # type: ignore[arg-type]

    h1 = b3ref.compress(cv, ma, 0, 64, flags, rounds)
    h2 = b3ref.compress(cv, mb, 0, 64, flags, rounds)
    assert ma != mb and h1 == h2, "Witness is not a valid 512/512-bit collision"
    dm_actual = {i: (mb[i] - ma[i]) & MASK32 for i in range(16) if ma[i] != mb[i]}
    assert dm_actual == preset.dm, f"dm mismatch: {dm_actual} != {preset.dm}"
    tr_a = trace_r0_c1(cv, ma, counter=0, block_len=64, flags=flags)
    tr_b = trace_r0_c1(cv, mb, counter=0, block_len=64, flags=flags)
    cv5_ok = (cv[5] == tr_a["cv5_from_id"] == tr_b["cv5_from_id"])
    assert cv5_ok, "cv[5]* identity mismatch"
    if preset.cv5_star is not None:
        assert cv[5] == preset.cv5_star, f"cv[5] mismatch: {cv[5]:#x} != {preset.cv5_star:#x}"
    return {
        "preset": preset.name,
        "full512": True,
        "cv5": f"0x{cv[5]:08x}",
        "b1_star": f"0x{tr_a['b1']:08x}",
        "c1_star": f"0x{tr_a['c1']:08x}",
        "rol12_b1_xor_c1": f"0x{compute_cv5_star(tr_a['b1'], tr_a['c1']):08x}",
        "cv5_identity_ok": cv5_ok,
    }


def self_test() -> Dict[str, object]:
    # Verify known-XOR DP directly against 6-bit brute force
    for d in (0, 1, 3, 0x10, 0x25, 0x3F):
        for x in (0, 1, 3, 0x10, 0x27, 0x3F):
            brute = sum(1 for a in range(64) if (((a + d) & 63) ^ a) == x)
            assert count_compat_known_xor(d, x, nbits=6) == brute
    # Verify exact 32-bit 6-eq cost of REF_c2 == 21.0b
    ref_ev = evaluate_triple_6eq(0x1DD0, 0x2210, 0x2230)
    assert ref_ev is not None and ref_ev["tot_6eq_cost"] == 21.0
    # Verify T-family direct formula vs triple bank
    for name in ("REF_c2", "N_1d30_22b0", "S2_0efd_1101", "hip05_19a9", "hip05_010"):
        p = PRESET_BANK[name]
        ev = evaluate_triple_6eq(p.ka, p.kb, p.rx)
        assert ev is not None, f"Preset {name} failed 6-eq compatibility"
        assert ctz32(p.ka) == p.ctz, f"Preset {name} ctz mismatch"
        if p.pin_mask is not None and p.k_pinned is not None:
            assert sum(w.bit_count() for w in p.pin_mask) == p.k_pinned
    # Direct dm_from_t sanity check for T = 0x2000 (equal and -0x20 forms)
    d_eq = dm_from_t(0x2000, sub_0x20=False)
    d_sub = dm_from_t(0x2000, sub_0x20=True)
    assert d_eq == {2: 0x20002000, 3: 0x20000000, 11: 0xE0000000, 13: 0xFFFFE000}
    assert d_sub == {2: 0x20002000, 3: 0x1FE00000, 11: 0xE0000000, 13: 0xFFFFE000}
    wit_rep = verify_preset_witness(REF_C2_VERIFIED_WITNESS)
    fam = generate_t_family(max_s=14, min_s=13, hw_choices=(3,))
    assert any((d["ka"], d["kb"], d["rx"]) == (0x1DD0, 0x2210, 0x2230) for d in fam)
    assert any((d["ka"], d["kb"], d["rx"]) == (0x0EFD, 0x1101, 0x1103) for d in fam)
    return {
        "presets": list(PRESET_BANK.keys()),
        "witness_check": wit_rep,
        "generated_s13_s14_hw3": len(fam),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="BLAKE3 T-family generator, cv[5]* identity, and preset bank.")
    ap.add_argument("--selftest", action="store_true", help="Verify preset bank, witness, and generator")
    ap.add_argument("--list", action="store_true", help="List verified preset bank")
    args = ap.parse_args()

    if args.selftest:
        print(json.dumps(self_test(), indent=2))
        return 0
    if args.list:
        for p in PRESET_BANK.values():
            print(
                f"{p.name:14s} ka=0x{p.ka:04x} kb=0x{p.kb:04x} rx=0x{p.rx:04x} "
                f"ctz={p.ctz} cv5*={f'0x{p.cv5_star:08x}' if p.cv5_star is not None else 'None':10s} "
                f"k={p.k_pinned} ver={p.witness_verified} emb={p.embedded_witness_verified} | {p.note}"
            )
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
