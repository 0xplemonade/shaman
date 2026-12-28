#!/usr/bin/env python3
"""SHA-256 R=42..45 Zero-Ordinal 2-Bit-Partner & Fiber-Pruning Toolkit.

Pure Python 3 standard-library toolkit (no external dependencies; optional C
helper compilation is intentionally disabled by default).

Capabilities:
  1. Exact GF(2)-linear + carry-automaton differential fiber counter and
     disjoint affine-coset enumerator for SHA-256 message-schedule maps
     sigma_0 and sigma_1:
         ds_k(x, d) = (s_k((x + d) mod 2^w) - s_k(x)) mod 2^w == t.
     Uses exact bit-width-deduplicated carry constraints (O(w) carry DP +
     bidirectional unit propagation over (z, u) with z = x ^ (x + d) and
     u = s_k(z), followed by exact GF(2) linear rank counting on x).
  2. Zero-ordinal target generation T = -(img[a] + img[b]) mod 2^32, signed
     1-bit shifts t = +-2^k, and exhaustive signed-weight-1 and signed-weight-2
     dW_7 partner discovery for ds0(W_7, dW_7) == t7 (including carry-ripple
     partners missed by pure s0^-1(t7) lookup).
     Credits Jeremy Benisek (@Jbenisek, HashSmash 3fc7350c) for the
     05FE + 0x0137be70 + t7=0x02088100 (4x 2-bit dW_7) discovery.
  3. Clean-room GF(2) affine-hull fiber pruner (extracting fixed bits and a
     complete independent basis of linear parity equations) and cache-friendly
     bucketed (W_16, W_17) bit-by-bit pinning helpers, conceptually following
     arXiv:2612.35824 and ePrint 2026/3595.
  4. Verified built-in presets:
       - R4106_v6 (verified F_6 pair: dW_front=0x81544080, t6=0xdf37ef5e,
         |F_6|=18,112, with t7=+2^8 => dW_m3=0x7eabbe80, dW_m4=0x20c810a2).
       - R42_05FE_0137 (verified full dW_m1..dW_m7 vector, t7=0x02088100,
         dW_front=0x7d2bb980, |F_6|=38,912, 4 core 2-bit dW_7 partners
         summing to 272,696,576, and F_14 2x256 RHS witness).
     Only verified constants are included as built-in presets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import random
import sys
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

M32 = 0xFFFFFFFF
S0_SHIFTS = (7, 18, 3)   # (rotr1, rotr2, shr)
S1_SHIFTS = (17, 19, 10)  # (rotr1, rotr2, shr)


def rotr(x: int, n: int, width: int = 32) -> int:
    """Right-rotate a ``width``-bit unsigned integer by ``n`` bits."""
    mask = (1 << width) - 1
    x &= mask
    n %= width
    if n == 0:
        return x
    return ((x >> n) | (x << (width - n))) & mask


def sigma_eval(x: int, shifts: Tuple[int, int, int], width: int = 32) -> int:
    """Evaluate generalized SHA-256 sigma(x) = ROTR(r1) ^ ROTR(r2) ^ (x >> sh)."""
    r1, r2, sh = shifts
    mask = (1 << width) - 1
    x &= mask
    return (rotr(x, r1, width) ^ rotr(x, r2, width) ^ (x >> sh)) & mask


def s0(x: int) -> int:
    """Standard 32-bit SHA-256 sigma_0."""
    return sigma_eval(x, S0_SHIFTS, 32)


def s1(x: int) -> int:
    """Standard 32-bit SHA-256 sigma_1."""
    return sigma_eval(x, S1_SHIFTS, 32)


def ds0(x: int, d: int) -> int:
    """Modular sigma_0 differential: (s0((x + d) mod 2^32) - s0(x)) mod 2^32."""
    return (s0((x + d) & M32) - s0(x)) & M32


def ds1(x: int, d: int) -> int:
    """Modular sigma_1 differential: (s1((x + d) mod 2^32) - s1(x)) mod 2^32."""
    return (s1((x + d) & M32) - s1(x)) & M32


def sigma_diff(x: int, d: int, shifts: Tuple[int, int, int], width: int = 32) -> int:
    """Generalized ``width``-bit modular differential for a sigma map."""
    mask = (1 << width) - 1
    return (sigma_eval((x + d) & mask, shifts, width) - sigma_eval(x, shifts, width)) & mask


@dataclass(frozen=True)
class LinearMapSpec:
    """Precomputed GF(2) representation of a ``width``-bit sigma map."""

    width: int
    mask: int
    msb_drop_mask: int
    shifts: Tuple[int, int, int]
    u_to_z: Tuple[Tuple[int, ...], ...]
    z_to_u: Tuple[Tuple[int, ...], ...]
    rows: Tuple[int, ...]
    cols: Tuple[int, ...]
    inv_rows: Optional[Tuple[int, ...]]
    inv_cols: Optional[Tuple[int, ...]]


def _invert_gf2_square(rows: Sequence[int], width: int) -> Optional[Tuple[int, ...]]:
    """Invert a ``width x width`` GF(2) matrix given by row bitmasks."""
    mask = (1 << width) - 1
    aug = [(rows[i] << width) | (1 << i) for i in range(width)]
    for col in range(width):
        piv = -1
        piv_bit = 1 << (width + col)
        for r in range(col, width):
            if aug[r] & piv_bit:
                piv = r
                break
        if piv == -1:
            return None
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        piv_row = aug[col]
        for r in range(width):
            if r != col and (aug[r] & piv_bit):
                aug[r] ^= piv_row
    return tuple(row & mask for row in aug)


def build_linear_map_spec(
    shifts: Tuple[int, int, int],
    width: int = 32,
) -> LinearMapSpec:
    """Build exact GF(2) constraint tables for ``ROTR(r1) ^ ROTR(r2) ^ (x >> sh)``."""
    if width < 1 or width > 32:
        raise ValueError(f"width must be in 1..32, got {width}")
    r1, r2, sh = shifts
    r1 %= width
    r2 %= width
    mask = (1 << width) - 1
    u_to_z_list: List[Tuple[int, ...]] = []
    z_to_u_sets: List[List[int]] = [[] for _ in range(width)]
    rows_list: List[int] = []
    for i in range(width):
        parity: Dict[int, int] = {}
        for j in ((i + r1) % width, (i + r2) % width):
            parity[j] = parity.get(j, 0) ^ 1
        if 0 <= sh < width and i + sh < width:
            j = i + sh
            parity[j] = parity.get(j, 0) ^ 1
        zs = tuple(sorted(j for j, c in parity.items() if c & 1))
        u_to_z_list.append(zs)
        r = 0
        for j in zs:
            z_to_u_sets[j].append(i)
            r |= 1 << j
        rows_list.append(r)
    cols_list = [0] * width
    for j in range(width):
        c = 0
        for i in range(width):
            if (rows_list[i] >> j) & 1:
                c |= 1 << i
        cols_list[j] = c
    inv_rows = _invert_gf2_square(rows_list, width)
    inv_cols: Optional[Tuple[int, ...]] = None
    if inv_rows is not None:
        ic = [0] * width
        for j in range(width):
            c = 0
            for i in range(width):
                if (inv_rows[i] >> j) & 1:
                    c |= 1 << i
            ic[j] = c
        inv_cols = tuple(ic)
    return LinearMapSpec(
        width=width,
        mask=mask,
        msb_drop_mask=(1 << (width - 1)) - 1,
        shifts=(r1, r2, sh),
        u_to_z=tuple(u_to_z_list),
        z_to_u=tuple(tuple(us) for us in z_to_u_sets),
        rows=tuple(rows_list),
        cols=tuple(cols_list),
        inv_rows=inv_rows,
        inv_cols=inv_cols,
    )


_SPEC_CACHE: Dict[Tuple[Tuple[int, int, int], int], LinearMapSpec] = {}
S0_SPEC = build_linear_map_spec(S0_SHIFTS, 32)
S1_SPEC = build_linear_map_spec(S1_SHIFTS, 32)
_SPEC_CACHE[(S0_SHIFTS, 32)] = S0_SPEC
_SPEC_CACHE[(S1_SHIFTS, 32)] = S1_SPEC


def get_linear_map_spec(kind: str = "s0", width: int = 32) -> LinearMapSpec:
    """Fetch (and cache) the linear map spec for ``kind`` in ``{'s0', 's1'}``."""
    if kind == "s0":
        shifts = S0_SHIFTS
    elif kind == "s1":
        shifts = S1_SHIFTS
    else:
        raise ValueError(f"unknown sigma kind: {kind!r}")
    key = (shifts, width)
    spec = _SPEC_CACHE.get(key)
    if spec is None:
        spec = build_linear_map_spec(shifts, width)
        _SPEC_CACHE[key] = spec
    return spec


def _apply_matrix(rows: Sequence[int], v: int) -> int:
    out = 0
    for i, r in enumerate(rows):
        if (r & v).bit_count() & 1:
            out |= 1 << i
    return out


def s0_inv(y: int) -> int:
    """Exact GF(2) inverse of 32-bit SHA-256 sigma_0."""
    assert S0_SPEC.inv_rows is not None
    return _apply_matrix(S0_SPEC.inv_rows, y & M32)


def s1_inv(y: int) -> int:
    """Exact GF(2) inverse of 32-bit SHA-256 sigma_1."""
    assert S1_SPEC.inv_rows is not None
    return _apply_matrix(S1_SPEC.inv_rows, y & M32)


def count_carry_paths(d: int, width: int = 32) -> int:
    """Exact O(width) DP counting distinct XOR-diffs z = x ^ ((x + d) mod 2^w).

    Bit ``width - 1`` is deduplicated because the carry out of the MSB is
    discarded modulo ``2^width``.
    """
    if width < 1:
        raise ValueError("width must be >= 1")
    dp0, dp1 = 1, 0
    for i in range(width - 1):
        di = (d >> i) & 1
        if di == 0:
            dp0, dp1 = dp0 + dp1, dp1
        else:
            dp0, dp1 = dp0, dp0 + dp1
    return dp0 + dp1


def _solve_linear_coset(
    spec: LinearMapSpec,
    d: int,
    t: int,
    z: int,
    u: int,
    need_basis: bool,
) -> Optional[Tuple[int, int, Tuple[int, ...]]]:
    """Solve the exact GF(2) system on x for a fixed valid (z, u) leaf.

    Returns ``None`` if inconsistent, else ``(log2_count, base, basis_tuple)``.
    When ``need_basis`` is False, ``base`` is 0 and ``basis_tuple`` is empty.
    """
    mask = spec.mask
    drop = spec.msb_drop_mask
    fx_m = z & drop
    fx_v = ((z ^ d) >> 1) & fx_m
    free_m = mask ^ fx_m
    fy_m = u & drop
    fy_v = ((u ^ t) >> 1) & fy_m
    rows = spec.rows

    pivots: Dict[int, Tuple[int, int]] = {}
    mm = fy_m
    while mm:
        lsb = mm & -mm
        i = lsb.bit_length() - 1
        mm ^= lsb
        row = rows[i]
        m = row & free_m
        r = ((fy_v >> i) & 1) ^ ((row & fx_v).bit_count() & 1)
        while m:
            pl = m & -m
            p = pivots.get(pl)
            if p is None:
                pivots[pl] = (m, r)
                break
            m ^= p[0]
            r ^= p[1]
        else:
            if r:
                return None

    dim = free_m.bit_count() - len(pivots)
    if not need_basis:
        return (dim, 0, ())

    # Back-substitute into RREF to extract one exact base vector and basis.
    piv_cols = sorted(pivots.keys(), reverse=True)
    rref: Dict[int, Tuple[int, int]] = dict(pivots)
    for idx, pl in enumerate(piv_cols):
        pm, pr = rref[pl]
        for pl2 in piv_cols[idx + 1:]:
            pm2, pr2 = rref[pl2]
            if pm2 & pl:
                rref[pl2] = (pm2 ^ pm, pr2 ^ pr)

    piv_mask = 0
    base = fx_v
    for pl, (_, pr) in rref.items():
        piv_mask |= pl
        if pr:
            base |= pl

    free_vars_m = free_m ^ piv_mask
    basis: List[int] = []
    fv = free_vars_m
    while fv:
        fbit = fv & -fv
        fv ^= fbit
        vec = fbit
        for pl, (pm, _) in rref.items():
            if pm & fbit:
                vec |= pl
        basis.append(vec)
    return (dim, base, tuple(basis))


def _iter_zu_leaves(spec: LinearMapSpec, d: int, t: int) -> Iterator[Tuple[int, int]]:
    """Yield every valid ``(z, u = L(z))`` satisfying the exact carry automata.

    Uses bidirectional unit propagation across:
      - ``A_d``: ``z_0 = d_0``; ``z_i = 0 => z_{i+1} = (d_{i+1} ^ d_i)``
      - ``A_t``: ``u_0 = t_0``; ``u_i = 0 => u_{i+1} = (t_{i+1} ^ t_i)``
      - GF(2) map equations: ``u_i = XOR_{j in u_to_z[i]} z_j``
    """
    mask = spec.mask
    w = spec.width
    last = w - 1
    d &= mask
    t &= mask
    if d == 0:
        if t == 0:
            yield (0, 0)
        return
    if t == 0 and spec.inv_rows is not None:
        return

    dd = (d ^ (d << 1)) & mask
    dt = (t ^ (t << 1)) & mask
    dd_bits = tuple((dd >> i) & 1 for i in range(w))
    dt_bits = tuple((dt >> i) & 1 for i in range(w))
    u2z = spec.u_to_z
    z2u = spec.z_to_u

    def propagate(
        zv: int, zm: int, uv: int, um: int, zq: List[int], uq: List[int]
    ) -> Optional[Tuple[int, int, int, int]]:
        while zq or uq:
            while zq:
                i = zq.pop()
                vi = (zv >> i) & 1
                if i < last and vi == 0:
                    j = i + 1
                    b = 1 << j
                    req = dd_bits[j]
                    if zm & b:
                        if ((zv >> j) & 1) != req:
                            return None
                    else:
                        zm |= b
                        if req:
                            zv |= b
                        zq.append(j)
                if i > 0 and vi != dd_bits[i]:
                    j = i - 1
                    b = 1 << j
                    if zm & b:
                        if not (zv & b):
                            return None
                    else:
                        zm |= b
                        zv |= b
                        zq.append(j)
                for ui in z2u[i]:
                    ubit = 1 << ui
                    unk = -1
                    acc = 0
                    cnt = 0
                    for zj in u2z[ui]:
                        b = 1 << zj
                        if zm & b:
                            acc ^= (zv >> zj) & 1
                        else:
                            unk = zj
                            cnt += 1
                    if um & ubit:
                        acc ^= (uv >> ui) & 1
                        if cnt == 0:
                            if acc:
                                return None
                        elif cnt == 1:
                            b = 1 << unk
                            zm |= b
                            if acc:
                                zv |= b
                            zq.append(unk)
                    elif cnt == 0:
                        um |= ubit
                        if acc:
                            uv |= ubit
                        uq.append(ui)
            while uq:
                i = uq.pop()
                vi = (uv >> i) & 1
                if i < last and vi == 0:
                    j = i + 1
                    b = 1 << j
                    req = dt_bits[j]
                    if um & b:
                        if ((uv >> j) & 1) != req:
                            return None
                    else:
                        um |= b
                        if req:
                            uv |= b
                        uq.append(j)
                if i > 0 and vi != dt_bits[i]:
                    j = i - 1
                    b = 1 << j
                    if um & b:
                        if not (uv & b):
                            return None
                    else:
                        um |= b
                        uv |= b
                        uq.append(j)
                unk = -1
                acc = vi
                cnt = 0
                for zj in u2z[i]:
                    b = 1 << zj
                    if zm & b:
                        acc ^= (zv >> zj) & 1
                    else:
                        unk = zj
                        cnt += 1
                if cnt == 0:
                    if acc:
                        return None
                elif cnt == 1:
                    b = 1 << unk
                    zm |= b
                    if acc:
                        zv |= b
                    zq.append(unk)
        return (zv, zm, uv, um)

    init = propagate(d & 1, 1, t & 1, 1, [0], [0])
    if init is None:
        return

    stack = [init]
    while stack:
        zv, zm, uv, um = stack.pop()
        if zm == mask:
            if um == mask:
                yield (zv, uv)
            continue
        rem = mask ^ zm
        pick_i = (rem & -rem).bit_length() - 1
        bit = 1 << pick_i
        # Branch 0 first (stack pops 1 first; both are exact and disjoint).
        r0 = propagate(zv, zm | bit, uv, um, [pick_i], [])
        if r0 is not None:
            stack.append(r0)
        r1 = propagate(zv | bit, zm | bit, uv, um, [pick_i], [])
        if r1 is not None:
            stack.append(r1)


def count_ds_exact(
    d: int,
    t: int,
    kind: str = "s0",
    width: int = 32,
    spec: Optional[LinearMapSpec] = None,
) -> int:
    """Exact cardinality ``|{x in Z_{2^w} : (s(x + d) - s(x)) mod 2^w == t}|``."""
    sp = spec if spec is not None else get_linear_map_spec(kind, width)
    total = 0
    for z, u in _iter_zu_leaves(sp, d, t):
        res = _solve_linear_coset(sp, d & sp.mask, t & sp.mask, z, u, need_basis=False)
        if res is not None:
            total += 1 << res[0]
    return total


def count_ds0_exact(d: int, t: int, width: int = 32) -> int:
    """Exact cardinality of the sigma_0 differential fiber ``ds0(x, d) == t``."""
    return count_ds_exact(d, t, kind="s0", width=width)


def count_ds1_exact(d: int, t: int, width: int = 32) -> int:
    """Exact cardinality of the sigma_1 differential fiber ``ds1(x, d) == t``."""
    return count_ds_exact(d, t, kind="s1", width=width)


@dataclass(frozen=True)
class AffineCoset:
    """One disjoint GF(2) affine coset inside a differential fiber."""

    base: int
    basis: Tuple[int, ...]
    z: int
    u: int

    @property
    def dim(self) -> int:
        return len(self.basis)

    @property
    def size(self) -> int:
        return 1 << len(self.basis)

    def iter_elements(self, limit: Optional[int] = None) -> Iterator[int]:
        """Enumerate elements of this affine coset in Gray/binary order."""
        total = 1 << len(self.basis)
        cap = total if limit is None else min(total, limit)
        cur = self.base
        if cap <= 0:
            return
        yield cur
        for idx in range(1, cap):
            # Flip bit corresponding to trailing zeros of idx (Gray code).
            bit_idx = (idx & -idx).bit_length() - 1
            cur ^= self.basis[bit_idx]
            yield cur


def iter_ds_cosets(
    d: int,
    t: int,
    kind: str = "s0",
    width: int = 32,
    spec: Optional[LinearMapSpec] = None,
) -> Iterator[AffineCoset]:
    """Yield pairwise-disjoint GF(2) affine cosets partitioning the entire fiber."""
    sp = spec if spec is not None else get_linear_map_spec(kind, width)
    dm = d & sp.mask
    tm = t & sp.mask
    for z, u in _iter_zu_leaves(sp, dm, tm):
        res = _solve_linear_coset(sp, dm, tm, z, u, need_basis=True)
        if res is not None:
            _, base, basis = res
            yield AffineCoset(base=base, basis=basis, z=z, u=u)


def extract_ds_fiber(
    d: int,
    t: int,
    kind: str = "s0",
    width: int = 32,
    limit: Optional[int] = None,
) -> List[int]:
    """Extract concrete elements from the exact differential fiber."""
    out: List[int] = []
    if limit is not None and limit <= 0:
        return out
    for coset in iter_ds_cosets(d, t, kind=kind, width=width):
        rem = None if limit is None else limit - len(out)
        for x in coset.iter_elements(limit=rem):
            out.append(x)
            if limit is not None and len(out) >= limit:
                return out
    return out


# ---------------------------------------------------------------------------
# Zero-ordinal T = -(img[a] + img[b]), signed 1-bit shifts & 2-bit dW_7
# ---------------------------------------------------------------------------

def img_s0_msb() -> Tuple[int, ...]:
    """All 8 signed modular images of ``dW = 0x80000000`` under ``sigma_0``.

    Bit positions are ``28`` (SHR 3), ``24`` (ROTR 7), and ``13`` (ROTR 18).
    """
    vals = {
        (sa * (1 << 28) + sb * (1 << 24) + sc * (1 << 13)) & M32
        for sa in (-1, 1)
        for sb in (-1, 1)
        for sc in (-1, 1)
    }
    return tuple(sorted(vals))


def img_s1_msb() -> Tuple[int, ...]:
    """All 8 signed modular images of ``dW = 0x80000000`` under ``sigma_1``.

    Bit positions are ``21`` (SHR 10), ``14`` (ROTR 17), and ``12`` (ROTR 19).
    """
    vals = {
        (sa * (1 << 21) + sb * (1 << 14) + sc * (1 << 12)) & M32
        for sa in (-1, 1)
        for sb in (-1, 1)
        for sc in (-1, 1)
    }
    return tuple(sorted(vals))


def zero_ordinal_targets_T() -> Tuple[int, ...]:
    """All 26 unique nonzero targets ``T = -(img_s1[a] + img_s1[b]) mod 2^32``."""
    imgs = img_s1_msb()
    ts = {(-(a + b)) & M32 for a in imgs for b in imgs}
    ts.discard(0)
    return tuple(sorted(ts))


def signed_weight1_shifts() -> Tuple[int, ...]:
    """All 63 distinct nonzero signed 1-bit shifts ``+-2^k mod 2^32``."""
    vals = {(sgn * (1 << k)) & M32 for k in range(32) for sgn in (1, -1)}
    return tuple(sorted(vals))


def signed_weight2_deltas() -> Tuple[int, ...]:
    """All 1,800 distinct pure signed-weight-2 deltas ``+-2^i +- 2^j mod 2^32``."""
    w1 = set(signed_weight1_shifts())
    w2 = set()
    for i in range(32):
        for j in range(i + 1, 32):
            for si in (1, -1):
                for sj in (1, -1):
                    v = (si * (1 << i) + sj * (1 << j)) & M32
                    if v != 0 and v not in w1:
                        w2.add(v)
    return tuple(sorted(w2))


def min_naf_terms(val: int) -> Tuple[Tuple[int, int], ...]:
    """Canonical Non-Adjacent Form (NAF) terms ``((bit_pos, sign), ...)``."""
    x = val & M32
    # Interpret in symmetric signed range (-2^31, 2^31] for shortest mod-2^32 NAF.
    if x > (1 << 31):
        x -= 1 << 32
    terms: List[Tuple[int, int]] = []
    pos = 0
    while x != 0:
        if x & 1:
            di = 2 - (x & 3)  # +1 or -1
            terms.append((pos, di))
            x -= di
        x >>= 1
        pos += 1
    return tuple(terms)


def format_naf(val: int) -> str:
    """Format a 32-bit delta in compact signed-power-of-two notation."""
    if (val & M32) == 0:
        return "0"
    parts = [f"{'+' if s > 0 else '-'}2^{p}" for p, s in sorted(min_naf_terms(val), reverse=True)]
    return "".join(parts).lstrip("+")


def _signed_variants_of_mask(mask: int) -> List[int]:
    """Generate all modular signed combinations ``sum_{p in mask} +-2^p mod 2^32``."""
    bits = [p for p in range(32) if (mask >> p) & 1]
    out = {0}
    for p in bits:
        step = 1 << p
        out = {((v + step) & M32) for v in out} | {((v - step) & M32) for v in out}
    return sorted(out)


def candidate_t7_from_low_weight_z(
    max_z_weight: int = 2,
    max_u_popcount: int = 4,
    include_zero: bool = True,
    include_signed_w1_t: bool = True,
) -> List[Tuple[int, str]]:
    """Build candidate ``t7`` targets covering p=7, signed 1-bit, and 2-bit dW_7.

    Returns deduplicated ``(t7, source_tag)`` entries sorted cleanly with
    ``t7 == 0`` first, then signed 1-bit shifts, then low-support ``s0(z)``
    targets (which includes ``0x02088100 = s0(0x00400800)``).
    """
    seen: Dict[int, str] = {}
    if include_zero:
        seen[0] = "p7_zero"
    if include_signed_w1_t:
        for t in signed_weight1_shifts():
            seen.setdefault(t, "signed_1bit_t7")
    if max_z_weight >= 1:
        for i in range(32):
            z = 1 << i
            u = s0(z)
            if u.bit_count() <= max_u_popcount:
                for t in _signed_variants_of_mask(u):
                    if t != 0:
                        seen.setdefault(t, "s0_w1_z")
    if max_z_weight >= 2:
        for i in range(32):
            bi = 1 << i
            for j in range(i + 1, 32):
                z = bi | (1 << j)
                u = s0(z)
                if u.bit_count() <= max_u_popcount:
                    for t in _signed_variants_of_mask(u):
                        if t != 0:
                            seen.setdefault(t, "s0_w2_z")
    order = {"p7_zero": 0, "signed_1bit_t7": 1, "s0_w1_z": 2, "s0_w2_z": 3}
    return sorted(seen.items(), key=lambda kv: (order.get(kv[1], 9), kv[0]))


@dataclass(frozen=True)
class PartnerHit:
    """One signed low-weight ``dW_7`` partner matching ``ds0(W_7, dW_7) == t7``."""

    dw7: int
    count: int
    signed_weight: int
    naf: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "dw7": f"0x{self.dw7:08x}",
            "count": self.count,
            "signed_weight": self.signed_weight,
            "naf": self.naf,
        }


def enumerate_dw7_partners(
    t7: int,
    max_weight: int = 2,
    include_zero: bool = True,
) -> List[PartnerHit]:
    """Enumerate ALL signed-weight-<=``max_weight`` ``dW_7`` matching ``t7``.

    Checks the exact differential fiber counter ``count_ds0_exact(dW_7, t7)``
    across every distinct candidate delta (capturing carry-ripple partners as
    well as direct ``s0^-1(t7)`` sign partners).
    """
    t7 &= M32
    hits: List[PartnerHit] = []
    if t7 == 0:
        if include_zero:
            hits.append(PartnerHit(dw7=0, count=1 << 32, signed_weight=0, naf="0"))
        return hits

    if max_weight >= 1:
        for d in signed_weight1_shifts():
            c = count_ds_exact(d, t7, spec=S0_SPEC)
            if c > 0:
                hits.append(PartnerHit(dw7=d, count=c, signed_weight=1, naf=format_naf(d)))
    if max_weight >= 2:
        for d in signed_weight2_deltas():
            c = count_ds_exact(d, t7, spec=S0_SPEC)
            if c > 0:
                hits.append(PartnerHit(dw7=d, count=c, signed_weight=2, naf=format_naf(d)))
    if max_weight > 2:
        raise ValueError("exhaustive enumeration supports max_weight <= 2")

    hits.sort(key=lambda h: (-h.count, h.signed_weight, h.dw7))
    return hits


def _quick_f7_estimate_from_inverse(t7: int) -> Tuple[int, int]:
    """Fast lower-bound / prefilter using direct ``s0^-1(supp(t7))`` weight."""
    t7 &= M32
    if t7 == 0:
        return (0, 1 << 32)
    z = s0_inv(t7)
    # Fast exact check on direct signed variants only if popcount(z) <= 2.
    wt = z.bit_count()
    if wt > 2:
        return (wt, 0)
    tot = 0
    for d in _signed_variants_of_mask(z):
        tot += count_ds_exact(d, t7, spec=S0_SPEC)
    return (wt, tot)


def compute_f14_buckets(dw_m4: int, dw_m5: Optional[int]) -> Dict[str, object]:
    """Compute exact ``F_14`` RHS buckets ``ds0(W_14, dw_m4) == -(dw_m5 + img_s1)``.

    If ``dw_m5`` is None, evaluates all 26 unique nonzero zero-ordinal targets
    ``T = -(img_s1[a] + img_s1[b])`` directly.
    """
    dw_m4 &= M32
    rhs_hits: List[Dict[str, object]] = []
    total = 0
    if dw_m5 is not None:
        m5 = dw_m5 & M32
        targets = sorted({(-(m5 + im)) & M32 for im in img_s1_msb()} - {0})
    else:
        targets = list(zero_ordinal_targets_T())
    for rhs in targets:
        c = count_ds_exact(dw_m4, rhs, spec=S0_SPEC)
        if c > 0:
            total += c
            rhs_hits.append({"rhs": f"0x{rhs:08x}", "count": c})
    return {
        "mode": "fixed_dw_m5" if dw_m5 is not None else "all_26_T",
        "num_rhs_hits": len(rhs_hits),
        "total_f14": total,
        "buckets": rhs_hits,
    }


def _log2_safe(x: int) -> float:
    return math.log2(x) if x > 0 else float("-inf")


def analyze_schedule_diffs(
    dw_m3: int,
    dw_m4: int,
    dw_m1: Optional[int] = None,
    dw_m2: Optional[int] = None,
    dw_m5: Optional[int] = None,
    dw_m6: Optional[int] = None,
    dw_m7: Optional[int] = None,
    t7: Optional[int] = None,
    dw_front: Optional[int] = None,
    max_z_weight: int = 2,
    max_u_popcount: int = 4,
) -> Dict[str, object]:
    """Analyze a ``(dW_m1..dW_m7)`` schedule tuple and enumerate ``dW_7`` partners.

    If ``t7`` is provided (or inferred from ``dw_front``), evaluates exact
    ``|F_6|``, exhaustive weight<=2 ``dW_7`` partners, ``SUM(|F_7|)``,
    ``|F_14|``, and auxiliary ``|F_15|..|F_17|`` counts. If neither ``t7`` nor
    ``dw_front`` is provided, derives and ranks candidate ``t7`` values covering
    ``p=7`` (``dW_7 = 0``), signed 1-bit shifts ``+-2^k``, and low-support
    ``s0(z)`` 2-bit ``dW_7`` candidates.
    """
    m3 = dw_m3 & M32
    m4 = dw_m4 & M32
    t6 = (-m4) & M32

    if t7 is not None:
        t7_val = t7 & M32
        front_val = (-(m3 + t7_val)) & M32 if dw_front is None else (dw_front & M32)
        if ((front_val + m3 + t7_val) & M32) != 0:
            raise ValueError(
                f"inconsistent (dw_front=0x{front_val:08x}, dw_m3=0x{m3:08x}, t7=0x{t7_val:08x})"
            )
        f6 = count_ds_exact(front_val, t6, spec=S0_SPEC)
        partners = enumerate_dw7_partners(t7_val, max_weight=2, include_zero=True)
        sum_f7 = sum(p.count for p in partners)
        derived_candidates = [
            {
                "t7": f"0x{t7_val:08x}",
                "dw_front": f"0x{front_val:08x}",
                "source": "explicit",
                "f6": f6,
                "sum_f7": sum_f7,
                "n_partners": len(partners),
                "score_log2": round(_log2_safe(f6) + _log2_safe(sum_f7), 6) if f6 > 0 and sum_f7 > 0 else None,
            }
        ]
    elif dw_front is not None:
        front_val = dw_front & M32
        t7_val = (-(front_val + m3)) & M32
        f6 = count_ds_exact(front_val, t6, spec=S0_SPEC)
        partners = enumerate_dw7_partners(t7_val, max_weight=2, include_zero=True)
        sum_f7 = sum(p.count for p in partners)
        derived_candidates = [
            {
                "t7": f"0x{t7_val:08x}",
                "dw_front": f"0x{front_val:08x}",
                "source": "from_dw_front",
                "f6": f6,
                "sum_f7": sum_f7,
                "n_partners": len(partners),
                "score_log2": round(_log2_safe(f6) + _log2_safe(sum_f7), 6) if f6 > 0 and sum_f7 > 0 else None,
            }
        ]
    else:
        cands: List[Dict[str, object]] = []
        for cand_t7, src in candidate_t7_from_low_weight_z(
            max_z_weight=max_z_weight,
            max_u_popcount=max_u_popcount,
            include_zero=True,
            include_signed_w1_t=True,
        ):
            cand_front = (-(m3 + cand_t7)) & M32
            cf6 = count_ds_exact(cand_front, t6, spec=S0_SPEC)
            if cf6 == 0:
                continue
            if cand_t7 == 0:
                c_sum_f7 = 1 << 32
                n_p = 1
            else:
                _, est = _quick_f7_estimate_from_inverse(cand_t7)
                if est > 0:
                    c_sum_f7 = est
                    n_p = -1  # exact full scan deferred for top hit
                else:
                    continue
            cands.append(
                {
                    "t7": f"0x{cand_t7:08x}",
                    "dw_front": f"0x{cand_front:08x}",
                    "source": src,
                    "f6": cf6,
                    "sum_f7": c_sum_f7,
                    "n_partners": n_p,
                    "score_log2": round(_log2_safe(cf6) + _log2_safe(c_sum_f7), 6),
                    "_t7_int": cand_t7,
                }
            )
        cands.sort(key=lambda r: (-float(r["score_log2"]), -int(r["f6"])))
        top_non_zero = next((r for r in cands if int(r["_t7_int"]) != 0), None)
        best = top_non_zero if top_non_zero is not None else (cands[0] if cands else None)
        for r in cands:
            r.pop("_t7_int", None)
        derived_candidates = cands[:20]
        if best is None:
            t7_val = 0
            front_val = (-m3) & M32
            f6 = 0
            partners = []
            sum_f7 = 0
        else:
            t7_val = int(best["t7"], 16)
            front_val = int(best["dw_front"], 16)
            f6 = int(best["f6"])
            partners = enumerate_dw7_partners(t7_val, max_weight=2, include_zero=True)
            sum_f7 = sum(p.count for p in partners)

    f14_info = compute_f14_buckets(m4, dw_m5)
    aux_counts: Dict[str, Optional[int]] = {
        "f15": count_ds_exact(m3, t6, spec=S0_SPEC),
        "f16": count_ds_exact(dw_m2 & M32, (-m3) & M32, spec=S0_SPEC) if dw_m2 is not None else None,
        "f17": count_ds_exact(dw_m1 & M32, (-(dw_m2 & M32)) & M32, spec=S0_SPEC)
        if (dw_m1 is not None and dw_m2 is not None)
        else None,
    }
    return {
        "inputs": {
            "dw_m1": f"0x{dw_m1 & M32:08x}" if dw_m1 is not None else None,
            "dw_m2": f"0x{dw_m2 & M32:08x}" if dw_m2 is not None else None,
            "dw_m3": f"0x{m3:08x}",
            "dw_m4": f"0x{m4:08x}",
            "dw_m5": f"0x{dw_m5 & M32:08x}" if dw_m5 is not None else None,
            "dw_m6": f"0x{dw_m6 & M32:08x}" if dw_m6 is not None else None,
            "dw_m7": f"0x{dw_m7 & M32:08x}" if dw_m7 is not None else None,
        },
        "derived": {
            "t6": f"0x{t6:08x}",
            "t7": f"0x{t7_val:08x}",
            "dw_front": f"0x{front_val:08x}",
            "f6": f6,
            "sum_f7": sum_f7,
            "num_dw7_partners": len(partners),
            "log2_f6": round(_log2_safe(f6), 6) if f6 > 0 else None,
            "log2_sum_f7": round(_log2_safe(sum_f7), 6) if sum_f7 > 0 else None,
            "score_log2": round(_log2_safe(f6) + _log2_safe(sum_f7), 6) if f6 > 0 and sum_f7 > 0 else None,
        },
        "dw7_partners": [p.to_dict() for p in partners],
        "f14": f14_info,
        "aux": aux_counts,
        "top_t7_candidates": derived_candidates,
    }


def _default_dw_m2_cousins(seed_dw_m2: int = 0x05FE0000) -> List[int]:
    """Generate 05FE-family signed cousins + single-bit shifts around seed."""
    seed = seed_dw_m2 & M32
    vals = {seed}
    # If seed shares the 3-term cancellation support {27, 25, 17}, emit all 8 sign flips.
    if seed in _signed_variants_of_mask((1 << 27) | (1 << 25) | (1 << 17)):
        vals.update(_signed_variants_of_mask((1 << 27) | (1 << 25) | (1 << 17)))
    # Also include +-1-bit-shifted rotations of the seed's NAF terms for nearby sweeps.
    terms = min_naf_terms(seed)
    if len(terms) <= 4:
        for idx, (pos, sgn) in enumerate(terms):
            base = sum(s * (1 << p) for k, (p, s) in enumerate(terms) if k != idx)
            for np in (pos - 1, pos + 1):
                if 0 <= np < 32:
                    vals.add((base + sgn * (1 << np)) & M32)
    return sorted(vals)


def _derive_dw_m3_m4_cousins(
    dw_m2: int,
    base_dw_m3: Optional[int],
    base_dw_m4: Optional[int],
    max_pairs: int = 24,
) -> List[Tuple[int, int, str]]:
    """Derive nearby ``(dW_m3, dW_m4)`` pairs consistent with ``ds0(W_16, dW_m2) = -dW_m3``."""
    pairs: List[Tuple[int, int, str]] = []
    seen = set()
    if base_dw_m3 is not None and base_dw_m4 is not None:
        m3 = base_dw_m3 & M32
        m4 = base_dw_m4 & M32
        pairs.append((m3, m4, "seed"))
        seen.add((m3, m4))
        # Nearby dW_m4 signed-shift tweaks keeping ds0(W_14, dW_m4) active on T targets.
        for bit in (12, 13, 14, 15, 16, 20, 21, 22):
            for sgn in (1, -1):
                cand_m4 = (m4 + sgn * (1 << bit)) & M32
                if (m3, cand_m4) not in seen and count_ds_exact(m3, (-cand_m4) & M32, spec=S0_SPEC) > 0:
                    seen.add((m3, cand_m4))
                    pairs.append((m3, cand_m4, f"dm4_{'+' if sgn > 0 else '-'}2^{bit}"))
                    if len(pairs) >= max_pairs:
                        return pairs
    # Also probe zero-carry signed images of dw_m2's NAF support under s0.
    dm2 = dw_m2 & M32
    supp_m2 = 0
    for pos, _ in min_naf_terms(dm2):
        supp_m2 |= 1 << pos
    u16 = s0(supp_m2)
    if u16.bit_count() <= 6:
        for neg_m3 in _signed_variants_of_mask(u16)[:6]:
            cand_m3 = (-neg_m3) & M32
            if count_ds_exact(dm2, neg_m3, spec=S0_SPEC) == 0:
                continue
            if base_dw_m4 is not None:
                m4 = base_dw_m4 & M32
                if (cand_m3, m4) not in seen and count_ds_exact(cand_m3, (-m4) & M32, spec=S0_SPEC) > 0:
                    seen.add((cand_m3, m4))
                    pairs.append((cand_m3, m4, "m2_s0_img"))
                    if len(pairs) >= max_pairs:
                        return pairs
    return pairs


def discover_cousins(
    dw_m2_seed: int = 0x05FE0000,
    dw_m3_seed: Optional[int] = 0x80CBC580,
    dw_m4_seed: Optional[int] = 0x0137BE70,
    dw_m5_seed: Optional[int] = 0xFFDFD000,
    include_p7_zero: bool = True,
    max_z_weight: int = 2,
    max_u_popcount: int = 4,
    top_k: int = 15,
    max_dw_m2: int = 9,
) -> List[Dict[str, object]]:
    """Sweep nearby ``dW_m2`` / ``dW_m4`` / ``t7`` candidates and rank by score.

    Ranking metric: ``log2(|F_6|) + log2(SUM(|F_7|))``. Includes ``dW_7 = 0``
    (``p = 7`` mode, ``SUM|F_7| = 2^32``), signed 1-bit shifts ``t7 = +-2^k``,
    and low-support 2-bit ``dW_7`` candidates.
    """
    t7_list = candidate_t7_from_low_weight_z(
        max_z_weight=max_z_weight,
        max_u_popcount=max_u_popcount,
        include_zero=include_p7_zero,
        include_signed_w1_t=True,
    )
    # Precompute fast direct-inverse F_7 weights once across all t7 candidates.
    t7_scored: List[Tuple[int, str, int]] = []
    for t7_val, src in t7_list:
        if t7_val == 0:
            t7_scored.append((0, src, 1 << 32))
        else:
            _, est = _quick_f7_estimate_from_inverse(t7_val)
            if est > 0:
                t7_scored.append((t7_val, src, est))

    # Build (dW_m2, dW_m3, dW_m4, origin) triples cleanly, seed dW_m2 first.
    triples: List[Tuple[int, int, int, str]] = []
    seen_t = set()
    seed_m2 = dw_m2_seed & M32
    raw_dm2 = _default_dw_m2_cousins(seed_m2)
    dm2_list = [seed_m2] + [v for v in raw_dm2 if v != seed_m2]
    dm2_list = dm2_list[:max_dw_m2]
    for dm2 in dm2_list:
        m3m4_list = _derive_dw_m3_m4_cousins(
            dm2,
            dw_m3_seed,
            dw_m4_seed,
            max_pairs=12 if dm2 == seed_m2 else 4,
        )
        for dm3, dm4, tag in m3m4_list:
            if count_ds_exact(dm2, (-dm3) & M32, spec=S0_SPEC) == 0:
                continue
            key = (dm2, dm3, dm4)
            if key not in seen_t:
                seen_t.add(key)
                triples.append((dm2, dm3, dm4, tag))

    results: List[Dict[str, object]] = []
    for dm2, dm3, dm4, tag in triples:
        t6 = (-dm4) & M32
        f15 = count_ds_exact(dm3, t6, spec=S0_SPEC)
        if f15 == 0:
            continue
        f14 = 0
        if dw_m5_seed is not None:
            for rhs in sorted({(-(dw_m5_seed + im)) & M32 for im in img_s1_msb()} - {0}):
                f14 += count_ds_exact(dm4, rhs, spec=S0_SPEC)
        for t7_val, src, f7_fast in t7_scored:
            front = (-(dm3 + t7_val)) & M32
            f6 = count_ds_exact(front, t6, spec=S0_SPEC)
            if f6 == 0:
                continue
            score = _log2_safe(f6) + _log2_safe(f7_fast)
            results.append(
                {
                    "mode": "p7_dw7_0" if t7_val == 0 else src,
                    "origin": tag,
                    "dw_m2": f"0x{dm2:08x}",
                    "dw_m3": f"0x{dm3:08x}",
                    "dw_m4": f"0x{dm4:08x}",
                    "t7": f"0x{t7_val:08x}",
                    "dw_front": f"0x{front:08x}",
                    "f6": f6,
                    "sum_f7_lower": f7_fast,
                    "f14": f14,
                    "f15": f15,
                    "score_log2": round(score, 6),
                }
            )
    results.sort(key=lambda r: (-float(r["score_log2"]), -int(r["f6"]), -int(r["f14"])))
    # Deduplicate identical (dw_m3, dw_m4, t7) rows that came from sibling dW_m2s.
    dedup: List[Dict[str, object]] = []
    seen_row = set()
    for r in results:
        key = (r["dw_m3"], r["dw_m4"], r["t7"])
        if key in seen_row:
            continue
        seen_row.add(key)
        dedup.append(r)
        if len(dedup) >= top_k:
            break
    return dedup


# ---------------------------------------------------------------------------
# GF(2) affine-hull fiber pruner & bucketed (W_16, W_17) pinning helper
# (Conceptually aligned with arXiv:2612.35824 and ePrint 2026/3595.)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AffineHull:
    """Exact GF(2) affine hull of a set of ``width``-bit integers."""

    width: int
    n_samples: int
    base: int
    basis: Tuple[int, ...]
    pivots: Tuple[int, ...]
    fixed_mask: int
    fixed_val: int
    parity_equations: Tuple[Tuple[int, int], ...]  # (mask, rhs)

    @property
    def dim(self) -> int:
        return len(self.basis)

    @property
    def size(self) -> int:
        return 1 << len(self.basis)

    @property
    def num_equations(self) -> int:
        return len(self.parity_equations)

    @property
    def non_trivial_equations(self) -> Tuple[Tuple[int, int], ...]:
        """Parity equations involving 2 or more bit positions."""
        return tuple((m, r) for m, r in self.parity_equations if m.bit_count() >= 2)

    @property
    def density(self) -> float:
        return self.n_samples / float(self.size)

    def contains(self, x: int) -> bool:
        """Return True iff ``x`` lies in this exact GF(2) affine hull."""
        xv = x & ((1 << self.width) - 1)
        if (xv & self.fixed_mask) != self.fixed_val:
            return False
        for m, rhs in self.parity_equations:
            if ((xv & m).bit_count() & 1) != rhs:
                return False
        return True

    def prune_candidates(self, candidates: Iterable[int]) -> List[int]:
        """Filter an iterable of integers to those belonging to this affine hull."""
        mask_all = (1 << self.width) - 1
        fm = self.fixed_mask
        fv = self.fixed_val
        nt_eqs = self.non_trivial_equations
        out: List[int] = []
        for x in candidates:
            xv = x & mask_all
            if (xv & fm) != fv:
                continue
            ok = True
            for m, rhs in nt_eqs:
                if ((xv & m).bit_count() & 1) != rhs:
                    ok = False
                    break
            if ok:
                out.append(xv)
        return out

    def to_dict(self) -> Dict[str, object]:
        return {
            "width": self.width,
            "n_samples": self.n_samples,
            "dim": self.dim,
            "size": self.size,
            "density": round(self.density, 6),
            "base": f"0x{self.base:08x}",
            "fixed_mask": f"0x{self.fixed_mask:08x}",
            "fixed_val": f"0x{self.fixed_val:08x}",
            "fixed_bits": self.fixed_mask.bit_count(),
            "num_parity_equations": self.num_equations,
            "non_trivial_parities": [
                {"mask": f"0x{m:08x}", "rhs": r} for m, r in self.non_trivial_equations
            ],
        }


def extract_gf2_affine_hull(elements: Sequence[int], width: int = 32) -> AffineHull:
    """Extract the exact GF(2) affine hull of ``elements``.

    Returns fixed bits (``fixed_mask``, ``fixed_val``), an RREF basis of the
    underlying linear subspace, and a complete set of ``width - dim`` linearly
    independent parity equations ``(mask, rhs)`` satisfying
    ``popcount(x & mask) % 2 == rhs`` for every ``x`` in ``elements``.
    """
    if not elements:
        raise ValueError("elements must be non-empty")
    if width < 1 or width > 64:
        raise ValueError(f"width must be in 1..64, got {width}")
    mask_all = (1 << width) - 1
    base = elements[0] & mask_all
    diff_union = 0
    pivots: Dict[int, int] = {}

    for raw in elements:
        v = (raw & mask_all) ^ base
        diff_union |= v
        while v:
            msb = 1 << (v.bit_length() - 1)
            p = pivots.get(msb)
            if p is None:
                pivots[msb] = v
                break
            v ^= p

    # Convert pivot rows to full RREF so parity equations read off directly.
    piv_msbs = sorted(pivots.keys())
    for idx, pm in enumerate(piv_msbs):
        row = pivots[pm]
        for pm2 in piv_msbs[idx + 1:]:
            if pivots[pm2] & pm:
                pivots[pm2] ^= row

    piv_union = 0
    basis_list: List[int] = []
    for pm in sorted(pivots.keys(), reverse=True):
        piv_union |= pm
        basis_list.append(pivots[pm])

    fixed_mask = mask_all ^ diff_union
    fixed_val = base & fixed_mask

    # Orthogonal complement: one independent equation per non-pivot bit q.
    eqs: List[Tuple[int, int]] = []
    for q in range(width):
        qbit = 1 << q
        if piv_union & qbit:
            continue
        eq_m = qbit
        for pm, row in pivots.items():
            if row & qbit:
                eq_m |= pm
        rhs = (base & eq_m).bit_count() & 1
        eqs.append((eq_m, rhs))

    return AffineHull(
        width=width,
        n_samples=len(elements),
        base=base,
        basis=tuple(basis_list),
        pivots=tuple(sorted(pivots.keys(), reverse=True)),
        fixed_mask=fixed_mask,
        fixed_val=fixed_val,
        parity_equations=tuple(eqs),
    )


def select_pin_mask(elements: Sequence[int], num_bits: int, width: int = 32) -> int:
    """Choose ``num_bits`` well-balanced free bit positions for bucket pinning."""
    if num_bits <= 0 or not elements:
        return 0
    n = len(elements)
    scored: List[Tuple[float, int]] = []
    for b in range(width):
        bit = 1 << b
        ones = sum(1 for x in elements if x & bit)
        if ones == 0 or ones == n:
            continue
        balance = abs(ones - n / 2.0)
        scored.append((balance, b))
    scored.sort()
    pin_mask = 0
    for _, b in scored[:num_bits]:
        pin_mask |= 1 << b
    return pin_mask


@dataclass(frozen=True)
class BucketPartition:
    """Exact bucket partition of 32-bit fiber candidates keyed by ``x & pin_mask``."""

    pin_mask: int
    buckets: Dict[int, Tuple[int, ...]]
    hull: AffineHull

    @property
    def num_buckets(self) -> int:
        return len(self.buckets)

    @property
    def max_bucket_size(self) -> int:
        return max((len(v) for v in self.buckets.values()), default=0)

    @property
    def min_bucket_size(self) -> int:
        return min((len(v) for v in self.buckets.values()), default=0)

    @property
    def mean_bucket_size(self) -> float:
        if not self.buckets:
            return 0.0
        return self.hull.n_samples / float(len(self.buckets))

    def query(self, key: int) -> Tuple[int, ...]:
        return self.buckets.get(key & self.pin_mask, ())

    def stats(self) -> Dict[str, object]:
        return {
            "pin_mask": f"0x{self.pin_mask:08x}",
            "pin_bits": self.pin_mask.bit_count(),
            "total_elements": self.hull.n_samples,
            "hull_dim": self.hull.dim,
            "num_buckets": self.num_buckets,
            "min_bucket": self.min_bucket_size,
            "max_bucket": self.max_bucket_size,
            "mean_bucket": round(self.mean_bucket_size, 3),
        }


def build_pinning_buckets(
    elements: Sequence[int],
    pin_mask: Optional[int] = None,
    num_pin_bits: Optional[int] = None,
    width: int = 32,
) -> BucketPartition:
    """Partition ``elements`` into exact ``x & pin_mask`` buckets with affine hull."""
    hull = extract_gf2_affine_hull(elements, width=width)
    if pin_mask is None:
        nb = 4 if num_pin_bits is None else num_pin_bits
        pin_mask = select_pin_mask(elements, nb, width=width)
    else:
        pin_mask &= (1 << width) - 1
    tmp: Dict[int, List[int]] = defaultdict(list)
    mask_all = (1 << width) - 1
    for raw in elements:
        x = raw & mask_all
        tmp[x & pin_mask].append(x)
    buckets = {k: tuple(v) for k, v in sorted(tmp.items())}
    return BucketPartition(pin_mask=pin_mask, buckets=buckets, hull=hull)


def progressive_pin_schedule(
    elements: Sequence[int],
    bit_order: Optional[Sequence[int]] = None,
    width: int = 32,
    max_steps: int = 12,
) -> List[Dict[str, object]]:
    """Measure bit-by-bit pinning contraction of the GF(2) affine hull.

    At each step, picks the next bit in ``bit_order`` (or the most balanced
    varying bit), splits on the majority-sized branch (0 or 1), and records the
    remaining count, affine-hull dimension, fixed bits, and non-trivial parities.
    """
    if not elements:
        raise ValueError("elements must be non-empty")
    cur = [x & ((1 << width) - 1) for x in elements]
    steps: List[Dict[str, object]] = []
    remaining_bits = list(bit_order) if bit_order is not None else None
    used = 0
    for step_idx in range(max_steps):
        if not cur:
            break
        hull = extract_gf2_affine_hull(cur, width=width)
        steps.append(
            {
                "step": step_idx,
                "remaining": len(cur),
                "hull_dim": hull.dim,
                "fixed_bits": hull.fixed_mask.bit_count(),
                "non_trivial_parities": len(hull.non_trivial_equations),
            }
        )
        if hull.dim == 0 or len(cur) <= 1:
            break
        if remaining_bits is not None:
            pick = next((b for b in remaining_bits if not (used & (1 << b))), None)
            if pick is None:
                break
        else:
            sel = select_pin_mask(cur, 1, width=width)
            if sel == 0:
                break
            pick = sel.bit_length() - 1
        used |= 1 << pick
        bit = 1 << pick
        b0 = [x for x in cur if not (x & bit)]
        b1 = [x for x in cur if x & bit]
        # Track the richer branch to reflect worst-case bucket depth.
        cur = b1 if len(b1) >= len(b0) else b0
        steps[-1]["pin_bit"] = pick
        steps[-1]["branch_sizes"] = (len(b0), len(b1))
    return steps


def bucketed_pair_pinning(
    w16_elements: Sequence[int],
    w17_elements: Sequence[int],
    pin_mask: int,
    pair_fn: Callable[[int, int], int],
    target: int,
    key16_fn: Optional[Callable[[int], int]] = None,
    key17_fn: Optional[Callable[[int], int]] = None,
) -> Tuple[List[Tuple[int, int]], Dict[str, object]]:
    """Bucketed exact ``(W_16, W_17)`` matching under a bitmask constraint.

    When ``key16_fn`` and ``key17_fn`` satisfy
    ``((key16_fn(w16) + key17_fn(w17)) & pin_mask) == (target & pin_mask)``
    (or default to identity for direct additive constraints), only matching
    buckets are joined, eliminating quadratic scans with zero false negatives.
    ``pin_mask`` must be a contiguous low-bit prefix ``(1 << k) - 1`` so that
    modular subtraction ``(target - key16) & pin_mask`` has no unmasked lower
    carries; non-contiguous masks raise ``ValueError``.
    """
    pm = pin_mask & M32
    if (pm & (pm + 1)) != 0:
        raise ValueError(f"pin_mask must be a contiguous low-bit prefix (2^k - 1), got 0x{pm:08x}")
    tm = target & pm
    k16 = key16_fn if key16_fn is not None else (lambda x: x & M32)
    k17 = key17_fn if key17_fn is not None else (lambda x: x & M32)

    b16: Dict[int, List[int]] = defaultdict(list)
    b17: Dict[int, List[int]] = defaultdict(list)
    for w16 in w16_elements:
        b16[k16(w16) & pm].append(w16 & M32)
    for w17 in w17_elements:
        b17[k17(w17) & pm].append(w17 & M32)

    matches: List[Tuple[int, int]] = []
    pairs_checked = 0
    for key16, xs in b16.items():
        # Additive modular key complement modulo mask (exact when pin_mask is a low-bit prefix).
        key17 = (tm - key16) & pm
        ys = b17.get(key17)
        if not ys:
            continue
        for x in xs:
            for y in ys:
                pairs_checked += 1
                if (pair_fn(x, y) & M32) == (target & M32):
                    matches.append((x, y))

    naive = len(w16_elements) * len(w17_elements)
    stats = {
        "pin_mask": f"0x{pm:08x}",
        "buckets_w16": len(b16),
        "buckets_w17": len(b17),
        "pairs_checked": pairs_checked,
        "naive_pairs": naive,
        "matches": len(matches),
        "speedup_ratio": round(naive / float(pairs_checked), 3) if pairs_checked else None,
    }
    return matches, stats


# ---------------------------------------------------------------------------
# Verified built-in presets (ONLY verified hex constants are included!)
# ---------------------------------------------------------------------------

PRESETS: Dict[str, Dict[str, object]] = {
    "R4106_v6": {
        "name": "R4106_v6",
        "description": (
            "Verified F_6 pair (dW_front=0x81544080, t6=0xdf37ef5e, |F_6|=18,112) "
            "with weight-1 t7=+2^8 (0x00000100) giving dW_m3=-(dW_front+t7)=0x7eabbe80 "
            "and dW_m4=-t6=0x20c810a2. Unverified fields (dW_m1, dW_m2, dW_m5..m7) omitted."
        ),
        "dw_m1": None,
        "dw_m2": None,
        "dw_m3": 0x7EABBE80,
        "dw_m4": 0x20C810A2,
        "dw_m5": None,
        "dw_m6": None,
        "dw_m7": None,
        "t7": 0x00000100,
        "dw_front": 0x81544080,
        "expected_f6": 18_112,
        "expected_t6": 0xDF37EF5E,
    },
    "R42_05FE_0137": {
        "name": "R42_05FE_0137",
        "description": (
            "Verified 05FE + 0x0137be70 + t7=0x02088100 (4 core 2-bit dW_7 partners "
            "summing to 272,696,576; discovered by Jeremy Benisek @Jbenisek, HashSmash 3fc7350c)."
        ),
        "dw_m1": 0xEEFFE000,
        "dw_m2": 0x05FE0000,
        "dw_m3": 0x80CBC580,
        "dw_m4": 0x0137BE70,
        "dw_m5": 0xFFDFD000,
        "dw_m6": 0xEC0449A8,
        "dw_m7": 0xBFFE7CC1,
        "t7": 0x02088100,
        "dw_front": 0x7D2BB980,
        "expected_f6": 38_912,
        "expected_t6": 0xFEC84190,
        "expected_core_dw7_partners": (0x00400800, 0x003FF800, 0xFFC00800, 0xFFBFF800),
        "expected_core_sum_f7": 272_696_576,
        "expected_f14_rhs": (0x00406000, 0x003FE000),
        "expected_f14_per_rhs": 256,
        "witness": {
            "W18": 0x2D227D7B,
            "W17": 0xD5FCFAC6,
            "W16": 0x020A1555,
            "W15": 0x4557D4DB,
            "W14": 0x78CE0004,
        },
    },
}


def verify_preset_witness(name: str) -> Dict[str, bool]:
    """Verify all message-schedule differential equations for a preset witness."""
    p = PRESETS[name]
    w = p.get("witness")
    if not isinstance(w, dict):
        return {}
    dw_m1 = int(p["dw_m1"])  # type: ignore[arg-type]
    dw_m2 = int(p["dw_m2"])  # type: ignore[arg-type]
    dw_m3 = int(p["dw_m3"])  # type: ignore[arg-type]
    dw_m4 = int(p["dw_m4"])  # type: ignore[arg-type]
    dw_m5 = int(p["dw_m5"])  # type: ignore[arg-type]
    dw_m6 = int(p["dw_m6"])  # type: ignore[arg-type]
    dw_m7 = int(p["dw_m7"])  # type: ignore[arg-type]
    t7 = int(p["t7"])        # type: ignore[arg-type]
    dw_front = int(p["dw_front"])  # type: ignore[arg-type]
    return {
        "eq18_ds1_w16_dwm7_msb": ((ds1(w["W16"], dw_m2) + dw_m7) & M32) == 0x80000000,
        "eq19_ds1_w17_dwm6_zero": ((ds1(w["W17"], dw_m1) + dw_m6) & M32) == 0,
        "eq20_ds1_w18_dwm5_zero": ((ds1(w["W18"], 0x80000000) + dw_m5) & M32) == 0,
        "eq22_dwm3_dwfront_t7_zero": ((dw_m3 + dw_front + t7) & M32) == 0,
        "eq29_ds0_w14_rhs_ok": ds0(w["W14"], dw_m4) in set(p["expected_f14_rhs"]),  # type: ignore[arg-type]
        "eq30_ds0_w15_dwm4_zero": ((ds0(w["W15"], dw_m3) + dw_m4) & M32) == 0,
        "eq31_ds0_w16_dwm3_zero": ((ds0(w["W16"], dw_m2) + dw_m3) & M32) == 0,
        "eq32_ds0_w17_dwm2_zero": ((ds0(w["W17"], dw_m1) + dw_m2) & M32) == 0,
        "eq33_ds0_w18_dwm1_zero": ((ds0(w["W18"], 0x80000000) + dw_m1) & M32) == 0,
    }


def _parse_hex_or_int(s: str) -> int:
    return int(s, 0) & M32


def _run_selftest() -> int:
    # 1. Brute-force parity on reduced width w = 12.
    rng = random.Random(4269)
    for kind in ("s0", "s1"):
        spec = get_linear_map_spec(kind, 12)
        for _ in range(16):
            d = rng.getrandbits(12)
            t = rng.getrandbits(12)
            exact = count_ds_exact(d, t, spec=spec)
            bf = sum(1 for x in range(1 << 12) if sigma_diff(x, d, spec.shifts, 12) == t)
            if exact != bf:
                print(f"FAIL {kind} w=12 d=0x{d:x} t=0x{t:x}: exact={exact} bf={bf}", file=sys.stderr)
                return 1
    # 2. Presets exact checks.
    assert count_ds0_exact(0x81544080, 0xDF37EF5E) == 18_112
    assert count_ds0_exact(0x7D2BB980, 0xFEC84190) == 38_912
    core = PRESETS["R42_05FE_0137"]["expected_core_dw7_partners"]
    assert sum(count_ds0_exact(d, 0x02088100) for d in core) == 272_696_576  # type: ignore[union-attr]
    # 3. Witness schedule checks.
    wchk = verify_preset_witness("R42_05FE_0137")
    assert all(wchk.values()), wchk
    # 4. Affine hull & pinning round-trip on F_14a (256 exact roots).
    fib = extract_ds_fiber(0x0137BE70, 0x00406000, kind="s0")
    assert len(fib) == 256
    hull = extract_gf2_affine_hull(fib)
    assert hull.dim == 8 and all(hull.contains(x) for x in fib)
    part = build_pinning_buckets(fib, num_pin_bits=3)
    assert sum(len(v) for v in part.buckets.values()) == 256
    print("PASS sha256_zero_ordinal_2bit selftest")
    return 0


def _print_analysis_text(report: Dict[str, object]) -> None:
    d = report["derived"]  # type: ignore[index]
    print(f"t6={d['t6']}  t7={d['t7']}  dw_front={d['dw_front']}")
    print(
        f"|F_6|={d['f6']:,d} (log2={d['log2_f6']})  "
        f"SUM|F_7|={d['sum_f7']:,d} (log2={d['log2_sum_f7']}, {d['num_dw7_partners']} partners)  "
        f"score_log2={d['score_log2']}"
    )
    print(f"F_14 ({report['f14']['mode']}): total={report['f14']['total_f14']:,d} ({report['f14']['num_rhs_hits']} RHS hits)")  # type: ignore[index]
    aux = report["aux"]  # type: ignore[index]
    print(f"Aux: F_15={aux['f15']}  F_16={aux['f16']}  F_17={aux['f17']}")
    print("Top dW_7 partners:")
    for p in report["dw7_partners"][:12]:  # type: ignore[index]
        print(f"  wt={p['signed_weight']}  dW_7={p['dw7']}  |F_7|={p['count']:>12,d}  ({p['naf']})")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SHA-256 R=42..45 zero-ordinal 2-bit-partner & GF(2) fiber-pruning toolkit.",
    )
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), help="Analyze a verified built-in preset.")
    p.add_argument("--dw-m1", type=_parse_hex_or_int)
    p.add_argument("--dw-m2", type=_parse_hex_or_int)
    p.add_argument("--dw-m3", type=_parse_hex_or_int)
    p.add_argument("--dw-m4", type=_parse_hex_or_int)
    p.add_argument("--dw-m5", type=_parse_hex_or_int)
    p.add_argument("--dw-m6", type=_parse_hex_or_int)
    p.add_argument("--dw-m7", type=_parse_hex_or_int)
    p.add_argument("--t7", type=_parse_hex_or_int)
    p.add_argument("--dw-front", type=_parse_hex_or_int)
    p.add_argument("--derive-t7", action="store_true", help="Ignore preset t7/dw_front and derive candidates automatically.")
    p.add_argument("--discover-cousins", action="store_true", help="Sweep nearby dW_m2 / dW_m4 / t7 candidates (incl. p=7 dW_7=0).")
    p.add_argument("--top-k", type=int, default=15, help="Max ranked rows for --discover-cousins.")
    p.add_argument("--max-u-popcount", type=int, default=4, help="Max popcount(s0(z)) when enumerating low-weight t7 candidates.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    p.add_argument("--selftest", action="store_true", help="Run built-in verification suite.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.selftest:
        return _run_selftest()

    if args.discover_cousins:
        dm2 = args.dw_m2 if args.dw_m2 is not None else 0x05FE0000
        dm3 = args.dw_m3 if args.dw_m3 is not None else 0x80CBC580
        dm4 = args.dw_m4 if args.dw_m4 is not None else 0x0137BE70
        dm5 = args.dw_m5 if args.dw_m5 is not None else 0xFFDFD000
        if args.preset is not None:
            pr = PRESETS[args.preset]
            if args.dw_m2 is None and pr["dw_m2"] is not None:
                dm2 = int(pr["dw_m2"])  # type: ignore[arg-type]
            if args.dw_m3 is None and pr["dw_m3"] is not None:
                dm3 = int(pr["dw_m3"])  # type: ignore[arg-type]
            if args.dw_m4 is None and pr["dw_m4"] is not None:
                dm4 = int(pr["dw_m4"])  # type: ignore[arg-type]
            if args.dw_m5 is None:
                dm5 = int(pr["dw_m5"]) if pr["dw_m5"] is not None else None  # type: ignore[assignment]
        rows = discover_cousins(
            dw_m2_seed=dm2,
            dw_m3_seed=dm3,
            dw_m4_seed=dm4,
            dw_m5_seed=dm5,
            include_p7_zero=True,
            max_z_weight=2,
            max_u_popcount=args.max_u_popcount,
            top_k=args.top_k,
        )
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(f"{'mode':14s} {'origin':14s} {'dw_m2':10s} {'dw_m3':10s} {'dw_m4':10s} {'t7':10s} {'dw_front':10s} {'|F6|':>9s} {'SUM|F7|':>13s} {'|F14|':>6s} {'|F15|':>8s} {'score':>9s}")
            for r in rows:
                print(
                    f"{r['mode']:14s} {r['origin']:14s} {r['dw_m2']:10s} {r['dw_m3']:10s} "
                    f"{r['dw_m4']:10s} {r['t7']:10s} {r['dw_front']:10s} "
                    f"{r['f6']:>9,d} {r['sum_f7_lower']:>13,d} {r['f14']:>6,d} {r['f15']:>8,d} {r['score_log2']:>9.4f}"
                )
        return 0

    if args.preset is not None:
        pr = PRESETS[args.preset]
        dw_m1 = args.dw_m1 if args.dw_m1 is not None else pr["dw_m1"]
        dw_m2 = args.dw_m2 if args.dw_m2 is not None else pr["dw_m2"]
        dw_m3 = args.dw_m3 if args.dw_m3 is not None else pr["dw_m3"]
        dw_m4 = args.dw_m4 if args.dw_m4 is not None else pr["dw_m4"]
        dw_m5 = args.dw_m5 if args.dw_m5 is not None else pr["dw_m5"]
        dw_m6 = args.dw_m6 if args.dw_m6 is not None else pr["dw_m6"]
        dw_m7 = args.dw_m7 if args.dw_m7 is not None else pr["dw_m7"]
        t7 = args.t7 if args.t7 is not None else (None if args.derive_t7 else pr["t7"])
        dw_front = args.dw_front if args.dw_front is not None else (None if args.derive_t7 else pr["dw_front"])
    else:
        if args.dw_m3 is None or args.dw_m4 is None:
            print("Provide --preset or both --dw-m3 and --dw-m4 (or --discover-cousins / --selftest).", file=sys.stderr)
            return 2
        dw_m1, dw_m2, dw_m3, dw_m4 = args.dw_m1, args.dw_m2, args.dw_m3, args.dw_m4
        dw_m5, dw_m6, dw_m7 = args.dw_m5, args.dw_m6, args.dw_m7
        t7, dw_front = args.t7, args.dw_front

    report = analyze_schedule_diffs(
        dw_m3=int(dw_m3),  # type: ignore[arg-type]
        dw_m4=int(dw_m4),  # type: ignore[arg-type]
        dw_m1=None if dw_m1 is None else int(dw_m1),  # type: ignore[arg-type]
        dw_m2=None if dw_m2 is None else int(dw_m2),  # type: ignore[arg-type]
        dw_m5=None if dw_m5 is None else int(dw_m5),  # type: ignore[arg-type]
        dw_m6=None if dw_m6 is None else int(dw_m6),  # type: ignore[arg-type]
        dw_m7=None if dw_m7 is None else int(dw_m7),  # type: ignore[arg-type]
        t7=None if t7 is None else int(t7),  # type: ignore[arg-type]
        dw_front=None if dw_front is None else int(dw_front),  # type: ignore[arg-type]
        max_u_popcount=args.max_u_popcount,
    )
    if args.preset is not None:
        report["preset"] = args.preset
        wchk = verify_preset_witness(args.preset)
        if wchk:
            report["witness_checks"] = wchk

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if args.preset is not None:
            print(f"Preset: {args.preset}")
        _print_analysis_text(report)
        if "witness_checks" in report:
            print(f"Witness checks: {all(report['witness_checks'].values())} ({len(report['witness_checks'])} eqs)")  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
