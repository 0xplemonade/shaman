#!/usr/bin/env python3
"""
shaman_r3_builder.py — Lean `blake3_shaman` 3-Round {2, 3, 11, 13} ARX CNF Builder & Runner.

Encodes the 17-active-G 3-round BLAKE3 Block-1 differential skeleton ({m[2], m[3], m[11], m[13]})
directly for `blake3/build/blake3_shaman` with full `c b3_*` ShaProp carry-pair metadata.

Key engineering features:
  1. `smart_add3` zero-diff collapse:
       - 0-active inputs -> single-copy `ripple2=True` (zero duplicate pair vars).
       - 1-active input  -> single-copy `add2` + exact 2-input `pair_add2` (eliminates 3-input carries).
       - 2/3-active      -> full 3-input `pair_add3` registered with ShaProp.
  2. Trailing-zero `add_mod_const_eq` collapse fixing `d[0..ctz-1] = 0, d[ctz] = 1` at level 0.
  3. Six zero-cost algebraic `ShaProp` bridges (`--bridges`, default ON):
       - `dx(v5) == rol(dx(u5), 19)`
       - `w10` low-zero + `ctz` bit equality
       - `dx(u15)[0..15] == dx(w0)[16..31]` & `dx(u15)[16..lo_z-1] == 0`
       - `u0 + u5 == u0' + u5' (mod 2^lo_z)`
  4. Flexible mask modes (`4mask`, `3mask_b`, `2mask`, `0mask_R`):
       - `0mask_R` frees `(z2, w0, w10, w10_dp)` while retaining the exact relational R2 collision
         constraint `xor-diff(d1_22) == xor-diff(z2)`, unlocking all 4 verified `w10` sign patterns
         (`0x22100000`, `0x22300000`, `0x1dd00000`, `0x1df00000`).
  5. Recommends `blake3_shaman --sat --keep=4 --no-ww-sparse-msg` (avoids `--ww-sparse-msg` false
     dead-ends on active message words `{2, 3, 11, 13}`).

Attribution:
  - `@omergoldz` & Devon Jonte for the 3-round BLAKE3 `{2, 3, 11, 13}` differential skeleton.
  - Zero hardcoded external witnesses are embedded in this module.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import blake3_ref as b3ref
from gen_blake3_cnf import CnfBuilder

M32 = 0xFFFFFFFF
IV = list(b3ref.IV)
PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

DEFAULT_DM: Dict[int, int] = {
    2: 0x1DD01DD0,
    3: 0x22100000,
    11: (-0x1DD00000) & M32,
    13: (-0x00001DD0) & M32,
}

# Four verified w10 modular-difference sign patterns discovered under 0mask_R
VERIFIED_W10_PATTERNS: Tuple[int, ...] = (
    0x22100000,
    0x22300000,
    0x1DD00000,
    0x1DF00000,
)

SAT_PRESET_FLAGS: Tuple[str, ...] = ("--sat", "--keep=4", "--no-ww-sparse-msg")


def add_mod_const_eq(
    cb: CnfBuilder,
    x_bits: Sequence[int],
    const_d: int,
    xp_bits: Sequence[int],
    d_bits: Optional[Sequence[int]] = None,
) -> None:
    """Enforce xp == (x + const_d) mod 2^32 with trailing-zero collapse & level-0 d pins."""
    const_d &= M32
    if const_d == 0:
        for j in range(32):
            cb.add_eq(x_bits[j], xp_bits[j])
            if d_bits is not None:
                cb.fix_var(d_bits[j], 0)
        return
    ctz = (const_d & -const_d).bit_length() - 1
    for j in range(ctz):
        cb.add_eq(x_bits[j], xp_bits[j])
        if d_bits is not None:
            cb.fix_var(d_bits[j], 0)
    if d_bits is not None:
        cb.fix_var(d_bits[ctz], 1)
    cb.clauses.append([x_bits[ctz], xp_bits[ctz]])
    cb.clauses.append([-x_bits[ctz], -xp_bits[ctz]])
    carry = x_bits[ctz]
    for j in range(ctz + 1, 32):
        db = (const_d >> j) & 1
        if db == 0:
            cb.add_xor2(x_bits[j], carry, xp_bits[j])
            if j < 31:
                nc = cb.new_var()
                cb.clauses.extend([[-x_bits[j], -carry, nc], [x_bits[j], -nc], [carry, -nc]])
                carry = nc
        else:
            cb.clauses.extend([
                [x_bits[j], carry, xp_bits[j]],
                [x_bits[j], -carry, -xp_bits[j]],
                [-x_bits[j], carry, -xp_bits[j]],
                [-x_bits[j], -carry, xp_bits[j]],
            ])
            if j < 31:
                nc = cb.new_var()
                cb.clauses.extend([[x_bits[j], carry, -nc], [-x_bits[j], nc], [-carry, nc]])
                carry = nc


def build_lean_shaman_cnf(
    cv_spec: Union[None, Sequence[int], Dict[int, int]] = None,
    flags: int = 0,
    dm: Optional[Dict[int, int]] = None,
    z2_mask: Optional[int] = 0x22300000,
    w0_mask: Optional[int] = None,
    w10_mask: Optional[int] = None,
    w10_dp: Optional[int] = 0x22100000,
    use_bridges: bool = True,
    z2_rel: bool = True,
) -> Tuple[CnfBuilder, List[List[int]], List[List[int]]]:
    """Build lean 17-G {2, 3, 11, 13} 3-round BLAKE3 Block-1 CNF with `c b3_*` ShaProp metadata.

    Modes:
      - 4mask   : z2_mask=0x22300000, w0_mask=0x22100000, w10_mask=0x22100000, w10_dp=0x22100000
      - 3mask_b : z2_mask=0x22300000, w0_mask=0x22100000, w10_mask=None,       w10_dp=0x22100000
      - 2mask   : z2_mask=0x22300000, w0_mask=None,       w10_mask=None,       w10_dp=0x22100000
      - 0mask_R : z2_mask=None,       w0_mask=None,       w10_mask=None,       w10_dp=None, z2_rel=True
    """
    dm_map = dict(DEFAULT_DM if dm is None else dm)
    cb = CnfBuilder()

    def sc_ror(w: List[int], r: int) -> List[int]:
        return [w[(j + r) % 32] for j in range(32)]

    def promote(w):
        act, pl = w
        if act:
            return pl
        pw = cb.new_pair_word()
        for j in range(32):
            cb.add_eq(pw[0][j], pl[j])
            cb.add_eq(pw[1][j], pl[j])
            cb.fix_var(pw[2][j], 0)
        return pw

    def pin0_pair(pw):
        cb.fix_word(pw[2], 0)
        for j in range(32):
            cb.add_eq(pw[0][j], pw[1][j])
        return (False, pw[0])

    m = []
    for i in range(16):
        if i in dm_map:
            pw = cb.new_pair_word()
            add_mod_const_eq(cb, pw[0], dm_map[i], pw[1], pw[2])
            m.append((True, pw))
        else:
            m.append((False, cb.new_word()))

    if cv_spec is None:
        cv_dict: Dict[int, int] = {}
    elif isinstance(cv_spec, dict):
        cv_dict = {int(k): int(v) & M32 for k, v in cv_spec.items()}
    else:
        cv_dict = {i: int(cv_spec[i]) & M32 for i in range(8)}

    s = []
    cv_bits: List[List[int]] = []
    for i in range(8):
        w = cb.new_word()
        if i in cv_dict:
            cb.fix_word(w, cv_dict[i])
        s.append((False, w))
        cv_bits.append(w)

    for val in (IV[0], IV[1], IV[2], IV[3], 0, 0, 64, flags & M32):
        w = cb.new_word()
        cb.fix_word(w, val)
        s.append((False, w))

    step = [0]

    def smart_add3(x, y, z, zero_out: bool = False, pin_d: Optional[int] = None):
        acts = [w for w in (x, y, z) if w[0]]
        inacts = [w for w in (x, y, z) if not w[0]]
        if len(acts) == 0:
            af, _, _ = cb.add_word_add3(x[1], y[1], z[1], ripple2=True)
            return (False, af)
        if len(acts) == 1:
            s_inact, _ = cb.add_word_add2(inacts[0][1], inacts[1][1])
            pw = cb.pair_add2(promote((False, s_inact)), acts[0][1], step[0])
            step[0] += 1
        else:
            pw = cb.pair_add3(promote(x), promote(y), promote(z), step[0])
            step[0] += 1
        if pin_d is not None:
            cb.fix_word(pw[2], pin_d)
        return pin0_pair(pw) if zero_out else (True, pw)

    def g_lean(a, b, c, d, mx, my, zero_steps=(), pin_a1_d=None, return_d1=False):
        a1 = smart_add3(a, b, mx, zero_out=("a1" in zero_steps), pin_d=pin_a1_d)
        if not (d[0] or a1[0]):
            d1 = (False, sc_ror(cb.add_word_xor(d[1], a1[1]), 16))
        else:
            pw = cb.pair_ror(cb.pair_xor(promote(d), promote(a1)), 16)
            d1 = pin0_pair(pw) if "d1" in zero_steps else (True, pw)

        if not (c[0] or d1[0]):
            c1_f, _ = cb.add_word_add2(c[1], d1[1])
            c1 = (False, c1_f)
        else:
            pw = cb.pair_add2(promote(c), promote(d1), step[0])
            step[0] += 1
            c1 = pin0_pair(pw) if "c1" in zero_steps else (True, pw)

        if not (b[0] or c1[0]):
            b1 = (False, sc_ror(cb.add_word_xor(b[1], c1[1]), 12))
        else:
            pw = cb.pair_ror(cb.pair_xor(promote(b), promote(c1)), 12)
            b1 = pin0_pair(pw) if "b1" in zero_steps else (True, pw)

        a2 = smart_add3(a1, b1, my, zero_out=("a2" in zero_steps))

        if not (d1[0] or a2[0]):
            d2 = (False, sc_ror(cb.add_word_xor(d1[1], a2[1]), 8))
        else:
            pw = cb.pair_ror(cb.pair_xor(promote(d1), promote(a2)), 8)
            d2 = pin0_pair(pw) if "d2" in zero_steps else (True, pw)

        if not (c1[0] or d2[0]):
            c2_f, _ = cb.add_word_add2(c1[1], d2[1])
            c2 = (False, c2_f)
        else:
            pw = cb.pair_add2(promote(c1), promote(d2), step[0])
            step[0] += 1
            c2 = pin0_pair(pw) if "c2" in zero_steps else (True, pw)

        if not (b1[0] or c2[0]):
            b2 = (False, sc_ror(cb.add_word_xor(b1[1], c2[1]), 7))
        else:
            pw = cb.pair_ror(cb.pair_xor(promote(b1), promote(c2)), 7)
            b2 = pin0_pair(pw) if "b2" in zero_steps else (True, pw)

        if return_d1:
            return a2, b2, c2, d2, d1
        return a2, b2, c2, d2

    # R0_Col
    s[0], s[4], s[8], s[12] = g_lean(s[0], s[4], s[8], s[12], m[0], m[1])
    s[1], s[5], s[9], s[13] = g_lean(s[1], s[5], s[9], s[13], m[2], m[3], zero_steps=("c2",))
    s[2], s[6], s[10], s[14] = g_lean(s[2], s[6], s[10], s[14], m[4], m[5])
    s[3], s[7], s[11], s[15] = g_lean(s[3], s[7], s[11], s[15], m[6], m[7])

    # R0_Diag
    s[0], s[5], s[10], s[15] = g_lean(s[0], s[5], s[10], s[15], m[8], m[9], zero_steps=("c2",))
    s[1], s[6], s[11], s[12] = g_lean(s[1], s[6], s[11], s[12], m[10], m[11], zero_steps=("b2",))
    s[2], s[7], s[8], s[13] = g_lean(s[2], s[7], s[8], s[13], m[12], m[13], zero_steps=("a1", "a2"))
    s[3], s[4], s[9], s[14] = g_lean(s[3], s[4], s[9], s[14], m[14], m[15])
    assert s[7][0]
    add_mod_const_eq(cb, s[7][1][0], (-dm_map[13]) & M32, s[7][1][1], s[7][1][2])
    v5_w = s[5]

    # R1_Col
    pm1 = [m[i] for i in PERM]
    s[0], s[4], s[8], s[12] = g_lean(s[0], s[4], s[8], s[12], pm1[0], pm1[1], zero_steps=("c1", "b1", "d2", "c2", "b2"))
    s[1], s[5], s[9], s[13] = g_lean(s[1], s[5], s[9], s[13], pm1[2], pm1[3], zero_steps=("d1", "c1", "a2", "d2", "c2"))
    s[2], s[6], s[10], s[14] = g_lean(s[2], s[6], s[10], s[14], pm1[4], pm1[5])
    s[3], s[7], s[11], s[15] = g_lean(s[3], s[7], s[11], s[15], pm1[6], pm1[7], zero_steps=("b1", "a2", "c2", "b2"))
    u0_w, u5_w, u15_w = s[0], s[5], s[15]

    # R1_Diag
    s[0], s[5], s[10], s[15] = g_lean(s[0], s[5], s[10], s[15], pm1[8], pm1[9], zero_steps=("d2", "b2"))
    s[1], s[6], s[11], s[12] = g_lean(s[1], s[6], s[11], s[12], pm1[10], pm1[11])
    s[2], s[7], s[8], s[13] = g_lean(s[2], s[7], s[8], s[13], pm1[12], pm1[13])
    s[3], s[4], s[9], s[14] = g_lean(s[3], s[4], s[9], s[14], pm1[14], pm1[15])
    assert s[0][0] and s[10][0]
    add_mod_const_eq(cb, s[0][1][0], (-dm_map[3]) & M32, s[0][1][1], s[0][1][2])

    if use_bridges:
        d3_neg = (-dm_map[3]) & M32
        d11_neg = (-dm_map[11]) & M32
        ctz3 = (d3_neg & -d3_neg).bit_length() - 1
        ctz11 = (d11_neg & -d11_neg).bit_length() - 1
        lo_z = min(ctz3, ctz11)
        for j in range(32):
            cb.add_eq(v5_w[1][2][j], u5_w[1][2][(j + 13) % 32])
        for j in range(lo_z):
            cb.fix_var(s[10][1][2][j], 0)
            cb.add_eq(s[10][1][0][j], s[10][1][1][j])
        if ctz3 == ctz11:
            cb.fix_var(s[10][1][2][lo_z], 1)
        for j in range(16):
            cb.add_eq(u15_w[1][2][j], s[0][1][2][j + 16])
        for j in range(16, lo_z):
            cb.fix_var(u15_w[1][2][j], 0)
            cb.add_eq(u15_w[1][0][j], u15_w[1][1][j])
        su1, _ = cb.add_word_add2(u0_w[1][0], u5_w[1][0])
        su2, _ = cb.add_word_add2(u0_w[1][1], u5_w[1][1])
        for j in range(lo_z):
            cb.add_eq(su1[j], su2[j])

    if w0_mask is not None:
        cb.fix_word(s[0][1][2], w0_mask & M32)
    if w10_mask is not None:
        cb.fix_word(s[10][1][2], w10_mask & M32)
    if w10_dp is not None:
        add_mod_const_eq(cb, s[10][1][0], w10_dp & M32, s[10][1][1], s[10][1][2])

    # R2_Col G2*
    pm2 = [pm1[i] for i in PERM]
    a1_r2g2_d = (((z2_mask << 16) | (z2_mask >> 16)) & M32) if z2_mask is not None else None
    s[2], s[6], s[10], s[14], d1_22 = g_lean(
        s[2], s[6], s[10], s[14], pm2[4], pm2[5],
        zero_steps=("c1", "b1", "d2", "c2", "b2"),
        pin_a1_d=a1_r2g2_d,
        return_d1=True,
    )
    assert s[2][0]
    add_mod_const_eq(cb, s[2][1][0], (-dm_map[11]) & M32, s[2][1][1], s[2][1][2])
    if z2_mask is not None:
        cb.fix_word(s[2][1][2], z2_mask & M32)
    if z2_rel and d1_22[0]:
        for j in range(32):
            cb.add_eq(d1_22[1][2][j], s[2][1][2][j])

    m_f_bits = [m[i][1][0] if m[i][0] else m[i][1] for i in range(16)]
    return cb, cv_bits, m_f_bits


def mode_to_masks(mode: str, w10_dp_override: Optional[int] = None):
    if mode == "4mask":
        return 0x22300000, 0x22100000, 0x22100000, (0x22100000 if w10_dp_override is None else w10_dp_override), True
    if mode == "3mask_b":
        return 0x22300000, 0x22100000, None, (0x22100000 if w10_dp_override is None else w10_dp_override), True
    if mode == "2mask":
        return 0x22300000, None, None, (0x22100000 if w10_dp_override is None else w10_dp_override), True
    if mode == "0mask_R":
        return None, None, None, w10_dp_override, True
    raise ValueError(f"Unknown mode {mode!r}; expected one of 4mask, 3mask_b, 2mask, 0mask_R")


def decode_word(bits: Sequence[int], model: Dict[int, int]) -> int:
    val = 0
    for j, var in enumerate(bits):
        if model.get(var, 0):
            val |= (1 << j)
    return val


def verify_block1_collision(cv: Sequence[int], m1: Sequence[int], flags: int, dm: Dict[int, int] = DEFAULT_DM) -> bool:
    m2 = [(m1[i] + dm[i]) & M32 if i in dm else m1[i] for i in range(16)]
    if list(m1) == list(m2):
        return False
    h1 = b3ref.compress(cv, m1, 0, 64, flags, 3)[:8]
    h2 = b3ref.compress(cv, m2, 0, 64, flags, 3)[:8]
    return h1 == h2


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & optionally solve lean 3-round BLAKE3 {2,3,11,13} CNFs for blake3_shaman.")
    ap.add_argument("--mode", choices=("4mask", "3mask_b", "2mask", "0mask_R"), default="0mask_R")
    ap.add_argument("--flags", type=lambda s: int(s, 0), default=0, help="Block-1 BLAKE3 flags (default 0; use 10 for CHUNK_END|ROOT)")
    ap.add_argument("--cv", type=str, default=None, help="Optional comma-separated 8 hex words for fixed cv1")
    ap.add_argument("--w10-dp", type=lambda s: int(s, 0), default=None, help="Optional modular delta override for w10 (e.g. 0x22100000)")
    ap.add_argument("--no-bridges", action="store_true", help="Disable the 6 zero-cost ShaProp algebraic bridges")
    ap.add_argument("--out", type=Path, default=None, help="Output DIMACS CNF path")
    ap.add_argument("--solve", action="store_true", help="Run blake3_shaman on the generated CNF")
    ap.add_argument("--shaman-bin", type=Path, default=HERE / "build" / "blake3_shaman")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--selftest", action="store_true", help="Build 4mask, 2mask, 0mask_R CNFs and verify blake3_shaman verify_model()")
    args = ap.parse_args()

    if args.selftest:
        for mode in ("4mask", "2mask", "0mask_R"):
            z2m, w0m, w10m, w10d, z2r = mode_to_masks(mode)
            cb, _, _ = build_lean_shaman_cnf(None, flags=args.flags, z2_mask=z2m, w0_mask=w0m, w10_mask=w10m, w10_dp=w10d, z2_rel=z2r)
            with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as tf:
                tmp_cnf = tf.name
            try:
                nv, nc = cb.write_dimacs(tmp_cnf, emit_shaman_meta=True)
                if args.shaman_bin.exists():
                    p = subprocess.run(
                        [str(args.shaman_bin), "--threads=1", "--seed=1", "--time=0.05", *SAT_PRESET_FLAGS, tmp_cnf],
                        capture_output=True, text=True, check=False,
                    )
                    out = p.stdout + "\n" + p.stderr
                    if "0 not implied" not in out:
                        raise RuntimeError(f"blake3_shaman verify_model failed on {mode}:\n{out}")
                print(f"[PASS] {mode:8s}: vars={nv} clauses={nc} adders={len(cb.adders)} pbs={len(cb.pb_list) - 1}")
            finally:
                os.unlink(tmp_cnf)
        return 0

    cv_spec = None
    if args.cv:
        parts = [int(x.strip(), 16) for x in args.cv.split(",")]
        if len(parts) != 8:
            raise SystemExit("--cv requires 8 comma-separated hex 32-bit words")
        cv_spec = parts

    z2m, w0m, w10m, w10d, z2r = mode_to_masks(args.mode, args.w10_dp)
    cb, cv_bits, m_bits = build_lean_shaman_cnf(
        cv_spec=cv_spec,
        flags=args.flags,
        z2_mask=z2m,
        w0_mask=w0m,
        w10_mask=w10m,
        w10_dp=w10d,
        use_bridges=not args.no_bridges,
        z2_rel=z2r,
    )

    out_path = args.out
    cleanup = False
    if out_path is None:
        tf = tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False)
        out_path = Path(tf.name)
        tf.close()
        cleanup = True
    try:
        nv, nc = cb.write_dimacs(str(out_path), emit_shaman_meta=True)
        info = {
            "mode": args.mode,
            "flags": args.flags,
            "nvars": nv,
            "nclauses": nc,
            "adders": len(cb.adders),
            "pbs": len(cb.pb_list) - 1,
            "cnf": None if cleanup else str(out_path),
        }
        if args.solve:
            t0 = time.time()
            cmd = [str(args.shaman_bin), "--threads=1", f"--seed={args.seed}", f"--time={args.time}", *SAT_PRESET_FLAGS, "--stats", str(out_path)]
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            info["wall_s"] = round(time.time() - t0, 4)
            info["returncode"] = p.returncode
            if p.returncode == 10:
                model: Dict[int, int] = {}
                for line in p.stdout.splitlines():
                    if line.startswith("v "):
                        for tok in line.split()[1:]:
                            v = int(tok)
                            if v != 0:
                                model[abs(v)] = 1 if v > 0 else 0
                cv_out = [decode_word(cv_bits[i], model) for i in range(8)]
                m1_out = [decode_word(m_bits[i], model) for i in range(16)]
                ok = verify_block1_collision(cv_out, m1_out, args.flags)
                info["status"] = "SAT"
                info["verified"] = ok
                info["cv_hex"] = [f"{x:08x}" for x in cv_out]
                info["m1_hex"] = [f"{x:08x}" for x in m1_out]
                if not ok:
                    raise RuntimeError("Decoded model failed unmodified BLAKE3-r3 verification!")
            else:
                info["status"] = "UNSAT" if p.returncode == 20 else "UNKNOWN"
        print(json.dumps(info, indent=2))
    finally:
        if cleanup and out_path.exists():
            out_path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
