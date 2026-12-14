#!/usr/bin/env python3
"""
distill_nnue_from_carryformer.py — Distill `CarryFormer v1`'s `head_phys`
(`logit_real` + `round_blame_logit`) + `-masked_nll` into `138 ns` AVX2/AVX-512
Incremental `SHA-NNUE-CF` Weights (`sha_nnue_cf_weights.hpp`, 100% drop-in
compatible with `src/sha_nnue.hpp`) for `A-lite`
safe restart/abandon triggering (ZERO unsound pruning!).

Key Features:
  - 100% pure JAX + Optax + NumPy (NO PyTorch required; runs identically on local
    CPU `--with jax --with optax --with numpy --with scikit-learn` AND Cloud TPU!).
  - Strict zero-leakage splits on `survival_dataset.npz`: trains ONLY on `train`
    (`N=1,550`) + freshly spliced `5-26R` Dual-View Real/Chimera trajectories
    (`R <= 38`, signed + open-cavity views); selects checkpoint strictly on `val`
    (`N=363`); evaluates strictly blind on `test_ood` (`N=510`) and `Q2b86` (`N=86`)!
  - Exact 0-LSB integer quantization matching `sha_nnue.hpp::eval_head_scalar<SCReLU>`
    bit-for-bit (`QA=1024`, `ACT_SCALE=64`, `SCRELU_R=14`, `QW1=32`, `L1_W_MAX=63`,
    `L1_SHIFT=4`, `H1_SCALE=128`, `QW2=64`).
  - Exports `sha_nnue_cf_weights.hpp`, `sha_nnue_cf_parity.bin` (real blind boards
    for 0-LSB Python-vs-C++ verification), and `sha_nnue_cf_results.json`.

Cloud TPU `v2-alpha-tpuv6e` Compliance:
  - 100% self-contained inside `~/work_dir/` (checks `HERE` first; ZERO `parents[2]`!).
  - Modern SPMD `Mesh` + `NamedSharding` + `jax.jit` (ZERO `jax.pmap`!).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if os.environ.get("JAX_PLATFORMS", "").lower() == "cpu":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import optax

HERE = Path(__file__).resolve().parent


def _add_search_paths() -> None:
    candidates = [
        HERE,
        HERE.parent / "tpu_carryformer_v1",
        HERE.parent / "tpu_energy_grpo_distill",
        HERE.parent / "tpu_trail_survival_oracle",
    ]
    for p in candidates:
        sp = str(p)
        if p.is_dir() and sp not in sys.path:
            sys.path.append(sp)


_add_search_paths()

import carryformer_model as cm  # noqa: E402
import carryformer_data as cd  # noqa: E402
import eval_metrics  # noqa: E402
import distill_wc3_from_carryformer as dwc3  # noqa: E402

# ============================================================================
# Exact Bit-Parity Architecture Constants (Mirror of shaman_nnue_fish/sha_nnue.hpp)
# ============================================================================
MAX_ROUNDS = 40
N_REGS = 3
N_BITS = 32
N_STATE4 = 4
N_BASE_FEAT = MAX_ROUNDS * N_REGS * N_BITS * N_STATE4  # 15,360
N_CTX_FEAT = 1024
N_FEAT = N_BASE_FEAT + N_CTX_FEAT  # 16,384

CTX_OFF_ZONE = N_BASE_FEAT
CTX_OFF_HPAIR = CTX_OFF_ZONE + 96
CTX_OFF_CPAIR = CTX_OFF_HPAIR + 288
CTX_OFF_VPAIR = CTX_OFF_CPAIR + 288
CTX_OFF_KEDGE = CTX_OFF_VPAIR + 288
CTX_OFF_XDIFF = CTX_OFF_KEDGE + 48

ACC_DIM = 256
L1_DIM = 32
OUT_DIM = 3
RANK_BASE = 24
MAX_BASE_PER_WIN16 = 16 * N_REGS * N_BITS  # 1,536 (100% lossless for any 16-round window!)

QA = 1024
ACT_SCALE = 64
SCRELU_R = 14
QW1 = 32
L1_W_MAX = 63
L1_SHIFT = 4
H1_SCALE = 128
QW2 = 64
OUT_INV_SCALE = 1.0 / float(H1_SCALE * QW2)  # 1 / 8192.0

K_BITS_LUT = np.array(
    [[(int(cd.SHA256_K_LIST[t]) >> b) & 1 for b in range(32)] for t in range(64)],
    dtype=np.int32,
)
MASK4BP_TO_STATE4 = np.array(
    [-1, 1, 3, -1, 2, -1, -1, -1, 1, 0, -1, -1, -1, -1, -1, -1],
    dtype=np.int8,
)
ACTIVE_PAIR12 = np.array(
    [
        [-1, -1, 0, 1],
        [-1, -1, 2, 3],
        [4, 6, 8, 9],
        [5, 7, 10, 11],
    ],
    dtype=np.int8,
)


# ============================================================================
# Bit-Exact Feature Extraction (0-LSB Mirror of sha_nnue.hpp::ShaNnueBoard)
# ============================================================================
def extract_features_csr_and_dense(
    masks4bp_16: np.ndarray,  # uint8 (N, 3, 16, 32)
    r0_arr: np.ndarray,       # int32 (N,)
    enable_ctx: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract BOTH exact CSR `(flat_idx, offsets)` (for 0-LSB quantized verification) AND
    lossless JAX-fast `(base_pad [N, 1536] uint16, x_ctx [N, 1024] float32)`!"""
    n = int(masks4bp_16.shape[0])
    all_idx: List[np.ndarray] = []
    offsets = np.zeros(n, dtype=np.int64)
    base_pad = np.full((n, MAX_BASE_PER_WIN16), N_BASE_FEAT, dtype=np.uint16)
    x_ctx = np.zeros((n, N_CTX_FEAT), dtype=np.float32)
    cursor = 0

    b_grid = np.arange(32, dtype=np.int32)
    bkt_grid = b_grid >> 2
    bquad_grid = b_grid >> 3
    edge_grid = ((b_grid == 0) | (b_grid == 31)).astype(np.int32)
    bkt_lo = b_grid[:-1] >> 2

    for idx in range(n):
        m = masks4bp_16[idx] & 0x0F
        r0 = int(r0_arr[idx])
        s_valid_hi = min(16, MAX_ROUNDS - r0)
        if s_valid_hi <= 0:
            offsets[idx] = cursor
            continue
        m_sub = m[:, :s_valid_hi, :]
        st = MASK4BP_TO_STATE4[m_sub]
        t_steps = np.arange(r0, r0 + s_valid_hi, dtype=np.int32)

        parts: List[np.ndarray] = []
        ctx_parts: List[np.ndarray] = []

        reg_i, s_i, b_i = np.nonzero(st >= 0)
        if reg_i.size > 0:
            t_i = t_steps[s_i]
            sv = st[reg_i, s_i, b_i].astype(np.int32)
            base_f = ((t_i * N_REGS + reg_i) * N_BITS + b_i) * N_STATE4 + sv
            parts.append(base_f)
            base_pad[idx, : base_f.size] = base_f.astype(np.uint16)
            if enable_ctx:
                zone_f = CTX_OFF_ZONE + (reg_i * 8 + bkt_grid[b_i]) * 4 + sv
                kbit = K_BITS_LUT[t_i & 63, b_i]
                kedge_f = CTX_OFF_KEDGE + ((reg_i * 4 + sv) * 2 + kbit) * 2 + edge_grid[b_i]
                parts.append(zone_f)
                parts.append(kedge_f)
                ctx_parts.append(zone_f - N_BASE_FEAT)
                ctx_parts.append(kedge_f - N_BASE_FEAT)

        if enable_ctx:
            xr, xs, xb = np.nonzero(m_sub == 0x06)
            if xr.size > 0:
                xf = CTX_OFF_XDIFF + xr * 4 + bquad_grid[xb]
                parts.append(xf)
                ctx_parts.append(xf - N_BASE_FEAT)

            sl, sr = st[:, :, :-1], st[:, :, 1:]
            ok = (sl >= 0) & (sr >= 0) & ((sl >= 2) | (sr >= 2))
            hr, hs, hb = np.nonzero(ok)
            if hr.size > 0:
                p12 = ACTIVE_PAIR12[sl[hr, hs, hb], sr[hr, hs, hb]].astype(np.int32)
                hf = CTX_OFF_HPAIR + (hr * 8 + bkt_lo[hb]) * 12 + p12
                parts.append(hf)
                ctx_parts.append(hf - N_BASE_FEAT)

            for rp, (r_a, r_b) in enumerate(((0, 1), (1, 2), (0, 2))):
                sa, sb = st[r_a], st[r_b]
                okc = (sa >= 0) & (sb >= 0) & ((sa >= 2) | (sb >= 2))
                cs, cb = np.nonzero(okc)
                if cs.size > 0:
                    p12 = ACTIVE_PAIR12[sa[cs, cb], sb[cs, cb]].astype(np.int32)
                    cf = CTX_OFF_CPAIR + (rp * 8 + bkt_grid[cb]) * 12 + p12
                    parts.append(cf)
                    ctx_parts.append(cf - N_BASE_FEAT)

            if s_valid_hi > 1:
                st0, st1 = st[:, :-1, :], st[:, 1:, :]
                okv = (st0 >= 0) & (st1 >= 0) & ((st0 >= 2) | (st1 >= 2))
                vr, vs, vb = np.nonzero(okv)
                if vr.size > 0:
                    p12 = ACTIVE_PAIR12[st0[vr, vs, vb], st1[vr, vs, vb]].astype(np.int32)
                    vf = CTX_OFF_VPAIR + (vr * 8 + bkt_grid[vb]) * 12 + p12
                    parts.append(vf)
                    ctx_parts.append(vf - N_BASE_FEAT)

        offsets[idx] = cursor
        if parts:
            cat = np.concatenate(parts).astype(np.int64, copy=False)
            all_idx.append(cat)
            cursor += int(cat.size)
        if ctx_parts:
            c_cat = np.concatenate(ctx_parts)
            x_ctx[idx] = np.bincount(c_cat, minlength=N_CTX_FEAT).astype(np.float32)

    flat_idx = np.concatenate(all_idx) if all_idx else np.zeros(0, dtype=np.int64)
    return flat_idx, offsets, base_pad, x_ctx


# ============================================================================
# Pure JAX Quantization-Aware SHA-NNUE-CF Model
# ============================================================================
def init_nnue_params(seed: int = 2026) -> Dict[str, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    k1 = math.sqrt(6.0 / float(ACC_DIM)) * 0.5
    k2 = math.sqrt(6.0 / float(L1_DIM)) * 0.5
    return {
        "u_base": jnp.asarray(rng.normal(0.0, 0.015, size=(N_BASE_FEAT, RANK_BASE)), dtype=jnp.float32),
        "v_base": jnp.asarray(rng.normal(0.0, 0.015, size=(RANK_BASE, ACC_DIM)), dtype=jnp.float32),
        "ft_ctx": jnp.asarray(rng.normal(0.0, 0.0012, size=(N_CTX_FEAT, ACC_DIM)), dtype=jnp.float32),
        "ft_b": jnp.full((ACC_DIM,), 0.35, dtype=jnp.float32),
        "l1_w": jnp.asarray(rng.uniform(-k1, k1, size=(L1_DIM, ACC_DIM)), dtype=jnp.float32),
        "l1_b": jnp.zeros((L1_DIM,), dtype=jnp.float32),
        "l2_w": jnp.asarray(rng.uniform(-k2, k2, size=(OUT_DIM, L1_DIM)), dtype=jnp.float32),
        "l2_b": jnp.asarray([2.8, 0.5, -2.0], dtype=jnp.float32),
    }


def clamp_nnue_qat_params(params: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    """Enforce exact INT8/INT16 non-saturating hardware bounds matching sha_nnue.hpp."""
    lim1 = float(L1_W_MAX) / float(QW1)
    lim2 = 127.0 / float(QW2)
    out = dict(params)
    out["l1_w"] = jnp.clip(params["l1_w"], -lim1, lim1)
    out["l2_w"] = jnp.clip(params["l2_w"], -lim2, lim2)
    out["ft_ctx"] = jnp.clip(params["ft_ctx"], -1.5, 1.5)
    return out


def nnue_forward_jax(
    params: Dict[str, jnp.ndarray],
    base_pad: jnp.ndarray,  # (B, 1536) int32/uint16, sentinel N_BASE_FEAT -> 0 row
    x_ctx: jnp.ndarray,     # (B, 1024) float32
    rng: Optional[jax.Array] = None,
    feat_dropout: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Pure FP32 JAX forward mirroring `sha_nnue.hpp` (`SCReLU` -> `L1 CReLU` -> `L2`)."""
    u_pad = jnp.concatenate(
        [params["u_base"], jnp.zeros((1, RANK_BASE), dtype=jnp.float32)], axis=0
    )  # (15361, 24)
    idx_i32 = base_pad.astype(jnp.int32)
    gathered = u_pad[idx_i32]  # (B, 1536, 24)

    if rng is not None and feat_dropout > 0.0:
        r1, r2 = jax.random.split(rng)
        keep_b = jax.random.bernoulli(r1, p=1.0 - feat_dropout, shape=idx_i32.shape).astype(jnp.float32)
        u_sum = jnp.sum(gathered * keep_b[..., None], axis=1)
        p_ctx = 1.0 - 0.5 * feat_dropout
        keep_c = jax.random.bernoulli(r2, p=p_ctx, shape=x_ctx.shape).astype(jnp.float32) / jnp.float32(p_ctx)
        acc_ctx = jnp.matmul(x_ctx * keep_c, params["ft_ctx"])
    else:
        u_sum = jnp.sum(gathered, axis=1)
        acc_ctx = jnp.matmul(x_ctx, params["ft_ctx"])

    acc = jnp.matmul(u_sum, params["v_base"]) + acc_ctx + params["ft_b"]  # (B, 256)
    act = jnp.clip(acc, 0.0, 1.0)
    act = act * act  # SCReLU matching (clamp(acc, 0, 1024)^2) >> 14
    h1 = jnp.clip(jnp.matmul(act, params["l1_w"].T) + params["l1_b"], 0.0, 127.0 / 128.0)
    out = jnp.matmul(h1, params["l2_w"].T) + params["l2_b"]  # (B, 3)
    return out, acc


# ============================================================================
# Exact 0-LSB Integer Quantization & Bit-Exact Reference Forward
# ============================================================================
def round_rshift_np(x: np.ndarray, shift: int) -> np.ndarray:
    if shift <= 0:
        return x.astype(np.int32)
    half = np.int64(1 << (shift - 1))
    return np.right_shift(x.astype(np.int64) + half, shift).astype(np.int32)


def quantize_nnue_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Quantize trained JAX SHA-NNUE-CF parameters into exact C++ integer tensors."""
    host = {k: np.asarray(jax.device_get(v), dtype=np.float64) for k, v in params.items()}
    u_f = host["u_base"]
    v_f = host["v_base"]
    ctx_f = host["ft_ctx"]
    ftb_f = host["ft_b"]
    l1w_f = host["l1_w"]
    l1b_f = host["l1_b"]
    l2w_f = host["l2_w"]
    l2b_f = host["l2_b"]

    u_max = max(float(np.max(np.abs(u_f))), 1e-6)
    s_u = 127.0 / u_max
    u_q = np.clip(np.rint(u_f * s_u), -127, 127).astype(np.int8)

    uv_shift = 12
    v_scale = float(QA * (1 << uv_shift)) / s_u
    while np.max(np.abs(v_f * v_scale)) > 30000.0 and uv_shift > 0:
        uv_shift -= 1
        v_scale = float(QA * (1 << uv_shift)) / s_u
    v_q = np.clip(np.rint(v_f * v_scale), -32767, 32767).astype(np.int16)

    prod_base = u_q.astype(np.int32) @ v_q.astype(np.int32)
    ft_base_q = np.clip(round_rshift_np(prod_base, uv_shift), -32767, 32767).astype(np.int16)

    ft_ctx_q = np.clip(np.rint(ctx_f * float(QA)), -32767, 32767).astype(np.int16)
    ft_b_q = np.clip(np.rint(ftb_f * float(QA)), -32767, 32767).astype(np.int16)
    ft_w_q = np.concatenate([ft_base_q, ft_ctx_q], axis=0)

    l1_w_q = np.clip(np.rint(l1w_f * float(QW1)), -L1_W_MAX, L1_W_MAX).astype(np.int8)
    l1_b_q = np.rint(l1b_f * float(ACT_SCALE * QW1)).astype(np.int32)
    l2_w_q = np.clip(np.rint(l2w_f * float(QW2)), -127, 127).astype(np.int8)
    l2_b_q = np.rint(l2b_f * float(H1_SCALE * QW2)).astype(np.int32)

    return {
        "u_base_q": u_q,
        "v_base_q": v_q,
        "uv_shift": int(uv_shift),
        "ft_ctx_q": ft_ctx_q,
        "ft_w_q": ft_w_q,
        "ft_b_q": ft_b_q,
        "l1_w_q": l1_w_q,
        "l1_b_q": l1_b_q,
        "l2_w_q": l2_w_q,
        "l2_b_q": l2_b_q,
    }


def eval_quantized_python(
    q: Dict[str, Any],
    flat_idx: np.ndarray,
    offsets: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """0-LSB bit-exact Python mirror of `sha_nnue.hpp::eval_head_scalar<SCReLU>`."""
    n = int(offsets.shape[0])
    ft_w = q["ft_w_q"]
    ft_b = q["ft_b_q"]
    l1_w = q["l1_w_q"].astype(np.int32)
    l1_b = q["l1_b_q"].astype(np.int32)
    l2_w = q["l2_w_q"].astype(np.int32)
    l2_b = q["l2_b_q"].astype(np.int32)

    acc_all = np.empty((n, ACC_DIM), dtype=np.int16)
    q_out_all = np.empty((n, OUT_DIM), dtype=np.int32)
    max_abs_acc = 0

    for i in range(n):
        lo = int(offsets[i])
        hi = int(offsets[i + 1]) if (i + 1 < n) else int(flat_idx.shape[0])
        feats = flat_idx[lo:hi]
        if feats.size > 0:
            s_exact = ft_b.astype(np.int32) + np.sum(ft_w[feats].astype(np.int32), axis=0)
        else:
            s_exact = ft_b.astype(np.int32)
        peak = int(np.max(np.abs(s_exact)))
        if peak > max_abs_acc:
            max_abs_acc = peak
        acc = s_exact.astype(np.int16)
        acc_all[i] = acc

        cl = np.clip(acc.astype(np.int32), 0, QA)
        act = ((cl * cl) >> SCRELU_R).astype(np.int32)
        h1_raw = l1_b + (l1_w @ act)
        h1 = np.clip(np.where(h1_raw > 0, h1_raw >> L1_SHIFT, 0), 0, 127).astype(np.int32)
        q_out_all[i] = l2_b + (l2_w @ h1)

    raw_f = q_out_all.astype(np.float64) * OUT_INV_SCALE
    return acc_all, q_out_all, raw_f, max_abs_acc


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def evaluate_all_splits(ds_raw: Dict[str, np.ndarray], raw_f: np.ndarray) -> Dict[str, Any]:
    pred_log = raw_f[:, 0]
    prob_dead = _sigmoid_np(raw_f[:, 1])
    prob_deep = 1.0 - prob_dead
    prob_sat = _sigmoid_np(raw_f[:, 2])

    res: Dict[str, Any] = {}
    for sp in ("val", "test_ood", "q2b_holdout"):
        m = ds_raw["split"] == sp
        res[sp] = eval_metrics.evaluate_predictions_on_mask(
            mask=m,
            y_log_confl=ds_raw["y_log_confl"],
            y_deep_or_sat=ds_raw["y_deep_or_sat"],
            y_deep2k_or_sat=ds_raw["y_deep2k_or_sat"],
            y_sat=ds_raw["y_sat"],
            pred_log_confl=pred_log,
            prob_deep_or_sat=prob_deep,
            prob_sat=prob_sat,
            schedule_id=ds_raw["schedule_id"],
        )
    res["q2b_signed_86"] = eval_metrics.evaluate_q2b_signed_spotlight(
        ds=ds_raw,
        pred_log_confl=pred_log,
        prob_deep_or_sat=prob_deep,
        prob_sat=prob_sat,
    )
    return res


# ============================================================================
# C++17 Header Exporter (`sha_nnue_cf_weights.hpp`, Drop-In for `sha_nnue.hpp`)
# ============================================================================
def export_nnue_cf_header(
    q: Dict[str, Any],
    out_path: Path,
    variant_name: str,
    banner_note: str = "",
) -> Dict[str, Any]:
    """Export quantized SHA-NNUE-CF weights as a zero-warning C++17 header compatible
    with `src/sha_nnue.hpp` (`0`-LSB parity!)."""
    u_q: np.ndarray = q["u_base_q"]
    v_q: np.ndarray = q["v_base_q"]
    uv_shift: int = int(q["uv_shift"])
    ft_ctx_q: np.ndarray = q["ft_ctx_q"]
    ft_b_q: np.ndarray = q["ft_b_q"]
    l1_w_q: np.ndarray = q["l1_w_q"]
    l1_b_q: np.ndarray = q["l1_b_q"]
    l2_w_q: np.ndarray = q["l2_w_q"]
    l2_b_q: np.ndarray = q["l2_b_q"]

    nz_u_rows = np.where(np.any(u_q != 0, axis=1))[0].astype(np.uint16)
    nz_ctx_rows = np.where(np.any(ft_ctx_q != 0, axis=1))[0].astype(np.uint16)
    # Guarantee non-empty arrays for strict ISO C++17 / -Wall -Wextra -Werror compliance
    if nz_u_rows.size == 0:
        nz_u_rows = np.array([0], dtype=np.uint16)
    if nz_ctx_rows.size == 0:
        nz_ctx_rows = np.array([0], dtype=np.uint16)

    u_nz_bytes = np.ascontiguousarray(u_q[nz_u_rows]).view(np.uint64)
    ctx_nz_u64 = np.ascontiguousarray(ft_ctx_q[nz_ctx_rows]).view(np.uint64)

    def fmt_arr(vals: np.ndarray, per_line: int = 16, hex_u64: bool = False) -> str:
        flat = vals.ravel()
        lines: List[str] = []
        for i in range(0, flat.size, per_line):
            chunk = flat[i : i + per_line]
            if hex_u64:
                s = ",".join(f"0x{int(x):016x}ULL" for x in chunk)
            else:
                s = ",".join(str(int(x)) for x in chunk)
            lines.append("    " + s + ",")
        return "\n".join(lines)

    header = f"""// sha_nnue_cf_weights.hpp -- Distilled CarryFormer v1 -> 138 ns SHA-NNUE-CF Weights
// Variant: {variant_name}
// {banner_note}
// SAFETY: A-lite soft restart/abandon triggering ONLY (ZERO unsound branch pruning!).
// Drop-in compatible with src/sha_nnue.hpp (0-LSB Python parity!).
#pragma once

#include "sha_nnue.hpp"
#include <cstdint>
#include <cstring>

namespace sha_nnue {{
namespace trained_weights {{

static constexpr const char *VARIANT_NAME = "{variant_name}";
static constexpr int RANK_BASE = {RANK_BASE};
static constexpr int UV_SHIFT  = {uv_shift};
static constexpr int N_NZ_U_ROWS   = {int(nz_u_rows.size)};
static constexpr int N_NZ_CTX_ROWS = {int(nz_ctx_rows.size)};

static inline int32_t round_rshift(int32_t x, int s) noexcept {{
  if (s <= 0) return x;
  const int32_t y = x + (1 << (s - 1));
  return (y >= 0) ? (y >> s) : -(((-y) + ((1 << s) - 1)) >> s);
}}

static const uint16_t U_NZ_IDX[N_NZ_U_ROWS] = {{
{fmt_arr(nz_u_rows, per_line=16)}
}};

static const uint64_t U_NZ_PACKED[N_NZ_U_ROWS * (RANK_BASE / 8)] = {{
{fmt_arr(u_nz_bytes, per_line=6, hex_u64=True)}
}};

static const int16_t V_BASE[RANK_BASE * ACC_DIM] = {{
{fmt_arr(v_q, per_line=16)}
}};

static const uint16_t CTX_NZ_IDX[N_NZ_CTX_ROWS] = {{
{fmt_arr(nz_ctx_rows, per_line=16)}
}};

static const uint64_t CTX_NZ_PACKED[N_NZ_CTX_ROWS * (ACC_DIM / 4)] = {{
{fmt_arr(ctx_nz_u64, per_line=6, hex_u64=True)}
}};

static const int16_t FT_B[ACC_DIM] = {{
{fmt_arr(ft_b_q, per_line=16)}
}};

static const int8_t L1_W[L1_DIM * ACC_DIM] = {{
{fmt_arr(l1_w_q, per_line=16)}
}};

static const int32_t L1_B[L1_DIM] = {{
{fmt_arr(l1_b_q, per_line=8)}
}};

static const int8_t L2_W[OUT_DIM * L1_DIM] = {{
{fmt_arr(l2_w_q, per_line=16)}
}};

static const int32_t L2_B[OUT_DIM] = {{
{fmt_arr(l2_b_q, per_line=8)}
}};

static inline void load_trained_weights(Weights &w) noexcept {{
  w.clear();
  alignas(64) int32_t acc[ACC_DIM];
  for (int m = 0; m < N_NZ_U_ROWS; ++m) {{
    const uint16_t f = U_NZ_IDX[m];
    int8_t u_row[RANK_BASE];
    std::memcpy(u_row, &U_NZ_PACKED[static_cast<size_t>(m) * (RANK_BASE / 8)], sizeof(u_row));
    std::memset(acc, 0, sizeof(acc));
    for (int r = 0; r < RANK_BASE; ++r) {{
      const int32_t ur = static_cast<int32_t>(u_row[r]);
      if (ur == 0) continue;
      const int16_t *vr = &V_BASE[static_cast<size_t>(r) * ACC_DIM];
      for (int i = 0; i < ACC_DIM; ++i) {{
        acc[i] += ur * static_cast<int32_t>(vr[i]);
      }}
    }}
    int16_t *dst = w.ft_w[f];
    for (int i = 0; i < ACC_DIM; ++i) {{
      int32_t val = round_rshift(acc[i], UV_SHIFT);
      if (val > 32767) val = 32767;
      else if (val < -32767) val = -32767;
      dst[i] = static_cast<int16_t>(val);
    }}
  }}
  for (int c = 0; c < N_NZ_CTX_ROWS; ++c) {{
    const uint16_t rel = CTX_NZ_IDX[c];
    std::memcpy(w.ft_w[N_BASE_FEAT + rel],
                &CTX_NZ_PACKED[static_cast<size_t>(c) * (ACC_DIM / 4)],
                static_cast<size_t>(ACC_DIM) * sizeof(int16_t));
  }}
  std::memcpy(w.ft_b, FT_B, sizeof(FT_B));
  std::memcpy(w.l1_w, L1_W, sizeof(L1_W));
  std::memcpy(w.l1_b, L1_B, sizeof(L1_B));
  std::memcpy(w.l2_w, L2_W, sizeof(L2_W));
  std::memcpy(w.l2_b, L2_B, sizeof(L2_B));
  w.prepare_transposed_l1();
}}

}} // namespace trained_weights
}} // namespace sha_nnue
"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header, encoding="utf-8")
    sz = out_path.stat().st_size
    return {
        "header_path": str(out_path),
        "header_bytes": int(sz),
        "header_kib": round(sz / 1024.0, 2),
        "n_nz_u_rows": int(nz_u_rows.size),
        "n_nz_ctx_rows": int(nz_ctx_rows.size),
        "uv_shift": int(uv_shift),
    }


def export_parity_vectors(
    ds_raw: Dict[str, np.ndarray],
    q: Dict[str, Any],
    all_flat: np.ndarray,
    all_off: np.ndarray,
    out_bin: Path,
    max_ood: int = 170,
) -> int:
    ood_idx = np.where(ds_raw["split"] == "test_ood")[0][:max_ood]
    q2b_idx = np.where(
        (ds_raw["split"] == "q2b_holdout") & (ds_raw["source_tag"] == "q2b_holdout_bench")
    )[0]
    sel = np.concatenate([ood_idx, q2b_idx])
    acc_all, q_out_all, _, _ = eval_quantized_python(q, all_flat, all_off)

    out_bin = Path(out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as f:
        f.write(struct.pack("<II", 0x53484E55, int(sel.size)))
        for idx in sel:
            i = int(idx)
            f.write(struct.pack("<i", int(ds_raw["r0"][i])))
            f.write(np.ascontiguousarray(ds_raw["masks4bp"][i], dtype=np.uint8).tobytes())
            f.write(np.ascontiguousarray(acc_all[i], dtype=np.int16).tobytes())
            f.write(np.ascontiguousarray(q_out_all[i], dtype=np.int32).tobytes())
    return int(sel.size)


# ============================================================================
# CarryFormer v1 -> SHA-NNUE-CF Distillation Objective & Training Loop
# ============================================================================
def _smooth_l1(pred: jnp.ndarray, tgt: jnp.ndarray, beta: float = 0.35) -> jnp.ndarray:
    diff = jnp.abs(pred - tgt)
    return jnp.mean(jnp.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta))


def _bce_with_logits(logits: jnp.ndarray, targets: jnp.ndarray, pos_weight: float = 1.0) -> jnp.ndarray:
    # Numerically stable weighted BCE with soft targets in [0, 1]
    pw = jnp.float32(pos_weight)
    pos_term = targets * pw * jax.nn.softplus(-logits)
    neg_term = (1.0 - targets) * jax.nn.softplus(logits)
    return jnp.mean(pos_term + neg_term)


def _pairwise_rank_loss_jax(
    pred: jnp.ndarray,
    target: jnp.ndarray,
    sched: jnp.ndarray,
    min_diff: float = 0.25,
) -> jnp.ndarray:
    diff_t = target[:, None] - target[None, :]
    diff_p = pred[:, None] - pred[None, :]
    same_s = (sched[:, None] == sched[None, :]).astype(jnp.float32)
    valid_same = (diff_t >= min_diff).astype(jnp.float32) * same_s
    valid_any = (diff_t >= max(min_diff, 0.50)).astype(jnp.float32)
    use_same = jnp.sum(valid_same) > 0.5
    w = jnp.where(use_same, valid_same, valid_any)
    return jnp.sum(jax.nn.softplus(-1.5 * diff_p) * w) / jnp.maximum(jnp.sum(w), 1.0)


def _zscore_from_stats(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return np.clip((x - mu) / max(sd, 1e-4), -4.0, 4.0).astype(np.float32)


def run_nnue_distillation(
    teacher_ckpt: str,
    dataset_path: Optional[Path],
    out_dir: Path,
    epochs: int = 35,
    syn_pairs: int = 6000,
    max_emp_teacher_extract: int = 0,
    teacher_batch_size: int = 64,
    batch_emp: int = 64,
    batch_syn: int = 128,
    dtype_str: str = "bf16",
    k_eval: int = 0,
    seed: int = 2026,
    max_minutes: float = 10.0,
    export_hpp_path: Optional[Path] = None,
    preloaded_teacher: Optional[Tuple[Dict[str, jnp.ndarray], Dict[str, Any], Dict[str, Any], str]] = None,
) -> Dict[str, Any]:
    """Distill CarryFormer v1 (`head_phys` + `-masked_nll`) -> `138 ns` `SHA-NNUE-CF`."""
    t_start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    compute_dtype = jnp.bfloat16 if dtype_str == "bf16" else jnp.float32
    devices = jax.local_devices()
    n_dev = len(devices)
    t_bs = max(n_dev, (int(teacher_batch_size) // n_dev) * n_dev)

    # 1. Load frozen CarryFormer v1 Teacher
    if preloaded_teacher is not None:
        teacher_params_host, teacher_cfg, teacher_meta, teacher_src = preloaded_teacher
    else:
        ckpt_local = dwc3.fetch_checkpoint_if_gcs(teacher_ckpt, out_dir / "_ckpt_cache")
        teacher_params_host, teacher_cfg, teacher_meta = cm.load_carryformer_checkpoint(ckpt_local)
        teacher_src = str(teacher_ckpt or ckpt_local)
    teacher_n_params = cm.count_params(teacher_params_host)
    teacher_stage = str(teacher_meta.get("stage", "stage1_pretrain"))

    # 2. Load READ-ONLY survival_dataset.npz (strict zero-leakage splits!)
    ds_p = dwc3.resolve_asset_path(
        dataset_path,
        "survival_dataset.npz",
        ("tpu_trail_survival_oracle", "survival_dataset.npz"),
    )
    if ds_p is None:
        raise FileNotFoundError("Could not locate read-only survival_dataset.npz")
    with np.load(ds_p, allow_pickle=False) as z:
        ds_raw = {k: np.array(z[k]) for k in z.files}
    ds40 = cd.load_survival_dataset_40(ds_p)

    train_ids = np.where(ds_raw["split"] == "train")[0]
    val_ids = np.where(ds_raw["split"] == "val")[0]
    uniq_s = sorted(set(str(x) for x in ds_raw["schedule_id"]))
    s_map = {s: i for i, s in enumerate(uniq_s)}
    sched_int = np.array([s_map[str(x)] for x in ds_raw["schedule_id"]], dtype=np.int32)

    print("=" * 78, flush=True)
    print(f" CarryFormer v1 -> 138 ns SHA-NNUE-CF Distillation (Pure JAX+Optax, A-lite safe)", flush=True)
    print(f" Teacher : {teacher_src} ({teacher_n_params/1e6:.2f}M, stage={teacher_stage})", flush=True)
    print(f" Dataset : train={train_ids.size}, val={val_ids.size}, blind_ood={int((ds_raw['split']=='test_ood').sum())}, Q2b86={int(ds40['is_q2b_signed_86'].sum())}", flush=True)
    print(f" Synth   : {2 * syn_pairs:,} Dual-View 5-26R Real/Chimera boards (50% signed / 50% open, R<=38)", flush=True)
    print("=" * 78, flush=True)

    # 3. Extract bit-exact SHA-NNUE sparse features for all 2,521 empirical trails
    t_fe0 = time.perf_counter()
    all_flat, all_off, all_base_pad, all_x_ctx = extract_features_csr_and_dense(
        ds_raw["masks4bp"], ds_raw["r0"], enable_ctx=True
    )
    print(
        f"[NNUE FEAT] Empirical {all_off.size:,} trails -> {all_flat.size:,} active feats "
        f"(avg {all_flat.size / max(1, all_off.size):.1f}/trail) in {time.perf_counter() - t_fe0:.2f}s",
        flush=True,
    )

    # 4. Generate Dual-View 5-26R Real/Chimera trajectories (`open_view_prob=0.50` covers BOTH Q2b signed & open!)
    syn = dwc3.generate_mixed_chimera_bank(
        n_pairs=syn_pairs, seed=seed + 505, open_view_prob=0.50, r_min=18, r_max=cd.MAX_SYNTH_ROUNDS
    )
    syn_mk16, _, _ = dwc3.slice_40_to_window16(syn["masks4bp"], syn["cavity_mask"], syn["r0"])
    _, _, syn_base_pad, syn_x_ctx = extract_features_csr_and_dense(syn_mk16, syn["r0"], enable_ctx=True)
    n_syn = int(syn_mk16.shape[0])

    # 5. Extract frozen CarryFormer v1 `head_phys` (`logit_real`, `round_blame_lse`) + `-masked_nll`
    #    ONLY on `train` split + synthetic bank (NEVER touches val, test_ood, or q2b_holdout!)
    mesh = Mesh(np.array(devices), ("data",))
    replicated = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))
    teacher_params = jax.device_put(teacher_params_host, replicated)
    teacher_fwd_jit = dwc3.build_teacher_eval_fn(
        teacher_cfg, compute_dtype=compute_dtype, k_eval=k_eval,
        replicated_sharding=replicated, data_sharding=data_sharding,
    )

    t_ext0 = time.perf_counter()
    # In fast local smoke tests (`max_emp_teacher_extract > 0`), extract teacher signals on a train subset
    # and mark `has_cf_teacher` cleanly so smoke tests finish in seconds on CPU while full TPU extracts all 1,550!
    if max_emp_teacher_extract > 0 and train_ids.size > max_emp_teacher_extract:
        rng_sub = np.random.default_rng(seed + 88)
        emp_t_ids = np.sort(rng_sub.choice(train_ids, size=max_emp_teacher_extract, replace=False))
    else:
        emp_t_ids = train_ids

    emp_cf = dwc3.run_teacher_bank_extraction(
        teacher_fwd_jit, teacher_params,
        ds40["masks4bp"][emp_t_ids], ds40["valid_round"][emp_t_ids],
        ds40["cavity_mask"][emp_t_ids], ds40["span_mask"][emp_t_ids],
        ds40["r0"][emp_t_ids],
        batch_size=t_bs, n_devices=n_dev, data_sharding=data_sharding,
        compute_masked_nll=True, store_tgt13_fp16=True,
    )
    syn_cf = dwc3.run_teacher_bank_extraction(
        teacher_fwd_jit, teacher_params,
        syn["masks4bp"], syn["valid_round"], syn["cavity_mask"],
        syn["span_mask"], syn["r0"],
        batch_size=t_bs, n_devices=n_dev, data_sharding=data_sharding,
        compute_masked_nll=True, store_tgt13_fp16=True,
    )
    t_ext = time.perf_counter() - t_ext0
    print(
        f"[CF TEACHER] Extracted head_phys + (-masked_nll) for emp_train={emp_t_ids.size} + "
        f"synth={n_syn} boards in {t_ext:.2f}s",
        flush=True,
    )

    # Fit z-score normalization statistics STRICTLY on `emp_t_ids` + `syn` (ZERO holdout leakage!)
    def _build_cf_targets(cf_dict: Dict[str, np.ndarray], stats: Dict[str, Tuple[float, float]], y_mu: float, y_sd: float):
        z_lr = _zscore_from_stats(cf_dict["logit_real"], *stats["logit_real"])
        z_bl = _zscore_from_stats(-cf_dict["round_blame_lse"], *stats["neg_blame"])
        z_nll = _zscore_from_stats(-cf_dict["masked_nll"], *stats["neg_nll"])
        comp = 0.45 * z_lr + 0.25 * z_bl + 0.30 * z_nll  # higher = more carry-realizable!
        t_surv = np.clip(y_mu + 0.85 * y_sd * comp, 0.25, 4.95).astype(np.float32)
        t_dead = _sigmoid_np(-1.25 * comp).astype(np.float32)
        t_real = _sigmoid_np(cf_dict["logit_real"]).astype(np.float32)
        return t_surv, t_dead, t_real

    y_log_all = ds_raw["y_log_confl"].astype(np.float32)
    y_dead_all = (1 - ds_raw["y_deep_or_sat"]).astype(np.float32)
    y_sat_all = ds_raw["y_sat"].astype(np.float32)
    y_mu = float(np.mean(y_log_all[train_ids]))
    y_sd = float(np.std(y_log_all[train_ids]))

    emp_stats = {
        "logit_real": (float(np.mean(emp_cf["logit_real"])), float(np.std(emp_cf["logit_real"]))),
        "neg_blame": (float(np.mean(-emp_cf["round_blame_lse"])), float(np.std(-emp_cf["round_blame_lse"]))),
        "neg_nll": (float(np.mean(-emp_cf["masked_nll"])), float(np.std(-emp_cf["masked_nll"]))),
    }
    syn_stats = {
        "logit_real": (float(np.mean(syn_cf["logit_real"])), float(np.std(syn_cf["logit_real"]))),
        "neg_blame": (float(np.mean(-syn_cf["round_blame_lse"])), float(np.std(-syn_cf["round_blame_lse"]))),
        "neg_nll": (float(np.mean(-syn_cf["masked_nll"])), float(np.std(-syn_cf["masked_nll"]))),
    }

    emp_cf_surv_sub, emp_cf_dead_sub, emp_cf_real_sub = _build_cf_targets(emp_cf, emp_stats, y_mu, y_sd)
    emp_cf_surv = y_log_all.copy()
    emp_cf_dead = y_dead_all.copy()
    emp_cf_real = y_sat_all.copy()
    emp_has_cf = np.zeros(ds_raw["r0"].shape[0], dtype=np.float32)
    emp_cf_surv[emp_t_ids] = emp_cf_surv_sub
    emp_cf_dead[emp_t_ids] = emp_cf_dead_sub
    emp_cf_real[emp_t_ids] = emp_cf_real_sub
    emp_has_cf[emp_t_ids] = 1.0

    syn_cf_surv, syn_cf_dead, syn_cf_real = _build_cf_targets(syn_cf, syn_stats, y_mu, y_sd)
    syn_is_real = (syn["label"] == 1).astype(np.float32)
    # Blend CarryFormer physics teacher with exact Real/Chimera ground truth
    syn_y_log = np.clip(0.55 * syn_cf_surv + 0.45 * np.where(syn_is_real > 0.5, 4.55, 1.25), 0.25, 4.95).astype(np.float32)
    syn_y_dead = np.clip(0.55 * syn_cf_dead + 0.45 * (1.0 - syn_is_real), 0.0, 1.0).astype(np.float32)
    syn_y_sat = np.clip(0.50 * syn_cf_real + 0.50 * syn_is_real, 0.0, 1.0).astype(np.float32)

    # 6. Train SHA-NNUE-CF in pure JAX + Optax (fast on CPU AND TPU!)
    params = init_nnue_params(seed=seed + 42)
    steps_per_ep = max(1, int(math.ceil(train_ids.size / float(batch_emp))))
    total_steps = max(1, int(epochs) * steps_per_ep)

    lr_sched = optax.cosine_decay_schedule(init_value=1.0, decay_steps=total_steps, alpha=0.05)

    def _param_label(p_dict):
        labels = {}
        for k in p_dict:
            if k in ("u_base", "v_base"):
                labels[k] = "base"
            elif k == "ft_ctx":
                labels[k] = "ctx"
            elif k == "ft_b":
                labels[k] = "bias"
            else:
                labels[k] = "head"
        return labels

    tx = optax.chain(
        optax.clip_by_global_norm(1.5),
        optax.multi_transform(
            {
                "base": optax.adamw(learning_rate=lambda s: 8.0e-4 * lr_sched(s), weight_decay=1.0e-2),
                "ctx": optax.adamw(learning_rate=lambda s: 4.0e-4 * lr_sched(s), weight_decay=5.0e-3),
                "bias": optax.adamw(learning_rate=lambda s: 1.0e-3 * lr_sched(s), weight_decay=0.0),
                "head": optax.adamw(learning_rate=lambda s: 2.5e-3 * lr_sched(s), weight_decay=3.0e-3),
            },
            _param_label(params),
        ),
    )
    opt_state = tx.init(params)

    @jax.jit
    def _nnue_step(p, ost, rng_k, e_base, e_ctx, e_ylog, e_ydead, e_ysat, e_sch, e_cf_s, e_cf_d, e_cf_r, e_has_cf,
                   s_base, s_ctx, s_ylog, s_ydead, s_ysat):
        r_e, r_s = jax.random.split(rng_k)

        def _lfn(pp):
            out_e, acc_e = nnue_forward_jax(pp, e_base, e_ctx, rng=r_e, feat_dropout=0.15)
            loss_reg = _smooth_l1(out_e[:, 0], e_ylog, beta=0.35)
            loss_rk = _pairwise_rank_loss_jax(out_e[:, 0], e_ylog, e_sch, min_diff=0.25)

            # Soft CarryFormer teacher distillation on empirical train boards
            w_cf = jnp.mean(e_has_cf)
            cf_diff = jnp.abs(out_e[:, 0] - e_cf_s)
            cf_hub = jnp.where(cf_diff < 0.40, 0.5 * cf_diff * cf_diff / 0.40, cf_diff - 0.20)
            loss_cf_reg = jnp.sum(cf_hub * e_has_cf) / jnp.maximum(jnp.sum(e_has_cf), 1.0)
            loss_cf_rk = _pairwise_rank_loss_jax(out_e[:, 0], e_cf_s, e_sch, min_diff=0.25) * w_cf

            t_dead_blend = jnp.where(e_has_cf > 0.5, 0.65 * e_ydead + 0.35 * e_cf_d, e_ydead)
            loss_dead = _bce_with_logits(out_e[:, 1], t_dead_blend, pos_weight=1.0)
            loss_sat = _bce_with_logits(out_e[:, 2], e_ysat, pos_weight=3.0) + 0.15 * w_cf * _bce_with_logits(
                out_e[:, 2], e_cf_r, pos_weight=1.0
            )
            loss_acc_e = 0.15 * jnp.mean(jax.nn.relu(jnp.abs(acc_e) - 1.10) ** 2)

            loss_e = (
                1.00 * loss_reg
                + 0.65 * loss_rk
                + 0.35 * loss_cf_reg
                + 0.25 * loss_cf_rk
                + 0.55 * loss_dead
                + 0.40 * loss_sat
                + loss_acc_e
            )

            # Synthetic 5-26R Dual-View Real/Chimera CarryFormer physics distillation!
            out_s, acc_s = nnue_forward_jax(pp, s_base, s_ctx, rng=r_s, feat_dropout=0.12)
            s_sch = jnp.zeros((s_base.shape[0],), dtype=jnp.int32)
            loss_s = (
                0.55 * _smooth_l1(out_s[:, 0], s_ylog, beta=0.40)
                + 0.50 * _pairwise_rank_loss_jax(out_s[:, 0], s_ylog, s_sch, min_diff=0.35)
                + 0.45 * _bce_with_logits(out_s[:, 1], s_ydead, pos_weight=1.0)
                + 0.25 * _bce_with_logits(out_s[:, 2], s_ysat, pos_weight=1.0)
                + 0.15 * jnp.mean(jax.nn.relu(jnp.abs(acc_s) - 1.10) ** 2)
            )
            tot = loss_e + 0.30 * loss_s
            return tot, {"loss": tot, "loss_e": loss_e, "loss_s": loss_s}

        (_, met), grads = jax.value_and_grad(_lfn, has_aux=True)(p)
        updates, new_ost = tx.update(grads, ost, p)
        new_p = clamp_nnue_qat_params(optax.apply_updates(p, updates))
        return new_p, new_ost, met

    @jax.jit
    def _nnue_eval_batch(p, bp, xc):
        out, _ = nnue_forward_jax(p, bp, xc, rng=None, feat_dropout=0.0)
        return out

    def _eval_batched(p, bp_np, xc_np, bs_ev: int = 256) -> np.ndarray:
        N = int(bp_np.shape[0])
        out = np.empty((N, OUT_DIM), dtype=np.float32)
        for st in range(0, N, bs_ev):
            en = min(N, st + bs_ev)
            out[st:en] = np.asarray(
                _nnue_eval_batch(p, jnp.asarray(bp_np[st:en]), jnp.asarray(xc_np[st:en]))
            )
        return out

    val_bp = all_base_pad[val_ids]
    val_xc = all_x_ctx[val_ids]
    val_y_log = y_log_all[val_ids]
    val_y_d10 = ds_raw["y_deep_or_sat"][val_ids]

    rng_np = np.random.default_rng(seed + 909)
    rng_jax = jax.random.PRNGKey(seed + 911)
    best_val_score = -1e9
    best_params = jax.tree_util.tree_map(lambda x: np.array(jax.device_get(x)), params)
    best_ep = 0
    ep_history: List[Dict[str, Any]] = []

    for ep in range(1, int(epochs) + 1):
        perm = rng_np.permutation(train_ids)
        ep_losses: List[float] = []
        for b0 in range(0, perm.size, int(batch_emp)):
            be = perm[b0 : b0 + int(batch_emp)]
            if be.size < int(batch_emp):
                # Pad tail cleanly so JIT shape stays constant (zero recompilation!)
                pad_n = int(batch_emp) - int(be.size)
                be = np.concatenate([be, rng_np.choice(train_ids, size=pad_n, replace=True)])
            bs_idx = rng_np.integers(0, n_syn, size=int(batch_syn))
            rng_jax, step_k = jax.random.split(rng_jax)
            params, opt_state, met = _nnue_step(
                params, opt_state, step_k,
                jnp.asarray(all_base_pad[be]),
                jnp.asarray(all_x_ctx[be]),
                jnp.asarray(y_log_all[be]),
                jnp.asarray(y_dead_all[be]),
                jnp.asarray(y_sat_all[be]),
                jnp.asarray(sched_int[be]),
                jnp.asarray(emp_cf_surv[be]),
                jnp.asarray(emp_cf_dead[be]),
                jnp.asarray(emp_cf_real[be]),
                jnp.asarray(emp_has_cf[be]),
                jnp.asarray(syn_base_pad[bs_idx]),
                jnp.asarray(syn_x_ctx[bs_idx]),
                jnp.asarray(syn_y_log[bs_idx]),
                jnp.asarray(syn_y_dead[bs_idx]),
                jnp.asarray(syn_y_sat[bs_idx]),
            )
            lv = float(jax.device_get(met["loss"]))
            if not math.isfinite(lv):
                raise RuntimeError(f"Non-finite SHA-NNUE-CF loss at epoch {ep}: {lv}")
            ep_losses.append(lv)

        # Strictly select on `val` (ZERO peeking at test_ood or Q2b86!)
        vo = _eval_batched(params, val_bp, val_xc)
        val_rho = eval_metrics.spearman_rho(val_y_log, vo[:, 0])
        val_auc = eval_metrics.roc_auc_score_np(val_y_d10, 1.0 - _sigmoid_np(vo[:, 1])) or 0.5
        val_reg_auc = eval_metrics.roc_auc_score_np(val_y_d10, vo[:, 0]) or 0.5
        val_comb = 0.50 * val_rho + 0.25 * val_auc + 0.25 * val_reg_auc
        if val_comb > best_val_score:
            best_val_score = val_comb
            best_ep = ep
            best_params = jax.tree_util.tree_map(lambda x: np.array(jax.device_get(x)), params)

        el_s = time.perf_counter() - t_start
        ep_row = {
            "epoch": ep,
            "elapsed_s": round(el_s, 2),
            "train_loss": round(float(np.mean(ep_losses)), 5),
            "val_rho": round(val_rho, 4),
            "val_auc10k": round(val_auc, 4),
            "val_comb": round(val_comb, 4),
        }
        ep_history.append(ep_row)
        if ep == 1 or ep % 5 == 0 or ep == int(epochs):
            print(
                f"  [nnue-cf ep {ep:3d}/{epochs}] t={el_s:5.1f}s | loss={ep_row['train_loss']:.4f} | "
                f"VAL rho={val_rho:.4f} auc10k={val_auc:.4f} (best_ep={best_ep})",
                flush=True,
            )
        if (el_s / 60.0) >= float(max_minutes):
            print(f"[NNUE-CF STOP] Time budget {max_minutes}m reached at ep {ep}.", flush=True)
            break

    # 7. Evaluate best checkpoint (both FP32 and 0-LSB quantized INT16/INT8) strictly blind!
    best_p_jax = {k: jnp.asarray(v) for k, v in best_params.items()}
    float_np = _eval_batched(best_p_jax, all_base_pad, all_x_ctx)
    float_metrics = evaluate_all_splits(ds_raw, float_np)

    q = quantize_nnue_params(best_params)
    _, _, q_raw_f, max_abs_acc = eval_quantized_python(q, all_flat, all_off)
    quant_metrics = evaluate_all_splits(ds_raw, q_raw_f)
    mean_q_err = float(np.mean(np.abs(float_np - q_raw_f)))
    max_q_err = float(np.max(np.abs(float_np - q_raw_f)))

    variant_name = f"carryformer_{teacher_stage}_nnue_cf"
    hpp_out = Path(export_hpp_path) if export_hpp_path is not None else (out_dir / "sha_nnue_cf_weights.hpp")
    hdr_rep = export_nnue_cf_header(
        q,
        hpp_out,
        variant_name=variant_name,
        banner_note=f"Teacher: {teacher_src} ({teacher_n_params/1e6:.2f}M) | best_ep={best_ep}/{epochs}",
    )
    parity_bin = out_dir / "sha_nnue_cf_parity.bin"
    n_parity = export_parity_vectors(ds_raw, q, all_flat, all_off, parity_bin)

    qm_val = quant_metrics["val"]
    qm_ood = quant_metrics["test_ood"]
    qm_q2b = quant_metrics["q2b_signed_86"]
    print(
        f"[SHA-NNUE-CF DONE] best_ep={best_ep}/{len(ep_history)} | "
        f"VAL rho={qm_val['spearman_rho']:.4f} | "
        f"BLIND test_ood rho={qm_ood['spearman_rho']:.4f} inSch={qm_ood['mean_within_schedule_rho']} "
        f"SAT_AUC={qm_ood['auc_sat_head']} AUC2k={qm_ood['auc_deep2k_from_reg']} | "
        f"BLIND Q2b86 rho={qm_q2b['spearman_rho']:.4f} HeroAUC(reg)={qm_q2b['auc_hero3_vs_45_DM_reg']} "
        f"HeroAUC(head)={qm_q2b['auc_hero3_vs_45_DM_head']} | "
        f"max|acc|={max_abs_acc}/32767 q_mae={mean_q_err:.5f} | hdr={hdr_rep['header_kib']} KiB",
        flush=True,
    )

    summary = {
        "track": "sha_nnue_cf_from_carryformer",
        "safety_policy": "A-lite safe restart/abandon triggering ONLY (ZERO unsound pruning!)",
        "teacher_source": teacher_src,
        "teacher_stage": teacher_stage,
        "teacher_params": teacher_n_params,
        "epochs_completed": len(ep_history),
        "best_epoch": best_ep,
        "emp_teacher_extracted": int(emp_t_ids.size),
        "syn_teacher_extracted": int(n_syn),
        "teacher_extract_s": round(t_ext, 2),
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "max_abs_acc_i16": int(max_abs_acc),
        "float_vs_quant_mae": round(mean_q_err, 5),
        "float_vs_quant_max_abs": round(max_q_err, 5),
        "export_hpp": hdr_rep,
        "parity_vectors_bin": str(parity_bin),
        "parity_vectors_count": n_parity,
        "float_metrics": float_metrics,
        "quant_metrics": quant_metrics,
        "history": ep_history,
    }
    (out_dir / "sha_nnue_cf_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill CarryFormer v1 -> 138 ns SHA-NNUE-CF (sha_nnue_cf_weights.hpp).")
    ap.add_argument("--teacher-ckpt", type=str, default="", help="Local path or gs:// CarryFormer v1 .npz")
    ap.add_argument("--dataset", type=Path, default=None, help="Read-only survival_dataset.npz path")
    ap.add_argument("--out-dir", type=Path, default=HERE / "nnue_cf_distill_out")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--syn-pairs", type=int, default=6000)
    ap.add_argument("--max-emp-teacher", type=int, default=0, help="0 = extract all 1,550 train boards")
    ap.add_argument("--teacher-batch-size", type=int, default=64)
    ap.add_argument("--batch-emp", type=int, default=64)
    ap.add_argument("--batch-syn", type=int, default=128)
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--k-eval", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-minutes", type=float, default=10.0)
    ap.add_argument("--export-hpp", type=Path, default=None)
    args = ap.parse_args()

    run_nnue_distillation(
        teacher_ckpt=args.teacher_ckpt,
        dataset_path=args.dataset,
        out_dir=args.out_dir,
        epochs=args.epochs,
        syn_pairs=args.syn_pairs,
        max_emp_teacher_extract=args.max_emp_teacher,
        teacher_batch_size=args.teacher_batch_size,
        batch_emp=args.batch_emp,
        batch_syn=args.batch_syn,
        dtype_str=args.dtype,
        k_eval=args.k_eval,
        seed=args.seed,
        max_minutes=args.max_minutes,
        export_hpp_path=args.export_hpp,
    )


if __name__ == "__main__":
    main()
