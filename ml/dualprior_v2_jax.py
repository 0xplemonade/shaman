#!/usr/bin/env python3
"""
dualprior_v2_jax.py — Self-Contained JAX 0.6.2+ `DualPrior v2` Model, Checkpoint I/O,
Multilinear FIPS-180-4 Parity Loss, and Exact On-Device Pure-JAX Carry-Belief Engine.

CRITICAL CLOUD TPU `v2-alpha-tpuv6e` (Python 3.10, JAX 0.6.2) COMPLIANCE:
  - Every `jnp.matmul` and `lax.conv_general_dilated` on `compute_dtype` (BF16) uses
    `preferred_element_type=compute_dtype` (NEVER `jnp.float32`, which crashes backward
    VJP in JAX 0.6.2!) followed immediately by `.astype(jnp.float32)` for norms, biases,
    softmax, output heads, log-odds fusion, KL divergence, and losses.
  - Pure-JAX `phi_carry_belief_jax` and `compute_static_spectral_jax` run 100% on-chip
    inside `jax.jit` (ZERO host-TPU sync during multi-step diffusion rollouts!) while
    maintaining bit-exact parity (`max |Δ| < 1e-5`) with `gen_multiround_dataset.cpp`!
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import jax
import jax.lax as lax
import jax.numpy as jnp

# ============================================================================
# Scale Presets (100% Compatible with DualPrior v2 .npz/.pt Checkpoints!)
# ============================================================================
SCALE_PRESETS: Dict[str, Dict[str, Any]] = {
    "tiny": {
        "prior_channels": 19,
        "phi_channels": 28,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 4,
        "stem_ch": 32,
        "dropout": 0.05,
        "patch_t": 2,
        "patch_b": 4,
        "default_lr": 1.0e-3,
        "default_bs": 32,
    },
    "med": {
        "prior_channels": 19,
        "phi_channels": 28,
        "d_model": 384,
        "n_heads": 6,
        "n_layers": 6,
        "stem_ch": 48,
        "dropout": 0.05,
        "patch_t": 2,
        "patch_b": 4,
        "default_lr": 6.0e-4,
        "default_bs": 256,
    },
    "large": {
        "prior_channels": 19,
        "phi_channels": 28,
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 8,
        "stem_ch": 64,
        "dropout": 0.05,
        "patch_t": 2,
        "patch_b": 4,
        "default_lr": 4.5e-4,
        "default_bs": 256,
    },
}

_ALLOWED_NP = np.zeros((16, 4), dtype=np.bool_)
for _m in range(1, 16):
    for _v in range(4):
        _ALLOWED_NP[_m, _v] = bool((_m >> _v) & 1)
_ALLOWED_NP[0] = True
ALLOWED_JNP = jnp.asarray(_ALLOWED_NP)
STATE_TO_D3_JNP = jnp.asarray([0, 1, 2, 0], dtype=jnp.int32)


# ============================================================================
# Precomputed Exact Transition Tables for Pure-JAX On-Device Carry-Belief Engine
# ============================================================================
def _build_carry_tables() -> Dict[str, jnp.ndarray]:
    # Maj(a,b,c) and Ch(e,f,g) 4-state lookup tables: (4, 4, 4, 4)
    maj = np.zeros((4, 4, 4, 4), dtype=np.float32)
    ch = np.zeros((4, 4, 4, 4), dtype=np.float32)
    for i in range(4):
        iL, iR = (i >> 1) & 1, i & 1
        for j in range(4):
            jL, jR = (j >> 1) & 1, j & 1
            for k in range(4):
                kL, kR = (k >> 1) & 1, k & 1
                mL = (iL & jL) ^ (iL & kL) ^ (jL & kL)
                mR = (iR & jR) ^ (iR & kR) ^ (jR & kR)
                maj[i, j, k, (mL << 1) | mR] = 1.0
                cL = (iL & jL) ^ ((1 - iL) & kL)
                cR = (iR & jR) ^ ((1 - iR) & kR)
                ch[i, j, k, (cL << 1) | cR] = 1.0

    # chain_add2: (4*4*4, 8) mapping (c, x, y) -> [zb(4), npc(4)]
    add2_zc = np.zeros((64, 8), dtype=np.float32)
    sub2_zb = np.zeros((64, 8), dtype=np.float32)
    for c in range(4):
        cL, cR = (c >> 1) & 1, c & 1
        for x in range(4):
            xL, xR = (x >> 1) & 1, x & 1
            for y in range(4):
                yL, yR = (y >> 1) & 1, y & 1
                idx = (c * 4 + x) * 4 + y
                sL = cL + xL + yL
                sR = cR + xR + yR
                add2_zc[idx, ((sL & 1) << 1) | (sR & 1)] = 1.0
                add2_zc[idx, 4 + (((sL >> 1) << 1) | (sR >> 1))] = 1.0

                dL = xL - yL - cL
                dR = xR - yR - cR
                sub2_zb[idx, ((dL & 1) << 1) | (dR & 1)] = 1.0
                sub2_zb[idx, 4 + (((1 if dL < 0 else 0) << 1) | (1 if dR < 0 else 0))] = 1.0

    # Separable 1D lane transition tables for chain_add3: c in 0..2, s in 0..3 -> z in 0..1, nc in 0..2
    add3_1d = np.zeros((3, 4, 2, 3), dtype=np.float32)
    for c in range(3):
        for s in range(4):
            v = c + s
            add3_1d[c, s, v & 1, v >> 1] = 1.0

    # Separable 1D lane transition table for chain_add_sub: ci in 0..2 (c=ci-1), di in 0..3 (d=di-1) -> z in 0..1, nci in 0..2
    addsub_1d = np.zeros((3, 4, 2, 3), dtype=np.float32)
    for ci in range(3):
        c = ci - 1
        for di in range(4):
            d = di - 1
            s = c + d
            z = s & 1
            nc = (s - z) >> 1
            addsub_1d[ci, di, z, nc + 1] = 1.0

    # Separable 1D lane transition table for chain_add5k: kb in 0..1, c in 0..4, s in 0..4 -> z in 0..1, nc in 0..4
    add5k_1d = np.zeros((2, 5, 5, 2, 5), dtype=np.float32)
    for kb in range(2):
        for c in range(5):
            for s in range(5):
                v = c + s + kb
                add5k_1d[kb, c, s, v & 1, v >> 1] = 1.0

    # Separable 1D lane transition table for chain_sub4k: kb in 0..1, b in 0..4, t in 0..1, s in 0..3 -> z in 0..1, nb in 0..4
    sub4k_1d = np.zeros((2, 5, 2, 4, 2, 5), dtype=np.float32)
    for kb in range(2):
        for br in range(5):
            for t in range(2):
                for s in range(4):
                    d = t - (s + kb) - br
                    z = d & 1
                    nb = (z - d) >> 1
                    sub4k_1d[kb, br, t, s, z, nb] = 1.0

    # Static Z_32 Fourier-Null spectral filter matrix (exact mirror of gen_multiround_dataset.cpp::SpecFilterTable)
    gain_wt = np.zeros(17, dtype=np.float64)
    r0_rot = (2, 13, 22)
    r1_rot = (6, 11, 25)
    for w in range(17):
        def _g(rots):
            ang = -2.0 * math.pi * w * np.asarray(rots, dtype=np.float64) / 32.0
            return math.hypot(float(np.cos(ang).sum()), float(np.sin(ang).sum()))
        gj = 0.5 if w == 0 else _g(r0_rot) * _g(r1_rot)
        wt = 1.0 / (gj * gj + 0.10)
        if w == 1 or w == 4:
            wt *= 2.0
        gain_wt[w] = wt
    b_grid = np.arange(32, dtype=np.float64)
    diff = b_grid[:, None] - b_grid[None, :]
    M = np.full((32, 32), gain_wt[0] / 32.0, dtype=np.float64)
    for w in range(1, 16):
        M += (2.0 / 32.0) * gain_wt[w] * np.cos(2.0 * math.pi * w * diff / 32.0)
    M += (1.0 / 32.0) * gain_wt[16] * np.cos(2.0 * math.pi * 16 * diff / 32.0)
    M = (M / (np.max(np.abs(M)) + 1e-8)).astype(np.float32)

    return {
        "maj": jnp.asarray(maj),
        "ch": jnp.asarray(ch),
        "add2_zc": jnp.asarray(add2_zc),
        "sub2_zb": jnp.asarray(sub2_zb),
        "add3_1d": jnp.asarray(add3_1d),
        "addsub_1d": jnp.asarray(addsub_1d),
        "add5k_1d": jnp.asarray(add5k_1d),
        "sub4k_1d": jnp.asarray(sub4k_1d),
        "spec_M": jnp.asarray(M),
    }


_CARRY_T = _build_carry_tables()


def _dist_xor2(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return jnp.stack([
        a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2] + a[..., 3] * b[..., 3],
        a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0] + a[..., 2] * b[..., 3] + a[..., 3] * b[..., 2],
        a[..., 0] * b[..., 2] + a[..., 1] * b[..., 3] + a[..., 2] * b[..., 0] + a[..., 3] * b[..., 1],
        a[..., 0] * b[..., 3] + a[..., 1] * b[..., 2] + a[..., 2] * b[..., 1] + a[..., 3] * b[..., 0],
    ], axis=-1)


def _dist_s0(A: jnp.ndarray) -> jnp.ndarray:
    return _dist_xor2(_dist_xor2(jnp.roll(A, -2, axis=-2), jnp.roll(A, -13, axis=-2)), jnp.roll(A, -22, axis=-2))


def _dist_s1(E: jnp.ndarray) -> jnp.ndarray:
    return _dist_xor2(_dist_xor2(jnp.roll(E, -6, axis=-2), jnp.roll(E, -11, axis=-2)), jnp.roll(E, -25, axis=-2))


def _dist_maj(A1: jnp.ndarray, A2: jnp.ndarray, A3: jnp.ndarray) -> jnp.ndarray:
    return jnp.einsum("...i,...j,...k,ijkl->...l", A1, A2, A3, _CARRY_T["maj"])


def _dist_ch(E1: jnp.ndarray, E2: jnp.ndarray, E3: jnp.ndarray) -> jnp.ndarray:
    return jnp.einsum("...i,...j,...k,ijkl->...l", E1, E2, E3, _CARRY_T["ch"])


def _add_term_2d_jax(t: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
    """t: (..., M, M), d: (..., 4) -> (..., M+1, M+1)."""
    M = t.shape[-1]
    out = jnp.zeros(t.shape[:-2] + (M + 1, M + 1), dtype=jnp.float32)
    out = out.at[..., :M, :M].add(t * d[..., 0:1, None])
    out = out.at[..., :M, 1:].add(t * d[..., 1:2, None])
    out = out.at[..., 1:, :M].add(t * d[..., 2:3, None])
    out = out.at[..., 1:, 1:].add(t * d[..., 3:4, None])
    return out


def _sub_term_2d_jax(t: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
    """t: (..., 3, 3), u: (..., 4) -> (..., 4, 4) matching chain_add_sub."""
    out = jnp.zeros(t.shape[:-2] + (4, 4), dtype=jnp.float32)
    out = out.at[..., 1:, 1:].add(t * u[..., 0:1, None])
    out = out.at[..., 1:, :3].add(t * u[..., 1:2, None])
    out = out.at[..., :3, 1:].add(t * u[..., 2:3, None])
    out = out.at[..., :3, :3].add(t * u[..., 3:4, None])
    return out


def _chain_add2_jax(X: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
    """X, Y: (..., 32, 4) -> Z: (..., 32, 4)."""
    lead = X.shape[:-2]
    M = int(np.prod(lead))
    Xf = X.reshape(M, 32, 4).transpose(1, 0, 2)  # (32, M, 4)
    Yf = Y.reshape(M, 32, 4).transpose(1, 0, 2)
    mat = _CARRY_T["add2_zc"]  # (64, 8)

    def _body(pc, xy):
        xb, yb = xy
        cxy = (pc[:, :, None, None] * xb[:, None, :, None] * yb[:, None, None, :]).reshape(M, 64)
        res = jnp.matmul(cxy.astype(jnp.float32), mat, precision=lax.Precision.HIGHEST)
        return res[:, 4:], res[:, :4]

    pc0 = jnp.zeros((M, 4), dtype=jnp.float32).at[:, 0].set(1.0)
    _, Z = lax.scan(_body, pc0, (Xf, Yf))
    return Z.transpose(1, 0, 2).reshape(lead + (32, 4))


def _chain_sub2_jax(X: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
    lead = X.shape[:-2]
    M = int(np.prod(lead))
    Xf = X.reshape(M, 32, 4).transpose(1, 0, 2)
    Yf = Y.reshape(M, 32, 4).transpose(1, 0, 2)
    mat = _CARRY_T["sub2_zb"]

    def _body(pb, xy):
        xb, yb = xy
        bxy = (pb[:, :, None, None] * xb[:, None, :, None] * yb[:, None, None, :]).reshape(M, 64)
        res = jnp.matmul(bxy.astype(jnp.float32), mat, precision=lax.Precision.HIGHEST)
        return res[:, 4:], res[:, :4]

    pb0 = jnp.zeros((M, 4), dtype=jnp.float32).at[:, 0].set(1.0)
    _, Z = lax.scan(_body, pb0, (Xf, Yf))
    return Z.transpose(1, 0, 2).reshape(lead + (32, 4))


def _chain_add3_jax(X1: jnp.ndarray, X2: jnp.ndarray, X3: jnp.ndarray) -> jnp.ndarray:
    lead = X1.shape[:-2]
    M = int(np.prod(lead))
    t1 = X1.reshape(M, 32, 2, 2)
    t2 = _add_term_2d_jax(t1, X2.reshape(M, 32, 4))
    t3 = _add_term_2d_jax(t2, X3.reshape(M, 32, 4))  # (M, 32, 4, 4)
    t3_scan = t3.transpose(1, 0, 2, 3)  # (32, M, 4, 4)
    T = _CARRY_T["add3_1d"]  # (3, 4, 2, 3)

    def _body(pc, s_mat):
        # Separable L then R lane contraction (exact 2D joint transition!)
        tmp = jnp.einsum("mij,mpq,ipab->mabjq", pc, s_mat, T)  # (M, 2, 3, 3, 4)
        joint = jnp.einsum("mabjq,jqcd->macbd", tmp, T)        # (M, 2, 2, 3, 3)
        zb = jnp.sum(joint, axis=(3, 4)).reshape(M, 4)
        npc = jnp.sum(joint, axis=(1, 2))
        return npc, zb

    pc0 = jnp.zeros((M, 3, 3), dtype=jnp.float32).at[:, 0, 0].set(1.0)
    _, Z = lax.scan(_body, pc0, t3_scan)
    return Z.transpose(1, 0, 2).reshape(lead + (32, 4))


def _chain_add_sub_jax(X: jnp.ndarray, Y: jnp.ndarray, U: jnp.ndarray) -> jnp.ndarray:
    lead = X.shape[:-2]
    M = int(np.prod(lead))
    t1 = X.reshape(M, 32, 2, 2)
    t2 = _add_term_2d_jax(t1, Y.reshape(M, 32, 4))
    td = _sub_term_2d_jax(t2, U.reshape(M, 32, 4))  # (M, 32, 4, 4)
    td_scan = td.transpose(1, 0, 2, 3)
    T = _CARRY_T["addsub_1d"]  # (3, 4, 2, 3)

    def _body(pc, d_mat):
        tmp = jnp.einsum("mij,mpq,ipab->mabjq", pc, d_mat, T)
        joint = jnp.einsum("mabjq,jqcd->macbd", tmp, T)
        zb = jnp.sum(joint, axis=(3, 4)).reshape(M, 4)
        npc = jnp.sum(joint, axis=(1, 2))
        return npc, zb

    pc0 = jnp.zeros((M, 3, 3), dtype=jnp.float32).at[:, 1, 1].set(1.0)
    _, Z = lax.scan(_body, pc0, td_scan)
    return Z.transpose(1, 0, 2).reshape(lead + (32, 4))


def _chain_add5k_jax(
    X1: jnp.ndarray, X2: jnp.ndarray, X3: jnp.ndarray, X4: jnp.ndarray, Kb: jnp.ndarray
) -> jnp.ndarray:
    """Exact separable 2D carry propagation for X1 + X2 + X3 + X4 + K_bit."""
    lead = X1.shape[:-2]
    M = int(np.prod(lead))
    t1 = X1.reshape(M, 32, 2, 2)
    t2 = _add_term_2d_jax(t1, X2.reshape(M, 32, 4))
    t3 = _add_term_2d_jax(t2, X3.reshape(M, 32, 4))
    t4 = _add_term_2d_jax(t3, X4.reshape(M, 32, 4))  # (M, 32, 5, 5)
    t4_scan = t4.transpose(1, 0, 2, 3)  # (32, M, 5, 5)
    kb_scan = Kb.reshape(M, 32).transpose(1, 0).astype(jnp.int32)  # (32, M)
    T_all = _CARRY_T["add5k_1d"]  # (2, 5, 5, 2, 5)

    def _body(pc, inp):
        s_mat, k_b = inp
        Tk = T_all[k_b]  # (M, 5, 5, 2, 5)
        tmp = jnp.einsum("mij,mpq,mipab->mabjq", pc, s_mat, Tk)  # (M, 2, 5, 5, 5)
        joint = jnp.einsum("mabjq,mjqcd->macbd", tmp, Tk)        # (M, 2, 2, 5, 5)
        zb = jnp.sum(joint, axis=(3, 4)).reshape(M, 4)
        npc = jnp.sum(joint, axis=(1, 2))
        return npc, zb

    pc0 = jnp.zeros((M, 5, 5), dtype=jnp.float32).at[:, 0, 0].set(1.0)
    _, Z = lax.scan(_body, pc0, (t4_scan, kb_scan))
    return Z.transpose(1, 0, 2).reshape(lead + (32, 4))


def _chain_sub4k_jax(
    T1: jnp.ndarray, X1: jnp.ndarray, X2: jnp.ndarray, X3: jnp.ndarray, Kb: jnp.ndarray
) -> jnp.ndarray:
    """Exact separable 2D borrow propagation for T1 - (X1 + X2 + X3 + K_bit)."""
    lead = T1.shape[:-2]
    M = int(np.prod(lead))
    t1 = X1.reshape(M, 32, 2, 2)
    t2 = _add_term_2d_jax(t1, X2.reshape(M, 32, 4))
    t3 = _add_term_2d_jax(t2, X3.reshape(M, 32, 4))  # (M, 32, 4, 4)
    T1_2d = T1.reshape(M, 32, 2, 2)
    t3_scan = t3.transpose(1, 0, 2, 3)      # (32, M, 4, 4)
    T1_scan = T1_2d.transpose(1, 0, 2, 3)   # (32, M, 2, 2)
    kb_scan = Kb.reshape(M, 32).transpose(1, 0).astype(jnp.int32)
    T_all = _CARRY_T["sub4k_1d"]  # (2, 5, 2, 4, 2, 5)

    def _body(pb, inp):
        t1_b, s_mat, k_b = inp
        Tk = T_all[k_b]  # (M, 5, 2, 4, 2, 5)
        # Separable Left-then-Right lane contraction (exact 2D joint transition!)
        U1 = jnp.einsum("mij,miupab->mjupab", pb, Tk)
        U2 = jnp.einsum("mjupab,muv->mjvpab", U1, t1_b)
        U3 = jnp.einsum("mjvpab,mpq->mjvqab", U2, s_mat)
        joint = jnp.einsum("mjvqab,mjvqcd->macbd", U3, Tk)
        zb = jnp.sum(joint, axis=(3, 4)).reshape(M, 4)
        npb = jnp.sum(joint, axis=(1, 2))
        return npb, zb

    pb0 = jnp.zeros((M, 5, 5), dtype=jnp.float32).at[:, 0, 0].set(1.0)
    _, Z = lax.scan(_body, pb0, (T1_scan, t3_scan, kb_scan))
    return Z.transpose(1, 0, 2).reshape(lead + (32, 4))


def _write_centered_log_jax(p: jnp.ndarray) -> jnp.ndarray:
    lg = jnp.log(jnp.maximum(p, 0.0) + 1e-4)
    return lg - jnp.mean(lg, axis=-1, keepdims=True)


def _dist_stats_jax(p: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    pL = p[..., 2] + p[..., 3]
    pR = p[..., 1] + p[..., 3]
    eL = 2.0 * pL - 1.0
    eR = 2.0 * pR - 1.0
    eDiff = p[..., 2] - p[..., 1]
    safe_p = jnp.where(p > 1e-7, p, 1.0)
    H = -jnp.sum(jnp.where(p > 1e-7, p * jnp.log2(safe_p), 0.0), axis=-1)
    cert = jnp.clip(1.0 - 0.5 * H, 0.0, 1.0)
    return eL, eR, eDiff, cert


def _surprise_norm_jax(p: jnp.ndarray, st: jnp.ndarray) -> jnp.ndarray:
    st_safe = jnp.clip(st, 0, 3)
    ps = jnp.take_along_axis(p, st_safe[..., None], axis=-1).squeeze(-1)
    nll = -jnp.log(jnp.maximum(ps, 0.0) + 1e-4) / 9.21034
    return jnp.where(st < 4, jnp.clip(nll, 0.0, 1.0), 0.0)


def compute_static_spectral_jax(prior19: jnp.ndarray) -> jnp.ndarray:
    """Pure-JAX exact mirror of `gen_multiround_dataset.cpp::compute_static_spectral_batch_omp`.
    prior19: (B, 19, 16, 32) -> spec4: (B, 4, 16, 32).
    """
    p = prior19.astype(jnp.float32)
    sA = p[:, 2] - p[:, 1]    # (B, 16, 32)
    sE = p[:, 7] - p[:, 6]
    sW = p[:, 12] - p[:, 11]
    M = _CARRY_T["spec_M"]    # (32, 32), symmetric
    fA = jnp.matmul(sA, M.T, precision=lax.Precision.HIGHEST)
    fE = jnp.matmul(sE, M.T, precision=lax.Precision.HIGHEST)
    fW = jnp.matmul(sW, M.T, precision=lax.Precision.HIGHEST)

    baseA = (fA + 0.4 * fW).transpose(1, 0, 2)  # (16, B, 32)
    baseE = (fE + 0.6 * fW).transpose(1, 0, 2)

    def _fwd_scan(carry, x):
        nxt = x + 0.55 * carry
        return nxt, nxt

    z0 = jnp.zeros_like(baseA[0])
    _, waveA = lax.scan(_fwd_scan, z0, baseA)
    _, waveE = lax.scan(_fwd_scan, z0, baseE)

    def _bwd_scan(carry, x):
        nxt = x + 0.45 * carry
        return nxt, nxt

    _, waveA_rev = lax.scan(_bwd_scan, z0, waveA[::-1])
    _, waveE_rev = lax.scan(_bwd_scan, z0, waveE[::-1])
    wA = waveA_rev[::-1].transpose(1, 0, 2)  # (B, 16, 32)
    wE = waveE_rev[::-1].transpose(1, 0, 2)

    maxA = jnp.maximum(jnp.max(jnp.abs(wA), axis=(1, 2), keepdims=True), 1e-4)
    maxE = jnp.maximum(jnp.max(jnp.abs(wE), axis=(1, 2), keepdims=True), 1e-4)
    a_n = wA / maxA
    e_n = wE / maxE
    return jnp.stack([a_n, jnp.abs(a_n), e_n, jnp.abs(e_n)], axis=1)


def extract_prior_cache_jax(prior19: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    """Pre-extract static prior_marg, centered log_pi, k_bits, bshifts, spec4 once per batch."""
    p = prior19.astype(jnp.float32)
    pm = jnp.stack([
        p[:, 0:4].transpose(0, 2, 3, 1),
        p[:, 5:9].transpose(0, 2, 3, 1),
        p[:, 10:14].transpose(0, 2, 3, 1),
    ], axis=1)  # (B, 3, 16, 32, 4)
    log_pi = _write_centered_log_jax(pm)
    kb = (p[:, 18] > 0.5).astype(jnp.int32)          # (B, 16, 32)
    bsh = jnp.argmax(p[:, 15, 0, :], axis=1).astype(jnp.int32)  # (B,)
    spec4 = compute_static_spectral_jax(p)           # (B, 4, 16, 32)
    return {"pm": pm, "log_pi": log_pi, "kb": kb, "bsh": bsh, "spec4": spec4}


def phi_carry_belief_jax(
    cur_st: jnp.ndarray,     # int32/uint8 (B, 3, 16, 32), 0..3 revealed, 4 masked
    pm: jnp.ndarray,         # float32 (B, 3, 16, 32, 4)
    kb: jnp.ndarray,         # int32 (B, 16, 32)
    bsh: jnp.ndarray,        # int32 (B,)
    spec4: jnp.ndarray,      # float32 (B, 4, 16, 32)
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """100% On-Device Pure-JAX Exact Soft/Hard Carry-Belief Engine!
    Bit-exact mirror of `gen_multiround_dataset.cpp::phi_carry_belief_batch_omp`.
    Returns: (phi28, log_fwd, log_bwd, log_ae, cell_err).
    """
    B = cur_st.shape[0]
    st = cur_st.astype(jnp.int32)

    # Unroll to canonical bit coordinates: can[..., b] = work[..., (b + bsh) & 31]
    b_unroll = (jnp.arange(32, dtype=jnp.int32)[None, :] + bsh[:, None]) & 31  # (B, 32)
    b_reroll = (jnp.arange(32, dtype=jnp.int32)[None, :] - bsh[:, None]) & 31  # (B, 32)

    st_c = jnp.take_along_axis(st, b_unroll[:, None, None, :], axis=-1)              # (B, 3, 16, 32)
    pm_c = jnp.take_along_axis(pm, b_unroll[:, None, None, :, None], axis=-2)        # (B, 3, 16, 32, 4)
    kb_c = jnp.take_along_axis(kb, b_unroll[:, None, :], axis=-1)                    # (B, 16, 32)

    # Construct Q[3, 16, 32, 4]: one-hot where revealed (<4), normalized prior where masked (4)
    oh = jax.nn.one_hot(jnp.clip(st_c, 0, 3), num_classes=4, dtype=jnp.float32)
    pm_pos = jnp.maximum(pm_c, 0.0)
    pm_sum = jnp.sum(pm_pos, axis=-1, keepdims=True)
    pm_norm = jnp.where(pm_sum > 1e-8, pm_pos / jnp.maximum(pm_sum, 1e-8), 0.25)
    Q = jnp.where((st_c < 4)[..., None], oh, pm_norm)  # (B, 3, 16, 32, 4)

    QA, QE, QW = Q[:, 0], Q[:, 1], Q[:, 2]  # (B, 16, 32, 4)
    S0_d = _dist_s0(QA)  # (B, 16, 32, 4)
    S1_d = _dist_s1(QE)

    # ---- Forward + AE + W equations: steps s = 4..15 (vectorized across all 12 steps!) ----
    Maj_f = _dist_maj(QA[:, 3:15], QA[:, 2:14], QA[:, 1:13])
    Ch_f = _dist_ch(QE[:, 3:15], QE[:, 2:14], QE[:, 1:13])

    T1_f = _chain_add5k_jax(QE[:, 0:12], S1_d[:, 3:15], Ch_f, QW[:, 4:16], kb_c[:, 4:16])
    P_Ef = _chain_add2_jax(QA[:, 0:12], T1_f)
    P_Af = _chain_add3_jax(T1_f, S0_d[:, 3:15], Maj_f)

    T2_f = _chain_add2_jax(S0_d[:, 3:15], Maj_f)
    P_Aae = _chain_add_sub_jax(QE[:, 4:16], T2_f, QA[:, 0:12])
    P_Eae = _chain_add_sub_jax(QA[:, 4:16], QA[:, 0:12], T2_f)

    T1_E = _chain_sub2_jax(QE[:, 4:16], QA[:, 0:12])
    T1_A = _chain_sub2_jax(QA[:, 4:16], T2_f)
    P_W1 = _chain_sub4k_jax(T1_E, QE[:, 0:12], S1_d[:, 3:15], Ch_f, kb_c[:, 4:16])
    P_W2 = _chain_sub4k_jax(T1_A, QE[:, 0:12], S1_d[:, 3:15], Ch_f, kb_c[:, 4:16])

    # ---- Backward equations: steps s = 0..11 (vectorized across all 12 steps!) ----
    # Note: Maj_b(s) = Maj(QA[s+3], QA[s+2], QA[s+1]) == Maj_f! Same for Ch_b and T2_b!
    T1_b = _chain_sub2_jax(QA[:, 4:16], T2_f)
    P_Ab = _chain_sub2_jax(QE[:, 4:16], T1_b)
    P_Eb = _chain_sub4k_jax(T1_b, S1_d[:, 3:15], Ch_f, QW[:, 4:16], kb_c[:, 4:16])

    # Assemble canonical log_fwd, log_bwd, log_ae, phi24, cell_err
    lf_c = jnp.zeros((B, 3, 16, 32, 4), dtype=jnp.float32)
    lb_c = jnp.zeros((B, 3, 16, 32, 4), dtype=jnp.float32)
    la_c = jnp.zeros((B, 3, 16, 32, 4), dtype=jnp.float32)

    lf_c = lf_c.at[:, 0, 4:16].set(_write_centered_log_jax(P_Af))
    lf_c = lf_c.at[:, 1, 4:16].set(_write_centered_log_jax(P_Ef))
    lf_c = lf_c.at[:, 2, 4:16].set(_write_centered_log_jax(P_W1))

    lb_c = lb_c.at[:, 0, 0:12].set(_write_centered_log_jax(P_Ab))
    lb_c = lb_c.at[:, 1, 0:12].set(_write_centered_log_jax(P_Eb))
    lb_c = lb_c.at[:, 2, 4:16].set(_write_centered_log_jax(P_W2))

    la_c = la_c.at[:, 0, 4:16].set(_write_centered_log_jax(P_Aae))
    la_c = la_c.at[:, 1, 4:16].set(_write_centered_log_jax(P_Eae))

    pr_c = jnp.zeros((B, 24, 16, 32), dtype=jnp.float32)
    eL, eR, eD, cert = _dist_stats_jax(P_Af)
    pr_c = pr_c.at[:, 0, 4:16].set(eL).at[:, 1, 4:16].set(eR).at[:, 2, 4:16].set(eD).at[:, 3, 4:16].set(cert)

    eL, eR, eD, cert = _dist_stats_jax(P_Ef)
    pr_c = pr_c.at[:, 4, 4:16].set(eL).at[:, 5, 4:16].set(eR).at[:, 6, 4:16].set(eD).at[:, 7, 4:16].set(cert)

    eL, eR, eD, cert = _dist_stats_jax(P_Ab)
    pr_c = pr_c.at[:, 8, 0:12].set(eL).at[:, 9, 0:12].set(eR).at[:, 10, 0:12].set(eD).at[:, 11, 0:12].set(cert)

    eL, eR, eD, cert = _dist_stats_jax(P_Eb)
    pr_c = pr_c.at[:, 12, 0:12].set(eL).at[:, 13, 0:12].set(eR).at[:, 14, 0:12].set(eD).at[:, 15, 0:12].set(cert)

    _, _, eD, cert = _dist_stats_jax(P_Aae)
    pr_c = pr_c.at[:, 16, 4:16].set(eD).at[:, 17, 4:16].set(cert)

    _, _, eD, cert = _dist_stats_jax(P_Eae)
    pr_c = pr_c.at[:, 18, 4:16].set(eD).at[:, 19, 4:16].set(cert)

    sAf = _surprise_norm_jax(P_Af, st_c[:, 0, 4:16])
    sEf = _surprise_norm_jax(P_Ef, st_c[:, 1, 4:16])
    sAae = _surprise_norm_jax(P_Aae, st_c[:, 0, 4:16])
    sEae = _surprise_norm_jax(P_Eae, st_c[:, 1, 4:16])
    sW1 = _surprise_norm_jax(P_W1, st_c[:, 2, 4:16])
    sW2 = _surprise_norm_jax(P_W2, st_c[:, 2, 4:16])
    sAb = _surprise_norm_jax(P_Ab, st_c[:, 0, 0:12])
    sEb = _surprise_norm_jax(P_Eb, st_c[:, 1, 0:12])

    pr_c = pr_c.at[:, 20, 4:16].set(sAf)
    pr_c = pr_c.at[:, 21, 0:12].set(sAb)
    pr_c = pr_c.at[:, 22, 4:16].set(sEf)
    pr_c = pr_c.at[:, 23, 4:16].add(0.5 * (sAae + sEae))
    pr_c = pr_c.at[:, 23, 0:12].add(sEb)

    ce_c = jnp.zeros((B, 3, 16, 32), dtype=jnp.float32)
    ce_c = ce_c.at[:, 0, 4:16].add(sAf + 0.6 * sAae)
    ce_c = ce_c.at[:, 1, 4:16].add(sEf + 0.6 * sEae)
    ce_c = ce_c.at[:, 2, 4:16].add(0.5 * (sW1 + sW2))
    ce_c = ce_c.at[:, 0, 0:12].add(sAb)
    ce_c = ce_c.at[:, 1, 0:12].add(sEb)

    # Reroll back to working bit coordinates: work[..., bw] = can[..., (bw - bsh) & 31]
    lf = jnp.take_along_axis(lf_c, b_reroll[:, None, None, :, None], axis=-2)
    lb = jnp.take_along_axis(lb_c, b_reroll[:, None, None, :, None], axis=-2)
    la = jnp.take_along_axis(la_c, b_reroll[:, None, None, :, None], axis=-2)
    pr = jnp.take_along_axis(pr_c, b_reroll[:, None, None, :], axis=-1)
    ce = jnp.take_along_axis(ce_c, b_reroll[:, None, None, :], axis=-1)

    phi28 = jnp.concatenate([pr, spec4], axis=1)
    return phi28, lf, lb, la, ce


# ============================================================================
# DualPrior v2 Architecture (JAX 0.6.2-Safe BF16 Compute / FP32 Master!)
# ============================================================================
def sinusoidal_pos_emb(t: jnp.ndarray, dim: int) -> jnp.ndarray:
    half_dim = dim // 2
    denom = max(1, half_dim - 1)
    freq_step = math.log(10000.0) / float(denom)
    freqs = jnp.exp(jnp.arange(half_dim, dtype=jnp.float32) * (-freq_step))
    emb = t.astype(jnp.float32)[:, None] * freqs[None, :]
    return jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)


def build_patch_pos_2d(d_model: int, patch_t: int = 2, patch_b: int = 4) -> jnp.ndarray:
    grid_t = 16 // patch_t
    grid_b = 32 // patch_b
    indices = np.indices([grid_t, grid_b]).reshape(2, -1)
    scaled_t = jnp.asarray(100.0 * indices[0] / grid_t, dtype=jnp.float32)
    scaled_b = jnp.asarray(100.0 * indices[1] / grid_b, dtype=jnp.float32)
    return jnp.concatenate(
        [sinusoidal_pos_emb(scaled_t, d_model // 2), sinusoidal_pos_emb(scaled_b, d_model // 2)],
        axis=-1,
    )


def circ_pad_bit(x: jnp.ndarray, pad_t: int = 1, pad_b: int = 1) -> jnp.ndarray:
    if pad_b > 0:
        x = jnp.concatenate([x[:, :, :, -pad_b:], x, x[:, :, :, :pad_b]], axis=3)
    if pad_t > 0:
        x = jnp.pad(x, ((0, 0), (0, 0), (pad_t, pad_t), (0, 0)), mode="constant", constant_values=0.0)
    return x


def sha256_rotation_gather(noisy_in: jnp.ndarray, prior19: jnp.ndarray) -> jnp.ndarray:
    B = noisy_in.shape[0]
    n3 = noisy_in.reshape(B, 3, 5, 16, 32)
    is_msk = n3[:, :, 4:5]
    p_pr = jnp.stack([prior19[:, 0:4], prior19[:, 5:9], prior19[:, 10:14]], axis=1)
    eff = n3[:, :, 0:4] * (1.0 - is_msk) + p_pr * is_msk

    p_diff = eff[:, :, 1] + eff[:, :, 2]
    p_sgn = eff[:, :, 2] - eff[:, :, 1]
    p_valL = (eff[:, :, 2] + eff[:, :, 3]) - (eff[:, :, 0] + eff[:, :, 1])
    A_feat = jnp.stack([p_diff[:, 0], p_sgn[:, 0], p_valL[:, 0]], axis=1)
    E_feat = jnp.stack([p_diff[:, 1], p_sgn[:, 1], p_valL[:, 1]], axis=1)
    W_feat = jnp.stack([p_diff[:, 2], p_sgn[:, 2], p_valL[:, 2]], axis=1)

    def shift_t(x: jnp.ndarray, dt: int) -> jnp.ndarray:
        if dt > 0:
            z = jnp.zeros((x.shape[0], x.shape[1], dt, x.shape[3]), dtype=x.dtype)
            return jnp.concatenate([z, x[:, :, :-dt, :]], axis=2)
        elif dt < 0:
            ad = -dt
            z = jnp.zeros((x.shape[0], x.shape[1], ad, x.shape[3]), dtype=x.dtype)
            return jnp.concatenate([x[:, :, ad:, :], z], axis=2)
        return x

    def rot_sum(x: jnp.ndarray, shifts: Tuple[int, ...]) -> jnp.ndarray:
        acc = jnp.roll(x, -shifts[0], axis=3)
        for r in shifts[1:]:
            acc = acc + jnp.roll(x, -r, axis=3)
        return acc / float(len(shifts))

    A_m1 = shift_t(A_feat, +1)
    A_p1 = shift_t(A_feat, -1)
    E_m1 = shift_t(E_feat, +1)
    E_p1 = shift_t(E_feat, -1)

    feats = [
        A_feat, E_feat, W_feat,
        rot_sum(A_m1, (2, 13, 22)),
        rot_sum(A_p1, (30, 19, 10)),
        rot_sum(E_m1, (6, 11, 25)),
        rot_sum(E_p1, (26, 21, 7)),
        shift_t(A_feat, +4), shift_t(E_feat, +4),
        shift_t(A_feat, -4), shift_t(E_feat, -4),
        jnp.roll(A_feat, +1, axis=3),
        jnp.roll(E_feat, +1, axis=3),
        jnp.roll(W_feat, +1, axis=3),
    ]
    return jnp.concatenate(feats, axis=1)


# CRITICAL JAX 0.6.2 BF16 VJP RULE: preferred_element_type=compute_dtype -> .astype(jnp.float32)!
def linear_fn(x: jnp.ndarray, w: jnp.ndarray, b: jnp.ndarray, compute_dtype: Any) -> jnp.ndarray:
    y = jnp.matmul(
        x.astype(compute_dtype),
        jnp.swapaxes(w.astype(compute_dtype), -1, -2),
        preferred_element_type=compute_dtype,
    ).astype(jnp.float32)
    return y + b.astype(jnp.float32)


def conv2d_valid_fn(x: jnp.ndarray, w: jnp.ndarray, b: jnp.ndarray, compute_dtype: Any) -> jnp.ndarray:
    y = lax.conv_general_dilated(
        x.astype(compute_dtype),
        w.astype(compute_dtype),
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        preferred_element_type=compute_dtype,
    ).astype(jnp.float32)
    return y + b.astype(jnp.float32)[None, :, None, None]


def group_norm_fn(x: jnp.ndarray, w: jnp.ndarray, b: jnp.ndarray, num_groups: int = 8, eps: float = 1e-5) -> jnp.ndarray:
    x32 = x.astype(jnp.float32)
    B, C, H, W = x32.shape
    xg = x32.reshape(B, num_groups, C // num_groups, H, W)
    mean = jnp.mean(xg, axis=(2, 3, 4), keepdims=True)
    var = jnp.mean((xg - mean) ** 2, axis=(2, 3, 4), keepdims=True)
    xn = ((xg - mean) * lax.rsqrt(var + eps)).reshape(B, C, H, W)
    return xn * w.astype(jnp.float32)[None, :, None, None] + b.astype(jnp.float32)[None, :, None, None]


def layer_norm_fn(x: jnp.ndarray, w: jnp.ndarray, b: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    x32 = x.astype(jnp.float32)
    mean = jnp.mean(x32, axis=-1, keepdims=True)
    var = jnp.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    xn = (x32 - mean) * lax.rsqrt(var + eps)
    return xn * w.astype(jnp.float32) + b.astype(jnp.float32)


def dropout_fn(x: jnp.ndarray, rate: float, rng: Optional[jax.Array], is_train: bool) -> jnp.ndarray:
    if (not is_train) or rate <= 0.0 or rng is None:
        return x
    keep = 1.0 - rate
    mask = jax.random.bernoulli(rng, p=keep, shape=x.shape)
    return jnp.where(mask, x / keep, 0.0)


def init_params(cfg: Dict[str, Any], seed: int = 42) -> Dict[str, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    stem_ch = int(cfg["stem_ch"])
    prior_ch = int(cfg["prior_channels"])
    phi_ch = int(cfg["phi_channels"])
    cells = int(cfg["patch_t"]) * int(cfg["patch_b"])

    params: Dict[str, jnp.ndarray] = {}

    def kaiming_linear(name: str, out_f: int, in_f: int):
        bound = 1.0 / math.sqrt(in_f)
        params[f"{name}.weight"] = jnp.asarray(rng.uniform(-bound, bound, size=(out_f, in_f)), dtype=jnp.float32)
        params[f"{name}.bias"] = jnp.asarray(rng.uniform(-bound, bound, size=(out_f,)), dtype=jnp.float32)

    def kaiming_conv(name: str, out_c: int, in_c: int, k: int):
        bound = 1.0 / math.sqrt(in_c * k * k)
        params[f"{name}.weight"] = jnp.asarray(rng.uniform(-bound, bound, size=(out_c, in_c, k, k)), dtype=jnp.float32)
        params[f"{name}.bias"] = jnp.asarray(rng.uniform(-bound, bound, size=(out_c,)), dtype=jnp.float32)

    def xavier_linear(name: str, out_f: int, in_f: int):
        bound = math.sqrt(6.0 / (in_f + out_f))
        params[f"{name}.weight"] = jnp.asarray(rng.uniform(-bound, bound, size=(out_f, in_f)), dtype=jnp.float32)
        params[f"{name}.bias"] = jnp.zeros((out_f,), dtype=jnp.float32)

    def norm_init(name: str, c: int):
        params[f"{name}.weight"] = jnp.ones((c,), dtype=jnp.float32)
        params[f"{name}.bias"] = jnp.zeros((c,), dtype=jnp.float32)

    kaiming_conv("denoiser.stem_conv1", stem_ch, 104, 3)
    norm_init("denoiser.stem_norm1", stem_ch)
    kaiming_conv("denoiser.stem_conv2", stem_ch, stem_ch, 3)
    norm_init("denoiser.stem_norm2", stem_ch)
    kaiming_linear("denoiser.tau_to_stem", stem_ch * 2, d_model)

    params["denoiser.noisy_trajectory_token"] = jnp.asarray(rng.normal(0.0, 0.02, size=(d_model,)), dtype=jnp.float32)
    params["denoiser.dual_prior_token"] = jnp.asarray(rng.normal(0.0, 0.02, size=(d_model,)), dtype=jnp.float32)
    params["denoiser.denoising_step_token"] = jnp.asarray(rng.normal(0.0, 0.02, size=(d_model,)), dtype=jnp.float32)

    kaiming_linear("denoiser.traj_patch_embed.0", d_model * 2, stem_ch * cells)
    kaiming_linear("denoiser.traj_patch_embed.2", d_model, d_model * 2)
    kaiming_linear("denoiser.dual_prior_embed.0", d_model * 2, (prior_ch + phi_ch) * cells)
    kaiming_linear("denoiser.dual_prior_embed.2", d_model, d_model * 2)

    d_ff = d_model * 3
    for i in range(n_layers):
        pfx = f"denoiser.encoder.layers.{i}"
        norm_init(f"{pfx}.norm1", d_model)
        bound_qkv = math.sqrt(6.0 / (d_model + 3 * d_model))
        params[f"{pfx}.self_attn.in_proj_weight"] = jnp.asarray(
            rng.uniform(-bound_qkv, bound_qkv, size=(3 * d_model, d_model)), dtype=jnp.float32
        )
        params[f"{pfx}.self_attn.in_proj_bias"] = jnp.zeros((3 * d_model,), dtype=jnp.float32)
        xavier_linear(f"{pfx}.self_attn.out_proj", d_model, d_model)
        norm_init(f"{pfx}.norm2", d_model)
        kaiming_linear(f"{pfx}.linear1", d_ff, d_model)
        kaiming_linear(f"{pfx}.linear2", d_model, d_ff)

    norm_init("denoiser.final_norm", d_model)
    kaiming_linear("denoiser.token_to_grid", stem_ch * cells, d_model)

    kaiming_conv("denoiser.head_conv1", stem_ch, stem_ch * 2 + phi_ch, 3)
    norm_init("denoiser.head_norm1", stem_ch)
    kaiming_conv("denoiser.head_diff3", 9, stem_ch, 1)
    kaiming_conv("denoiser.head_val1", 3, stem_ch, 1)

    params["denoiser.head_gates.weight"] = jnp.zeros((12, stem_ch, 1, 1), dtype=jnp.float32)
    params["denoiser.head_gates.bias"] = jnp.asarray([0.55, 0.55, 0.20, 0.35] * 3, dtype=jnp.float32)
    return params


def count_params(params: Dict[str, jnp.ndarray]) -> int:
    return int(sum(int(v.size) for v in params.values()))


def denoiser_forward(
    params: Dict[str, jnp.ndarray],
    cfg: Dict[str, Any],
    patch_pos_2d: jnp.ndarray,
    noisy_traj: jnp.ndarray,   # (B, 15, 16, 32)
    prior19: jnp.ndarray,      # (B, 19, 16, 32)
    phi28: jnp.ndarray,        # (B, 28, 16, 32)
    log_fwd: jnp.ndarray,      # (B, 3, 16, 32, 4)
    log_bwd: jnp.ndarray,      # (B, 3, 16, 32, 4)
    log_ae: jnp.ndarray,       # (B, 3, 16, 32, 4)
    log_pi: jnp.ndarray,       # (B, 3, 16, 32, 4)
    tau: jnp.ndarray,          # (B,)
    compute_dtype: Any = jnp.bfloat16,
    rng: Optional[jax.Array] = None,
    is_train: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    B = noisy_traj.shape[0]
    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    n_layers = int(cfg["n_layers"])
    stem_ch = int(cfg["stem_ch"])
    dropout = float(cfg["dropout"])
    patch_t = int(cfg["patch_t"])
    patch_b = int(cfg["patch_b"])
    grid_t = 16 // patch_t
    grid_b = 32 // patch_b
    n_patches = grid_t * grid_b
    cells = patch_t * patch_b
    head_dim = d_model // n_heads
    inv_sqrt_hd = 1.0 / math.sqrt(head_dim)

    def patchify(x: jnp.ndarray) -> jnp.ndarray:
        C = x.shape[1]
        p = x.reshape(B, C, grid_t, patch_t, grid_b, patch_b)
        return p.transpose(0, 2, 4, 1, 3, 5).reshape(B, n_patches, C * cells)

    def unpatchify(p: jnp.ndarray, C: int) -> jnp.ndarray:
        x = p.reshape(B, grid_t, grid_b, C, patch_t, patch_b)
        return x.transpose(0, 3, 1, 4, 2, 5).reshape(B, C, 16, 32)

    tau_emb = sinusoidal_pos_emb(tau * 100.0, d_model)

    rot_f = sha256_rotation_gather(noisy_traj, prior19)
    h_in = jnp.concatenate([noisy_traj, prior19, phi28, rot_f], axis=1)

    h = conv2d_valid_fn(circ_pad_bit(h_in, 1, 1), params["denoiser.stem_conv1.weight"], params["denoiser.stem_conv1.bias"], compute_dtype)
    h = jax.nn.gelu(group_norm_fn(h, params["denoiser.stem_norm1.weight"], params["denoiser.stem_norm1.bias"], 8), approximate=False)

    sc_sh = linear_fn(tau_emb, params["denoiser.tau_to_stem.weight"], params["denoiser.tau_to_stem.bias"], compute_dtype)
    sc, sh = jnp.split(sc_sh, 2, axis=-1)
    h = h * (1.0 + 0.2 * sc[:, :, None, None]) + 0.2 * sh[:, :, None, None]

    h2 = conv2d_valid_fn(circ_pad_bit(h, 1, 1), params["denoiser.stem_conv2.weight"], params["denoiser.stem_conv2.bias"], compute_dtype)
    h = h + jax.nn.gelu(group_norm_fn(h2, params["denoiser.stem_norm2.weight"], params["denoiser.stem_norm2.bias"], 8), approximate=False)

    pos_2d = patch_pos_2d[None, :, :]
    traj_p = patchify(h)
    traj_tok = linear_fn(
        jax.nn.gelu(linear_fn(traj_p, params["denoiser.traj_patch_embed.0.weight"], params["denoiser.traj_patch_embed.0.bias"], compute_dtype), approximate=False),
        params["denoiser.traj_patch_embed.2.weight"], params["denoiser.traj_patch_embed.2.bias"], compute_dtype,
    ) + pos_2d + params["denoiser.noisy_trajectory_token"][None, None, :]

    dual_grid = jnp.concatenate([prior19, phi28], axis=1)
    dp_p = patchify(dual_grid)
    dp_tok = linear_fn(
        jax.nn.gelu(linear_fn(dp_p, params["denoiser.dual_prior_embed.0.weight"], params["denoiser.dual_prior_embed.0.bias"], compute_dtype), approximate=False),
        params["denoiser.dual_prior_embed.2.weight"], params["denoiser.dual_prior_embed.2.bias"], compute_dtype,
    ) + pos_2d + params["denoiser.dual_prior_token"][None, None, :]

    st_tok = (tau_emb + params["denoiser.denoising_step_token"][None, :])[:, None, :]
    x = jnp.concatenate([traj_tok, dp_tok, st_tok], axis=1)
    T = x.shape[1]

    for i in range(n_layers):
        pfx = f"denoiser.encoder.layers.{i}"
        r1 = r2 = r3 = r4 = None
        if is_train and dropout > 0.0 and rng is not None:
            rng, r1, r2, r3, r4 = jax.random.split(rng, 5)

        x_n = layer_norm_fn(x, params[f"{pfx}.norm1.weight"], params[f"{pfx}.norm1.bias"])
        qkv = linear_fn(x_n, params[f"{pfx}.self_attn.in_proj_weight"], params[f"{pfx}.self_attn.in_proj_bias"], compute_dtype)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)

        scores = jnp.matmul(
            q.astype(compute_dtype),
            jnp.swapaxes(k.astype(compute_dtype), -1, -2),
            preferred_element_type=compute_dtype,
        ).astype(jnp.float32) * inv_sqrt_hd
        attn = jax.nn.softmax(scores, axis=-1)
        attn = dropout_fn(attn, dropout, r1, is_train)
        ctx = jnp.matmul(
            attn.astype(compute_dtype),
            v.astype(compute_dtype),
            preferred_element_type=compute_dtype,
        ).astype(jnp.float32)
        ctx = ctx.transpose(0, 2, 1, 3).reshape(B, T, d_model)
        sa_out = linear_fn(ctx, params[f"{pfx}.self_attn.out_proj.weight"], params[f"{pfx}.self_attn.out_proj.bias"], compute_dtype)
        x = x + dropout_fn(sa_out, dropout, r2, is_train)

        x_n2 = layer_norm_fn(x, params[f"{pfx}.norm2.weight"], params[f"{pfx}.norm2.bias"])
        ff1 = jax.nn.gelu(linear_fn(x_n2, params[f"{pfx}.linear1.weight"], params[f"{pfx}.linear1.bias"], compute_dtype), approximate=False)
        ff1 = dropout_fn(ff1, dropout, r3, is_train)
        ff2 = linear_fn(ff1, params[f"{pfx}.linear2.weight"], params[f"{pfx}.linear2.bias"], compute_dtype)
        x = x + dropout_fn(ff2, dropout, r4, is_train)

    out = layer_norm_fn(x, params["denoiser.final_norm.weight"], params["denoiser.final_norm.bias"])
    g_ctx = unpatchify(linear_fn(out[:, :n_patches, :], params["denoiser.token_to_grid.weight"], params["denoiser.token_to_grid.bias"], compute_dtype), stem_ch)

    z = jnp.concatenate([h, g_ctx, phi28], axis=1)
    z = conv2d_valid_fn(circ_pad_bit(z, 1, 1), params["denoiser.head_conv1.weight"], params["denoiser.head_conv1.bias"], compute_dtype)
    z = jax.nn.gelu(group_norm_fn(z, params["denoiser.head_norm1.weight"], params["denoiser.head_norm1.bias"], 8), approximate=False)

    # High-precision FP32 output head & learned non-negative log-odds fusion
    diff3_log = conv2d_valid_fn(z, params["denoiser.head_diff3.weight"], params["denoiser.head_diff3.bias"], jnp.float32)
    diff3_log = diff3_log.reshape(B, 3, 3, 16, 32).transpose(0, 1, 3, 4, 2)
    val_logit = conv2d_valid_fn(z, params["denoiser.head_val1.weight"], params["denoiser.head_val1.bias"], jnp.float32)

    ld3 = jax.nn.log_softmax(diff3_log, axis=-1)
    lp_00 = ld3[..., 0] + jax.nn.log_sigmoid(-val_logit)
    lp_01 = ld3[..., 1]
    lp_10 = ld3[..., 2]
    lp_11 = ld3[..., 0] + jax.nn.log_sigmoid(val_logit)
    nn_logp4 = jnp.stack([lp_00, lp_01, lp_10, lp_11], axis=-1)

    gates_raw = conv2d_valid_fn(z, params["denoiser.head_gates.weight"], params["denoiser.head_gates.bias"], jnp.float32)
    gates = jax.nn.softplus(gates_raw.reshape(B, 3, 4, 16, 32)).transpose(0, 1, 3, 4, 2)
    g_fwd, g_bwd, g_ae, g_pi = gates[..., 0:1], gates[..., 1:2], gates[..., 2:3], gates[..., 3:4]

    fused_logits = (
        nn_logp4
        + g_fwd * log_fwd.astype(jnp.float32)
        + g_bwd * log_bwd.astype(jnp.float32)
        + g_ae * log_ae.astype(jnp.float32)
        + g_pi * log_pi.astype(jnp.float32)
    )
    logp4 = jax.nn.log_softmax(fused_logits, axis=-1)
    fused_d3_log = jnp.stack([
        jnp.logaddexp(logp4[..., 0], logp4[..., 3]),
        logp4[..., 1],
        logp4[..., 2],
    ], axis=-1)
    return logp4, fused_d3_log, diff3_log


def multilinear_fips_parity_loss_jax(
    probs4: jnp.ndarray,       # float32 (B, 3, 16, 32, 4)
    ref_states: jnp.ndarray,   # int32   (B, 3, 16, 32)
    prior19: jnp.ndarray,      # float32 (B, 19, 16, 32)
    focus_mask: jnp.ndarray,   # bool    (B, 3, 16, 32)
    step_weights: Optional[jnp.ndarray] = None,  # optional float32 (B, 12) for zero-label ReST-EM clean-step weighting!
) -> jnp.ndarray:
    """Exact differentiable multilinear Fourier FIPS-180-4 parity loss (exact 0.0 on GT)."""
    probs4 = probs4.astype(jnp.float32)
    gt_i32 = ref_states.astype(jnp.int32)
    bshifts = jnp.argmax(prior19[:, 15, 0, :], axis=1).astype(jnp.int32)

    pL = probs4[..., 2] + probs4[..., 3]
    pR = probs4[..., 1] + probs4[..., 3]
    gL = ((gt_i32 >> 1) & 1).astype(jnp.float32)
    gR = (gt_i32 & 1).astype(jnp.float32)
    kb = (prior19[:, 18] > 0.5).astype(jnp.float32)
    fm = (focus_mask[:, 0] | focus_mask[:, 1] | focus_mask[:, 2]).astype(jnp.float32)

    b_idx = (jnp.arange(32, dtype=jnp.int32)[None, :] + bshifts[:, None]) & 31
    idx4 = b_idx[:, None, None, :]
    idx3 = b_idx[:, None, :]

    pL = jnp.take_along_axis(pL, idx4, axis=-1)
    pR = jnp.take_along_axis(pR, idx4, axis=-1)
    gL = jnp.take_along_axis(gL, idx4, axis=-1)
    gR = jnp.take_along_axis(gR, idx4, axis=-1)
    kb = jnp.take_along_axis(kb, idx3, axis=-1)
    fm = jnp.take_along_axis(fm, idx3, axis=-1)

    def _lane_loss(p: jnp.ndarray, g: jnp.ndarray) -> jnp.ndarray:
        s = 1.0 - 2.0 * p
        sg = lax.stop_gradient(1.0 - 2.0 * g)
        g_sg = lax.stop_gradient(g)
        sk = lax.stop_gradient(1.0 - 2.0 * kb[:, 4:16])

        A_1, A_2, A_3 = p[:, 0, 3:15], p[:, 0, 2:14], p[:, 0, 1:13]
        E_1, E_2, E_3 = p[:, 1, 3:15], p[:, 1, 2:14], p[:, 1, 1:13]
        sA_s, sA_1, sA_4 = s[:, 0, 4:16], s[:, 0, 3:15], s[:, 0, 0:12]
        sE_s, sE_1, sE_4 = s[:, 1, 4:16], s[:, 1, 3:15], s[:, 1, 0:12]
        sW_s = s[:, 2, 4:16]

        sS0 = jnp.roll(sA_1, -2, axis=-1) * jnp.roll(sA_1, -13, axis=-1) * jnp.roll(sA_1, -22, axis=-1)
        sMaj = 1.0 - 2.0 * (A_1 * A_2 + A_1 * A_3 + A_2 * A_3 - 2.0 * A_1 * A_2 * A_3)
        sS1 = jnp.roll(sE_1, -6, axis=-1) * jnp.roll(sE_1, -11, axis=-1) * jnp.roll(sE_1, -25, axis=-1)
        sCh = 1.0 - 2.0 * (E_1 * E_2 + (1.0 - E_1) * E_3)

        gA_1, gA_2, gA_3 = g_sg[:, 0, 3:15], g_sg[:, 0, 2:14], g_sg[:, 0, 1:13]
        gE_1, gE_2, gE_3 = g_sg[:, 1, 3:15], g_sg[:, 1, 2:14], g_sg[:, 1, 1:13]
        sgA_s, sgA_1, sgA_4 = sg[:, 0, 4:16], sg[:, 0, 3:15], sg[:, 0, 0:12]
        sgE_s, sgE_1, sgE_4 = sg[:, 1, 4:16], sg[:, 1, 3:15], sg[:, 1, 0:12]
        sgW_s = sg[:, 2, 4:16]

        sgS0 = jnp.roll(sgA_1, -2, axis=-1) * jnp.roll(sgA_1, -13, axis=-1) * jnp.roll(sgA_1, -22, axis=-1)
        sgMaj = 1.0 - 2.0 * (gA_1 * gA_2 + gA_1 * gA_3 + gA_2 * gA_3 - 2.0 * gA_1 * gA_2 * gA_3)
        sgS1 = jnp.roll(sgE_1, -6, axis=-1) * jnp.roll(sgE_1, -11, axis=-1) * jnp.roll(sgE_1, -25, axis=-1)
        sgCh = 1.0 - 2.0 * (gE_1 * gE_2 + (1.0 - gE_1) * gE_3)

        tgt_ae = lax.stop_gradient(sgA_s * sgA_4 * sgE_s * sgS0 * sgMaj)
        tgt_e = lax.stop_gradient(sgE_s * sgA_4 * sgE_4 * sgS1 * sgCh * sgW_s * sk)

        pred_ae = sA_s * sA_4 * sE_s * sS0 * sMaj
        pred_e = sE_s * sA_4 * sE_4 * sS1 * sCh * sW_s * sk

        w_step = jnp.clip(fm[:, 4:16] + fm[:, 3:15] + fm[:, 2:14] + fm[:, 1:13] + fm[:, 0:12], 0.0, 1.0)
        if step_weights is not None:
            w_step = w_step * lax.stop_gradient(step_weights.astype(jnp.float32)[:, :, None])
        denom = jnp.maximum(jnp.sum(w_step), 1.0)
        loss_ae = jnp.sum((1.0 - tgt_ae * pred_ae) * w_step) / denom
        loss_e = jnp.sum((1.0 - tgt_e * pred_e) * w_step) / denom
        return 0.5 * (loss_ae + loss_e)

    return 0.5 * (_lane_loss(pL, gL) + _lane_loss(pR, gR))


# ============================================================================
# Checkpoint Loader (Local or gs://) & Saver
# ============================================================================
def resolve_ckpt_path(ckpt_spec: str, cache_dir: Optional[Path] = None) -> Path:
    """Download a `gs://...` checkpoint locally if needed, or return local Path."""
    if ckpt_spec.startswith("gs://"):
        cdir = cache_dir or Path(tempfile.gettempdir()) / "dpv2_ckpt_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        fname = ckpt_spec.rstrip("/").split("/")[-1]
        dst = cdir / fname
        if not dst.exists() or dst.stat().st_size == 0:
            ok = False
            for cmd in (["gcloud", "storage", "cp", ckpt_spec, str(dst)], ["gsutil", "-q", "cp", ckpt_spec, str(dst)]):
                if shutil.which(cmd[0]) is None:
                    continue
                try:
                    subprocess.run(cmd, check=True)
                    ok = True
                    break
                except Exception:
                    continue
            if not ok:
                raise RuntimeError(f"Failed to download checkpoint from GCS: {ckpt_spec}")
        return dst
    p = Path(ckpt_spec)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


def load_checkpoint_npz(ckpt_spec: str, cache_dir: Optional[Path] = None) -> Tuple[Dict[str, jnp.ndarray], Dict[str, Any], Dict[str, Any]]:
    """Load DualPrior v2 `.npz` checkpoint (local or `gs://...`) -> (params, cfg, meta)."""
    p = resolve_ckpt_path(ckpt_spec, cache_dir=cache_dir)
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["_meta_json"])) if "_meta_json" in z.files else {}
        params = {k: jnp.asarray(z[k], dtype=jnp.float32) for k in z.files if k != "_meta_json"}
    cfg = dict(meta.get("config", {}))
    if not cfg:
        # Infer architecture from parameter shapes
        stem_ch = int(params["denoiser.stem_conv1.weight"].shape[0])
        d_model = int(params["denoiser.final_norm.weight"].shape[0])
        n_layers = sum(1 for k in params if k.endswith(".norm1.weight") and ".encoder.layers." in k)
        n_heads = 8 if d_model >= 512 else (6 if d_model >= 384 else 4)
        cfg = {
            "prior_channels": 19, "phi_channels": 28, "d_model": d_model,
            "n_heads": n_heads, "n_layers": n_layers, "stem_ch": stem_ch,
            "dropout": 0.05, "patch_t": 2, "patch_b": 4,
        }
    return params, cfg, meta


def save_checkpoint_npz(
    path: Path,
    params_replicated: Dict[str, jnp.ndarray],
    cfg: Dict[str, Any],
    meta: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    host_params = {k: np.asarray(jax.device_get(v), dtype=np.float32) for k, v in params_replicated.items()}
    meta_full = {
        "arch": "dual_prior_v2",
        "framework": "jax_tpu_v6e",
        "config": {
            "prior_channels": int(cfg["prior_channels"]),
            "phi_channels": int(cfg["phi_channels"]),
            "d_model": int(cfg["d_model"]),
            "n_heads": int(cfg["n_heads"]),
            "n_layers": int(cfg["n_layers"]),
            "stem_ch": int(cfg["stem_ch"]),
            "dropout": float(cfg["dropout"]),
            "patch_t": int(cfg["patch_t"]),
            "patch_b": int(cfg["patch_b"]),
        },
        **meta,
    }
    host_params["_meta_json"] = np.asarray(json.dumps(meta_full))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **host_params)
    tmp.replace(path)
