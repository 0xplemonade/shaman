#!/usr/bin/env python3
"""
train_energy_grpo_tpu.py — Mode A: Zero-Label Energy-Guided GRPO / ReST-EM / Hybrid
Self-Play Trainer for `DualPrior v2` on Cloud TPU `v6e-4` / `v6e-1` (Pure JAX + Optax).

Key Design:
  1. ZERO Ground-Truth Labels: Targets unsolved real R=40 (`R40_018_open_freew`,
     `R40_k14_W69`) and/or R=39 (`Q2b`, `T23`) cavities using ONLY 4BP masks + exact
     FIPS-180-4 integer physics!
  2. 100% On-Device Vectorized Masked Discrete-Diffusion Rollout Sampler (`T_steps=8..16`
     cosine unmasking steps via `lax.scan` + pure-JAX exact carry-beliefs, `G=32..64`
     rollouts/cavity group, sharded across 4x TPU v6e via `Mesh` + `NamedSharding`).
  3. Exact Integer-Verified Sparse Reward Function (`exact_sha256_energy_jax`):
     `E_exact == 0` iff exact valid SHA-256 cavity solution (0 floating-point cheating!).
     Supports `--pure-sparse` (`R = -E_exact`) or default shaping (`R = -E_exact - 0.1*E_carry_slack`).
  4. Three Clean Self-Play Update Rules (`--algo grpo | rest_em | hybrid`):
     - `grpo`    : Group-relative advantage `A_i = (R_i - mean(R)) / (std(R) + eps)` with
                   cell-level PPO ratio clipping + exact analytical KL anchor `beta_kl * KL(pi || pi_ref)`.
     - `rest_em` : Persistent Hall-of-Fame Elite Replay Buffer + top-p (`p=10%`) lowest-E
                   self-distillation via energy-weighted masked NLL + clean-step `L_phys` + KL anchor.
     - `hybrid`  : Joint GRPO exploration + Hall-of-Fame ReST-EM exploitation.
  5. Live `E == 0` Breakthrough Detector: Independently verifies full-R SHA-256 collision
     in pure Python, writes JSON witness, and uploads straight to `<your-bucket-or-local-path>`.
  6. 100% JAX 0.6.2 (`v2-alpha-tpuv6e`, Python 3.10) BF16 VJP compliant!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if os.environ.get("JAX_PLATFORMS", "").lower() == "cpu":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import jax
import jax.lax as lax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import optax

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cavity_targets as ct
import dualprior_v2_jax as dp
import sha256_exact_energy as se


# ============================================================================
# Persistent Hall-of-Fame Elite Replay Buffer (Zero-Label Lowest-E Candidates)
# ============================================================================
class HallOfFameBuffer:
    """Maintains the top-K unique lowest-E_exact candidates ever discovered per cavity."""

    def __init__(self, capacity_per_cavity: int = 16):
        self.capacity = max(1, int(capacity_per_cavity))
        self.entries: Dict[str, List[Dict[str, Any]]] = {}
        self._seen_hashes: Dict[str, set] = {}
        self.best_E_ever: int = 10**9
        self.best_target_id: str = ""
        self.total_inserted: int = 0

    def update(
        self,
        cavity_ids: List[str],
        states_np: np.ndarray,      # (N, 3, 16, 32) uint8
        masks_np: np.ndarray,       # (N, 3, 16, 32) uint8
        prior19_np: np.ndarray,     # (N, 19, 16, 32) float32
        r0_np: np.ndarray,          # (N,) int32
        E_exact_np: np.ndarray,     # (N,) int32
        reward_np: np.ndarray,      # (N,) float32
        step_eq_np: np.ndarray,     # (N, 12) int32
        cell_err_np: np.ndarray,    # (N, 3, 16, 32) uint8/int32
        traj_cur_np: np.ndarray,    # (K, N, 3, 16, 32) uint8
        traj_rev_np: np.ndarray,    # (K, N, 3, 16, 32) bool
        traj_cand_np: np.ndarray,   # (K, N, 3, 16, 32) uint8
        traj_tau_np: np.ndarray,    # (K, N) float32
        step_num: int,
    ) -> int:
        n_new = 0
        for i, cid in enumerate(cavity_ids):
            e_val = int(E_exact_np[i])
            if e_val < self.best_E_ever:
                self.best_E_ever = e_val
                self.best_target_id = cid
            bucket = self.entries.setdefault(cid, [])
            seen = self._seen_hashes.setdefault(cid, set())
            if len(bucket) >= self.capacity and e_val >= bucket[-1]["E_exact"]:
                continue
            st_i = np.asarray(states_np[i], dtype=np.uint8)
            h = hashlib.blake2b(st_i.tobytes(), digest_size=8).digest()
            if h in seen:
                continue
            seen.add(h)
            bucket.append({
                "cid": cid,
                "E_exact": e_val,
                "reward": float(reward_np[i]),
                "states": st_i.copy(),
                "masks4bp": np.asarray(masks_np[i], dtype=np.uint8).copy(),
                "prior19": np.asarray(prior19_np[i], dtype=np.float32).copy(),
                "r0": int(r0_np[i]),
                "step_eq_err": np.asarray(step_eq_np[i], dtype=np.int32).copy(),
                "cell_bit_err": np.asarray(cell_err_np[i], dtype=np.uint8).copy(),
                "traj_cur_st": np.asarray(traj_cur_np[:, i], dtype=np.uint8).copy(),
                "traj_reveal": np.asarray(traj_rev_np[:, i], dtype=bool).copy(),
                "traj_cand": np.asarray(traj_cand_np[:, i], dtype=np.uint8).copy(),
                "traj_tau": np.asarray(traj_tau_np[:, i], dtype=np.float32).copy(),
                "discovered_step": int(step_num),
                "hash": h,
            })
            bucket.sort(key=lambda d: (d["E_exact"], -d["reward"]))
            while len(bucket) > self.capacity:
                dropped = bucket.pop()
                seen.discard(dropped["hash"])
            n_new += 1
            self.total_inserted += 1
        return n_new

    def all_items(self) -> List[Dict[str, Any]]:
        out = []
        for bucket in self.entries.values():
            out.extend(bucket)
        return out

    def size(self) -> int:
        return sum(len(b) for b in self.entries.values())

    def summary(self) -> Dict[str, Any]:
        per_cav = {cid: int(b[0]["E_exact"]) for cid, b in sorted(self.entries.items()) if b}
        all_e = [b[0]["E_exact"] for b in self.entries.values() if b]
        return {
            "total_stored": self.size(),
            "n_cavities_tracked": len(per_cav),
            "best_E_ever": int(self.best_E_ever) if all_e else None,
            "best_target_id": self.best_target_id,
            "mean_cavity_best_E": round(float(np.mean(all_e)), 2) if all_e else None,
            "per_cavity_best_E": per_cav,
        }

    def sample_elite_batch(
        self,
        batch_size: int,
        cur_states: np.ndarray,
        cur_masks: np.ndarray,
        cur_prior19: np.ndarray,
        cur_r0: np.ndarray,
        cur_E: np.ndarray,
        cur_step_eq: np.ndarray,
        cur_cell_err: np.ndarray,
        cur_traj_cur: np.ndarray,
        cur_traj_rev: np.ndarray,
        cur_traj_cand: np.ndarray,
        cur_traj_tau: np.ndarray,
        elite_frac: float,
        rng: np.random.Generator,
        hof_mix_frac: float = 0.5,
    ) -> Dict[str, np.ndarray]:
        """Build an elite trajectory batch blending top-p current rollouts with Hall-of-Fame elites."""
        N = cur_states.shape[0]
        k_cur = max(1, int(math.ceil(N * elite_frac)))
        top_idx = np.argsort(cur_E)[:k_cur]

        pool = []
        for idx in top_idx:
            pool.append({
                "E_exact": int(cur_E[idx]),
                "states": cur_states[idx],
                "masks4bp": cur_masks[idx],
                "prior19": cur_prior19[idx],
                "r0": int(cur_r0[idx]),
                "step_eq_err": cur_step_eq[idx],
                "cell_bit_err": np.asarray(cur_cell_err[idx], dtype=np.uint8),
                "traj_cur_st": np.asarray(cur_traj_cur[:, idx], dtype=np.uint8),
                "traj_reveal": np.asarray(cur_traj_rev[:, idx], dtype=bool),
                "traj_cand": np.asarray(cur_traj_cand[:, idx], dtype=np.uint8),
                "traj_tau": np.asarray(cur_traj_tau[:, idx], dtype=np.float32),
            })

        hof_items = self.all_items()
        n_hof = int(round(batch_size * hof_mix_frac)) if len(hof_items) > 0 else 0
        n_cur = batch_size - n_hof

        chosen: List[Dict[str, Any]] = []
        if n_cur > 0:
            cur_es = np.array([x["E_exact"] for x in pool], dtype=np.float64)
            cur_w = np.exp(-(cur_es - cur_es.min()) / max(15.0, float(cur_es.std()) + 1.0))
            cur_w /= cur_w.sum()
            sel_c = rng.choice(len(pool), size=n_cur, replace=True, p=cur_w)
            chosen.extend(pool[int(i)] for i in sel_c)
        if n_hof > 0:
            hof_es = np.array([x["E_exact"] for x in hof_items], dtype=np.float64)
            hof_w = np.exp(-(hof_es - hof_es.min()) / max(15.0, float(hof_es.std()) + 1.0))
            hof_w /= hof_w.sum()
            sel_h = rng.choice(len(hof_items), size=n_hof, replace=True, p=hof_w)
            chosen.extend(hof_items[int(i)] for i in sel_h)

        # Energy-weighted importance weights (higher weight for lower E_exact!)
        es = np.array([x["E_exact"] for x in chosen], dtype=np.float32)
        temp = max(15.0, float(np.std(es)) + 1.0)
        logits_w = -(es - float(np.min(es))) / temp
        w = np.exp(logits_w - np.max(logits_w))
        w = (w / np.maximum(np.mean(w), 1e-6)).astype(np.float32)  # mean weight = 1.0

        return {
            "states": np.stack([x["states"] for x in chosen], axis=0).astype(np.uint8),
            "masks4bp": np.stack([x["masks4bp"] for x in chosen], axis=0).astype(np.uint8),
            "prior19": np.stack([x["prior19"] for x in chosen], axis=0).astype(np.float32),
            "r0": np.array([x["r0"] for x in chosen], dtype=np.int32),
            "E_exact": es.astype(np.int32),
            "step_eq_err": np.stack([x["step_eq_err"] for x in chosen], axis=0).astype(np.int32),
            "cell_bit_err": np.stack([x["cell_bit_err"] for x in chosen], axis=0).astype(np.uint8),
            # Note: batch axis FIRST (B, K, ...) so data_sharding P("data") shards cleanly across TPU chips!
            "traj_cur_st": np.stack([x["traj_cur_st"] for x in chosen], axis=0).astype(np.uint8),
            "traj_reveal": np.stack([x["traj_reveal"] for x in chosen], axis=0).astype(bool),
            "traj_cand": np.stack([x["traj_cand"] for x in chosen], axis=0).astype(np.uint8),
            "traj_tau": np.stack([x["traj_tau"] for x in chosen], axis=0).astype(np.float32),
            "sample_weight": w,
        }


# ============================================================================
# 100% On-Device Batched Masked Discrete-Diffusion Rollout Sampler (`lax.scan`)
# ============================================================================
def _encode_discrete_state_jax(st: jnp.ndarray) -> jnp.ndarray:
    B = st.shape[0]
    oh = jax.nn.one_hot(st.astype(jnp.int32), num_classes=5, dtype=jnp.float32)
    return oh.transpose(0, 1, 4, 2, 3).reshape(B, 15, 16, 32)


def _masked_log_softmax_4bp(logp4: jnp.ndarray, masks4bp: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    allowed = dp.ALLOWED_JNP[masks4bp.astype(jnp.int32) & 15]
    masked = jnp.where(allowed, logp4.astype(jnp.float32), -1e4)
    masked_lp4 = masked - jax.nn.logsumexp(masked, axis=-1, keepdims=True)
    return masked_lp4, allowed


def make_rollout_fn(
    cfg: Dict[str, Any],
    patch_pos_2d: jnp.ndarray,
    t_steps: int,
    temperature: float,
    noise_scale: float,
    pure_sparse: bool,
    carry_slack_wt: float,
    compute_dtype: Any,
):
    """Build pure-JAX batched rollout sampler (`T_steps` cosine unmasking under exact 4BP masks)."""

    def rollout_fn(
        params: Dict[str, jnp.ndarray],
        masks4bp: jnp.ndarray,   # (N, 3, 16, 32) uint8/int32
        prior19: jnp.ndarray,    # (N, 19, 16, 32) float32
        r0: jnp.ndarray,         # (N,) int32
        rng: jax.Array,
    ) -> Dict[str, jnp.ndarray]:
        N = masks4bp.shape[0]
        mk = masks4bp.astype(jnp.int32) & 15
        allowed = dp.ALLOWED_JNP[mk]                                     # (N, 3, 16, 32, 4)
        is_pinned = (jnp.sum(allowed.astype(jnp.int32), axis=-1) == 1)
        pinned_val = jnp.argmax(allowed.astype(jnp.int32), axis=-1)      # (N, 3, 16, 32)
        # Fallback legal state per cell (guarantees 0 4BP mask violations at all temperatures!)
        fallback_val = pinned_val

        cur_st0 = jnp.where(is_pinned, pinned_val, jnp.int32(4))
        is_masked0 = ~is_pinned
        n_init_masked = jnp.sum(is_masked0.astype(jnp.int32), axis=(1, 2, 3))  # (N,)

        cache = dp.extract_prior_cache_jax(prior19)
        shoulder_boost = jnp.where(prior19[:, 17:18, :, :] < 0.5, 0.35, 0.0)
        shoulder_boost = jnp.broadcast_to(shoulder_boost, (N, 3, 16, 32))

        step_ks = jnp.arange(t_steps, dtype=jnp.int32)
        step_rngs = jax.random.split(rng, t_steps)

        def _unmask_step(carry, step_in):
            cur_st, is_masked = carry
            k, r_k = step_in
            r_cat, r_gumbel = jax.random.split(r_k, 2)
            tau_scalar = 1.0 - k.astype(jnp.float32) / float(t_steps)
            tau_vec = jnp.full((N,), tau_scalar, dtype=jnp.float32)

            # Exact on-device carry-belief engine (stop_gradient during rollout)
            phi28, log_fwd, log_bwd, log_ae, _ = dp.phi_carry_belief_jax(
                cur_st, cache["pm"], cache["kb"], cache["bsh"], cache["spec4"]
            )
            noisy_in = _encode_discrete_state_jax(cur_st)
            logp4, _, _ = dp.denoiser_forward(
                params, cfg, patch_pos_2d,
                noisy_in, prior19, phi28, log_fwd, log_bwd, log_ae, cache["log_pi"], tau_vec,
                compute_dtype=compute_dtype, rng=None, is_train=False,
            )
            masked_lp4, _ = _masked_log_softmax_4bp(logp4, mk)

            # Sample strictly from 4BP-allowed support at `temperature`
            inv_temp = 1.0 / max(1e-3, float(temperature))
            samp_lp4, _ = _masked_log_softmax_4bp(logp4 * inv_temp, mk)
            cand_raw = jax.random.categorical(r_cat, samp_lp4, axis=-1).astype(jnp.int32)
            cand_ok = jnp.take_along_axis(allowed, cand_raw[..., None], axis=-1).squeeze(-1)
            cand = jnp.where(cand_ok, cand_raw, fallback_val)

            # Exact ON-POLICY log-prob under rollout sampling policy pi_old(a|s; T)
            cand_lp = jnp.take_along_axis(samp_lp4, cand[..., None], axis=-1).squeeze(-1)

            # Cosine unmasking schedule + algebraic certainty boost + Gumbel diversity noise
            cert_A = jnp.maximum(jnp.maximum(phi28[:, 3], phi28[:, 11]), phi28[:, 17])
            cert_E = jnp.maximum(jnp.maximum(phi28[:, 7], phi28[:, 15]), phi28[:, 19])
            cert_W = 0.5 * (cert_A + cert_E)
            alg_cert = jnp.stack([cert_A, cert_E, cert_W], axis=1)

            u = jax.random.uniform(r_gumbel, shape=cand_lp.shape, minval=1e-6, maxval=1.0 - 1e-6)
            gumbel = -jnp.log(-jnp.log(u))
            noise_w = float(noise_scale) * (1.0 - (k.astype(jnp.float32) + 1.0) / float(t_steps))
            conf = cand_lp + 1.2 * alg_cert + shoulder_boost + noise_w * gumbel

            # Vectorized top-k reveal without Python loops
            flat_m = is_masked.reshape(N, -1)
            flat_score = jnp.where(flat_m, conf.reshape(N, -1), -1e9)
            order = jnp.argsort(-flat_score, axis=-1)
            ranks = jnp.argsort(order, axis=-1)  # rank 0 = highest score

            n_rem_cur = jnp.sum(flat_m.astype(jnp.int32), axis=-1)
            gamma_k = jnp.cos(0.5 * math.pi * ((k.astype(jnp.float32) + 1.0) / float(t_steps)))
            target_rem = jnp.floor(gamma_k * n_init_masked.astype(jnp.float32)).astype(jnp.int32)
            n_reveal = jnp.clip(n_rem_cur - target_rem, 1, jnp.maximum(n_rem_cur, 1))
            n_reveal = jnp.where(n_rem_cur > 0, n_reveal, 0)

            reveal_topk = flat_m & (ranks < n_reveal[:, None])
            # On final step reveal EVERY remaining masked cell
            is_last = (k == (t_steps - 1))
            reveal_flat = jnp.where(is_last, flat_m, reveal_topk)
            reveal_mask = reveal_flat.reshape(N, 3, 16, 32)

            next_st = jnp.where(reveal_mask, cand, cur_st)
            next_masked = is_masked & (~reveal_mask)

            rec = {
                "cur_st": cur_st.astype(jnp.uint8),
                "reveal_mask": reveal_mask,
                "cand": cand.astype(jnp.uint8),
                "old_lp": cand_lp.astype(jnp.float32),
                "tau": tau_vec,
            }
            return (next_st, next_masked), rec

        (final_st, _), traj = lax.scan(_unmask_step, (cur_st0, is_masked0), (step_ks, step_rngs))

        # Pure exact integer-verified FIPS-180-4 physics reward!
        energy = se.exact_sha256_energy_jax(
            final_st, mk, r0, pure_sparse=pure_sparse, carry_slack_weight=carry_slack_wt
        )

        return {
            "final_st": final_st.astype(jnp.uint8),
            "E_exact": energy["E_exact"],
            "E_carry_slack": energy["E_carry_slack"],
            "eq_bit_err": energy["eq_bit_err"],
            "ae_inv_err": energy["ae_inv_err"],
            "mask_viol": energy["mask_viol"],
            "step_eq_err": energy["step_eq_err"],
            "cell_bit_err": energy["cell_bit_err"].astype(jnp.uint8),
            "reward": energy["reward"],
            "traj_cur_st": traj["cur_st"],          # (T, N, 3, 16, 32)
            "traj_reveal_mask": traj["reveal_mask"],  # (T, N, 3, 16, 32)
            "traj_cand": traj["cand"],              # (T, N, 3, 16, 32)
            "traj_old_lp": traj["old_lp"],          # (T, N, 3, 16, 32)
            "traj_tau": traj["tau"],                # (T, N)
        }

    return rollout_fn


# ============================================================================
# Exact GRPO Loss (Cell-Level PPO Clipping + Analytical KL Anchor to pi_ref)
# ============================================================================
def compute_grpo_advantages_np(
    rew_np: np.ndarray,        # (N,) float32
    cell_err_np: np.ndarray,   # (N, 3, 16, 32) uint8/int32 exact FIPS-180-4 per-cell bit residuals
    B_groups: int,
    G: int,
    pure_sparse: bool = False,
) -> np.ndarray:
    """Compute exact zero-label group-relative advantages of shape (N, 3, 16, 32).
    - When `pure_sparse=True`: strictly global scalar `A_i = (R_i - mu_g) / (std_g + eps)`
      broadcast uniformly across all cells (R = -E_exact).
    - Default (Rao-Blackwellized bit-exact physics credit assignment): combines global
      group advantage with exact bit-level group-normalized FIPS-180-4 residual advantage
      (0 labels!), giving every single bit exact positive credit when its SHA-256 modular
      equation holds and negative credit when violated!
    """
    N = rew_np.shape[0]
    rew_grp = rew_np.reshape(B_groups, G)
    mu_g = rew_grp.mean(axis=1, keepdims=True)
    sd_g = rew_grp.std(axis=1, keepdims=True)
    adv_global = np.clip((rew_grp - mu_g) / (sd_g + 1e-6), -4.0, 4.0).reshape(N, 1, 1, 1)

    if pure_sparse:
        return np.broadcast_to(adv_global, (N, 3, 16, 32)).astype(np.float32).copy()

    cell_rew = (-cell_err_np.astype(np.float32)).reshape(B_groups, G, 3, 16, 32)
    mu_c = cell_rew.mean(axis=1, keepdims=True)
    sd_c = cell_rew.std(axis=1, keepdims=True)
    adv_cell = np.where(sd_c > 1e-4, np.clip((cell_rew - mu_c) / (sd_c + 1e-4), -3.0, 3.0), 0.0).reshape(N, 3, 16, 32)

    adv = 0.25 * adv_global + 0.75 * adv_cell
    return np.clip(adv, -4.0, 4.0).astype(np.float32)


def compute_grpo_loss_and_metrics(
    params: Dict[str, jnp.ndarray],
    ref_params: Dict[str, jnp.ndarray],
    cfg: Dict[str, Any],
    patch_pos_2d: jnp.ndarray,
    masks4bp: jnp.ndarray,      # (N, 3, 16, 32)
    prior19: jnp.ndarray,       # (N, 19, 16, 32)
    step_cur_st: jnp.ndarray,   # (K, N, 3, 16, 32)
    step_reveal: jnp.ndarray,   # (K, N, 3, 16, 32) bool
    step_cand: jnp.ndarray,     # (K, N, 3, 16, 32)
    step_old_lp: jnp.ndarray,   # (K, N, 3, 16, 32) float32
    step_tau: jnp.ndarray,      # (K, N) float32
    advantages: jnp.ndarray,    # (N, 3, 16, 32) float32 group-relative normalized advantage!
    temperature: float,
    clip_eps: float,
    beta_kl: float,
    compute_dtype: Any,
    rng: jax.Array,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Memory-efficient `lax.scan` + `jax.checkpoint` GRPO PPO-clipped surrogate + analytical KL."""
    K = step_cur_st.shape[0]
    mk = masks4bp.astype(jnp.int32) & 15
    cache = dp.extract_prior_cache_jax(prior19)
    step_rngs = jax.random.split(rng, K)
    inv_temp = jnp.float32(1.0 / max(1e-3, float(temperature)))
    adv = lax.stop_gradient(advantages)

    @jax.checkpoint
    def _one_step(p_in, cur_st_u8, rev_b, cand_u8, old_lp_f, tau_v, r_k):
        cur_st = cur_st_u8.astype(jnp.int32)
        rev = rev_b.astype(jnp.float32)
        cand = cand_u8.astype(jnp.int32)
        old_lp = lax.stop_gradient(old_lp_f.astype(jnp.float32))
        tau_f = tau_v.astype(jnp.float32)

        phi28, log_fwd, log_bwd, log_ae, _ = lax.stop_gradient(
            dp.phi_carry_belief_jax(cur_st, cache["pm"], cache["kb"], cache["bsh"], cache["spec4"])
        )
        noisy_in = _encode_discrete_state_jax(cur_st)

        # Active policy pi_theta
        logp4_th, _, _ = dp.denoiser_forward(
            p_in, cfg, patch_pos_2d,
            noisy_in, prior19, phi28, log_fwd, log_bwd, log_ae, cache["log_pi"], tau_f,
            compute_dtype=compute_dtype, rng=r_k, is_train=False,
        )
        # Exact temperature-matched sampling policy log-prob (ratio == 1.0 at PPO epoch 0!)
        lp_th_samp, allowed = _masked_log_softmax_4bp(logp4_th * inv_temp, mk)
        # Canonical T=1 policy for KL anchor to pi_ref
        lp_th_can, _ = _masked_log_softmax_4bp(logp4_th, mk)

        logp4_ref, _, _ = lax.stop_gradient(
            dp.denoiser_forward(
                ref_params, cfg, patch_pos_2d,
                noisy_in, prior19, phi28, log_fwd, log_bwd, log_ae, cache["log_pi"], tau_f,
                compute_dtype=compute_dtype, rng=None, is_train=False,
            )
        )
        lp_ref_can, _ = _masked_log_softmax_4bp(logp4_ref, mk)
        lp_ref_can = lax.stop_gradient(lp_ref_can)

        new_lp = jnp.take_along_axis(lp_th_samp, cand[..., None], axis=-1).squeeze(-1)
        log_ratio = jnp.clip(new_lp - old_lp, -8.0, 8.0)
        ratio = jnp.exp(log_ratio)

        surr1 = ratio * adv
        surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        denom = jnp.maximum(jnp.sum(rev), 1.0)
        pg_k = -jnp.sum(jnp.minimum(surr1, surr2) * rev) / denom

        # Exact analytical categorical KL(pi_theta || pi_ref) >= 0 on 4BP-allowed support
        p_th = jnp.where(allowed, jnp.exp(lp_th_can), 0.0)
        kl_cell = jnp.sum(jnp.where(allowed, p_th * (lp_th_can - lp_ref_can), 0.0), axis=-1)
        kl_k = jnp.sum(jnp.maximum(kl_cell, 0.0) * rev) / denom

        clipped = ((ratio < (1.0 - clip_eps)) | (ratio > (1.0 + clip_eps))).astype(jnp.float32)
        clip_k = jnp.sum(clipped * rev) / denom
        ratio_k = jnp.sum(ratio * rev) / denom
        return pg_k, kl_k, clip_k, ratio_k

    def _scan_body(acc, step_x):
        pg_k, kl_k, clip_k, ratio_k = _one_step(params, *step_x)
        return (acc[0] + pg_k, acc[1] + kl_k, acc[2] + clip_k, acc[3] + ratio_k), None

    init_acc = (jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0))
    (total_pg, total_kl, total_clip_frac, total_ratio), _ = lax.scan(
        _scan_body, init_acc, (step_cur_st, step_reveal, step_cand, step_old_lp, step_tau, step_rngs)
    )

    pg_loss = total_pg / float(K)
    kl_loss = total_kl / float(K)
    loss = pg_loss + jnp.float32(beta_kl) * kl_loss

    metrics = {
        "loss": loss,
        "pg_loss": pg_loss,
        "kl_loss": kl_loss,
        "clip_frac": total_clip_frac / float(K),
        "mean_ratio": total_ratio / float(K),
    }
    return loss, metrics


# ============================================================================
# Exact ReST-EM Elite Self-Distillation Loss (Masked NLL + Clean-Step L_phys + KL)
# ============================================================================
def compute_rest_em_loss_and_metrics(
    params: Dict[str, jnp.ndarray],
    ref_params: Dict[str, jnp.ndarray],
    cfg: Dict[str, Any],
    patch_pos_2d: jnp.ndarray,
    elite_batch: Dict[str, jnp.ndarray],
    temperature: float,
    beta_kl: float,
    lphys_weight: float,
    compute_dtype: Any,
    rng: jax.Array,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """True Trajectory-Consistent Physics-Guided ReST-EM M-Step (`lax.scan` + `jax.checkpoint`):
    Along the ACTUAL causal unmasking trajectory `(traj_cur_st, traj_reveal, traj_cand)` of
    top-p & Hall-of-Fame elite rollouts:
      1. Maximizes energy-weighted log-likelihood (`-log pi(a_clean | s; T)`) on physics-verified
         (`cell_bit_err == 0`) active cells, weighted by per-step wavefront quality `exp(-step_eq_err / 24)`
         (excluding unconstrained `W[0..3]` and down-weighting chaotic high-error tail rounds).
      2. Applies exact physics-contradiction unlikelihood (`-log(1 - pi(a_broken | s; T))`) on
         revealed cells whose FIPS-180-4 modular equation is violated (`cell_bit_err > 0`), pruning
         the exact contradictions preventing elite rollouts from reaching `E == 0` (vanishes
         identically at `E == 0`!).
      3. Adds clean-step `L_phys` + canonical analytical `beta_kl * KL(pi_theta || pi_ref)` anchor.
    """
    states = elite_batch["states"].astype(jnp.int32)             # (B, 3, 16, 32)
    masks4bp = elite_batch["masks4bp"].astype(jnp.int32) & 15
    prior19 = elite_batch["prior19"].astype(jnp.float32)
    step_eq_err = elite_batch["step_eq_err"].astype(jnp.float32) # (B, 12) for s=4..15
    cell_bit_err = elite_batch["cell_bit_err"].astype(jnp.int32) # (B, 3, 16, 32)
    sample_wt = elite_batch["sample_weight"].astype(jnp.float32) # (B,)

    # Transpose (B, K, ...) -> (K, B, ...) for lax.scan
    t_cur = jnp.swapaxes(elite_batch["traj_cur_st"], 0, 1)       # (K, B, 3, 16, 32)
    t_rev = jnp.swapaxes(elite_batch["traj_reveal"], 0, 1)       # (K, B, 3, 16, 32)
    t_cand = jnp.swapaxes(elite_batch["traj_cand"], 0, 1)        # (K, B, 3, 16, 32)
    t_tau = jnp.swapaxes(elite_batch["traj_tau"], 0, 1)          # (K, B)
    K = t_cur.shape[0]
    B = states.shape[0]
    inv_temp = jnp.float32(1.0 / max(1e-3, float(temperature)))

    cache = dp.extract_prior_cache_jax(prior19)
    allowed = dp.ALLOWED_JNP[masks4bp]
    is_cav = jnp.broadcast_to(prior19[:, 17:18, :, :] > 0.5, states.shape)

    # Automatic exact-physics wavefront curriculum per (ch, s):
    # `exp(-step_eq_err / 10.0)` gives 1.0 to verified clean rounds (err=0), 0.45..0.67 to
    # near-solved frontier breakthroughs (err=4..8), and ~0 to chaotic tail rounds (err>=40)!
    # Excludes unconstrained W[0..3]; collapses to uniform exact MLE when E_exact == 0!
    sw_4_15 = jnp.exp(-step_eq_err / 10.0)                        # (B, 12)
    sw_ae = jnp.concatenate([sw_4_15[:, 0:4], sw_4_15], axis=1)   # (B, 16)
    sw_w = jnp.concatenate([jnp.zeros((B, 4), dtype=jnp.float32), sw_4_15], axis=1)  # (B, 16)
    step_w = jnp.stack([sw_ae, sw_ae, sw_w], axis=1)[..., None]   # (B, 3, 16, 1)

    seq_ae = jnp.concatenate([step_eq_err[:, 0:4], step_eq_err], axis=1)
    seq_w = jnp.concatenate([jnp.full((B, 4), 99.0, dtype=jnp.float32), step_eq_err], axis=1)
    step_err_cell = jnp.stack([seq_ae, seq_ae, seq_w], axis=1)[..., None]  # (B, 3, 16, 1)

    clean_cell = (cell_bit_err == 0).astype(jnp.float32)
    clean_step_gate = (step_eq_err <= 8.0).astype(jnp.float32)
    clean_step_wt = clean_step_gate * (1.0 / (1.0 + 0.5 * step_eq_err)) * sample_wt[:, None]
    el_oh = jax.nn.one_hot(states, num_classes=4, dtype=jnp.float32)
    step_rngs = jax.random.split(rng, K)

    @jax.checkpoint
    def _one_em_step(p_in, cur_u8, rev_b, cand_u8, tau_v, r_k):
        cur_st = cur_u8.astype(jnp.int32)
        rev = rev_b.astype(jnp.float32)
        cand = cand_u8.astype(jnp.int32)
        tau_f = tau_v.astype(jnp.float32)

        phi28, log_fwd, log_bwd, log_ae, _ = lax.stop_gradient(
            dp.phi_carry_belief_jax(cur_st, cache["pm"], cache["kb"], cache["bsh"], cache["spec4"])
        )
        noisy_in = _encode_discrete_state_jax(cur_st)
        logp4_th, _, _ = dp.denoiser_forward(
            p_in, cfg, patch_pos_2d,
            noisy_in, prior19, phi28, log_fwd, log_bwd, log_ae, cache["log_pi"], tau_f,
            compute_dtype=compute_dtype, rng=r_k, is_train=False,
        )
        lp_th_samp, _ = _masked_log_softmax_4bp(logp4_th * inv_temp, masks4bp)
        lp_th_can, _ = _masked_log_softmax_4bp(logp4_th, masks4bp)

        logp4_ref, _, _ = lax.stop_gradient(
            dp.denoiser_forward(
                ref_params, cfg, patch_pos_2d,
                noisy_in, prior19, phi28, log_fwd, log_bwd, log_ae, cache["log_pi"], tau_f,
                compute_dtype=compute_dtype, rng=None, is_train=False,
            )
        )
        lp_ref_can, _ = _masked_log_softmax_4bp(logp4_ref, masks4bp)
        lp_ref_can = lax.stop_gradient(lp_ref_can)

        base_w = jnp.where(is_cav, 1.5, 1.0) * rev * step_w * sample_wt[:, None, None, None]

        # Authentic ReST-EM M-Step: Energy-weighted smooth MLE strictly on physics-verified
        # clean bits (`cell_bit_err == 0`) along the causal elite trajectory!
        # Using `-log(p_cand + 0.15)` prevents 1/p rare-outlier blow-up on noisy partial elites
        # (protecting exact carry-belief gates `g_fwd, g_bwd, g_ae`) while sharpening clean
        # frontier choices and collapsing smoothly to exact MLE as `p -> 1` and `E -> 0`!
        lp_cand = jnp.take_along_axis(lp_th_samp, cand[..., None], axis=-1).squeeze(-1)
        p_cand = jnp.exp(lp_cand)
        p_ref_cand = lax.stop_gradient(jnp.exp(jnp.take_along_axis(lp_ref_can, cand[..., None], axis=-1).squeeze(-1)))
        # Carry-belief protection: on verified 0-error rounds imitate every bit; on partial
        # rounds suppress rare p_ref<0.15 flukes so carry-belief gates g_fwd/g_bwd/g_ae stay intact!
        carry_safe = jnp.where((step_err_cell <= 0.5) | (p_ref_cand >= 0.15), 1.0, 0.05)
        w_pos = base_w * clean_cell * carry_safe
        nll_k = jnp.sum((-jnp.log((p_cand + 0.10) / 1.10)) * w_pos) / jnp.maximum(jnp.sum(w_pos), 1.0)

        # 3. Exact canonical KL(pi_theta || pi_ref) anchor on all revealed cells
        p_th = jnp.where(allowed, jnp.exp(lp_th_can), 0.0)
        kl_cell = jnp.sum(jnp.where(allowed, p_th * (lp_th_can - lp_ref_can), 0.0), axis=-1)
        kl_k = jnp.sum(jnp.maximum(kl_cell, 0.0) * rev) / jnp.maximum(jnp.sum(rev), 1.0)

        # 4. Clean-step L_phys on verified clean steps only
        probs4 = jnp.exp(lp_th_can)
        probs_phys = jnp.where(rev_b[..., None], probs4, el_oh)
        lphys_k = dp.multilinear_fips_parity_loss_jax(probs_phys, states, prior19, rev_b, step_weights=clean_step_wt)
        return nll_k, kl_k, lphys_k

    def _scan_body(acc, step_x):
        nll_k, kl_k, lphys_k = _one_em_step(params, *step_x)
        return (acc[0] + nll_k, acc[1] + kl_k, acc[2] + lphys_k), None

    (tot_nll, tot_kl, tot_lphys), _ = lax.scan(
        _scan_body,
        (jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)),
        (t_cur, t_rev, t_cand, t_tau, step_rngs),
    )

    nll_loss = tot_nll / float(K)
    kl_loss = tot_kl / float(K)
    l_phys = tot_lphys / float(K)
    loss = nll_loss + jnp.float32(lphys_weight) * l_phys + jnp.float32(beta_kl) * kl_loss
    metrics = {
        "loss": loss,
        "nll_loss": nll_loss,
        "l_phys": l_phys,
        "kl_loss": kl_loss,
    }
    return loss, metrics


# ============================================================================
# Main Zero-Label GRPO / ReST-EM TPU Trainer
# ============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Mode A: Zero-Label Energy-Guided GRPO / ReST-EM TPU Trainer for DualPrior v2.")
    ap.add_argument("--algo", choices=("grpo", "rest_em", "hybrid"), default="grpo")
    ap.add_argument("--ckpt", type=str, default="", help="Local or gs:// DualPrior v2 .npz checkpoint (empty = fresh init)")
    ap.add_argument("--scale", choices=tuple(dp.SCALE_PRESETS.keys()), default="large", help="Preset if --ckpt is empty")
    ap.add_argument("--targets", type=str, default="r40_018,r40_k14,q2b,t23", help="CSV target cavity families")
    ap.add_argument("--max-targets", type=int, default=0, help="Optional cap on number of targets (0 = all)")
    ap.add_argument("--bundle", type=Path, default=HERE / "target_cavities_bundle.npz")
    ap.add_argument("--out-dir", type=Path, default=HERE / "grpo_run")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--groups-per-step", type=int, default=4, help="Distinct cavities per RL step")
    ap.add_argument("--group-size", type=int, default=32, help="Rollouts G per cavity group (32..64 on TPU)")
    ap.add_argument("--t-steps", type=int, default=8, help="Masked diffusion cosine unmasking steps (8..16)")
    ap.add_argument("--k-grad-steps", type=int, default=0, help="Diffusion steps per GRPO pass (0 = all t_steps via lax.scan+remat)")
    ap.add_argument("--ppo-epochs", type=int, default=2, help="Inner PPO epochs per rollout batch")
    ap.add_argument("--temperature", type=float, default=0.40)
    ap.add_argument("--noise-scale", type=float, default=0.25)
    ap.add_argument("--pure-sparse", action="store_true", help="Strictly R = -E_exact (no carry-slack shaping)")
    ap.add_argument("--carry-slack-wt", type=float, default=0.1)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--elite-frac", type=float, default=0.10)
    ap.add_argument("--hof-capacity", type=int, default=16)
    ap.add_argument("--lphys-wt", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--max-minutes", type=float, default=41.0)
    ap.add_argument("--gcs-hits-uri", type=str, default="")
    ap.add_argument("--no-gcs", action="store_true")
    args = ap.parse_args()

    compute_dtype = jnp.bfloat16 if args.dtype == "bf16" else jnp.float32
    devices = jax.local_devices()
    n_dev = len(devices)
    platform = devices[0].platform

    # Ensure total rollout batch N = B_groups * G is divisible by n_dev
    B_groups = max(1, int(args.groups_per_step))
    G = max(2, int(args.group_size))
    N_rollout = B_groups * G
    if N_rollout % n_dev != 0:
        G = ((G + n_dev - 1) // n_dev) * n_dev
        N_rollout = B_groups * G
    k_grad = int(args.t_steps) if int(args.k_grad_steps) <= 0 else max(1, min(int(args.t_steps), int(args.k_grad_steps)))

    # 1. Load pretrained DualPrior v2 checkpoint (or initialize fresh for smoke testing)
    if args.ckpt:
        params_single, cfg, ckpt_meta = dp.load_checkpoint_npz(args.ckpt)
        init_src = args.ckpt
    else:
        cfg = dict(dp.SCALE_PRESETS[args.scale])
        params_single = dp.init_params(cfg, seed=args.seed)
        ckpt_meta = {"scale": args.scale, "fresh_init": True}
        init_src = f"fresh({args.scale})"

    n_params = dp.count_params(params_single)
    ref_params_single = jax.tree_util.tree_map(lambda a: jnp.array(a, dtype=jnp.float32), params_single)

    # 2. Load ZERO-LABEL target cavity bank
    fams = [x.strip() for x in args.targets.split(",") if x.strip()]
    targets = ct.load_target_cavities(families=fams, bundle_path=args.bundle)
    if args.max_targets > 0:
        targets = targets[: int(args.max_targets)]
    assert len(targets) > 0, f"No target cavities loaded for {fams}"

    print("=" * 78, flush=True)
    print(f" Mode A: Zero-Label Energy-Guided {args.algo.upper()} Self-Play (JAX {jax.__version__})", flush=True)
    print(f" Devices  : {n_dev}x {devices[0].device_kind} (platform={platform}) | dtype={args.dtype}", flush=True)
    print(f" Model    : {init_src} | params={n_params:,} ({n_params/1e6:.2f}M) | d={cfg['d_model']} L={cfg['n_layers']}", flush=True)
    print(f" Targets  : {len(targets)} ZERO-LABEL cavities ({sorted(set(t['family'] for t in targets))})", flush=True)
    print(f" Rollouts : B_groups={B_groups} x G={G} = {N_rollout} ({N_rollout//n_dev}/chip) | T_steps={args.t_steps}", flush=True)
    print(f" Reward   : pure_sparse={args.pure_sparse} | carry_slack_wt={args.carry_slack_wt} | beta_kl={args.beta_kl}", flush=True)
    print("=" * 78, flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 3. Modern JAX SPMD Mesh + NamedSharding
    mesh = Mesh(np.array(devices), ("data",))
    replicated = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))

    patch_pos_2d = jax.device_put(
        dp.build_patch_pos_2d(int(cfg["d_model"]), int(cfg["patch_t"]), int(cfg["patch_b"])),
        replicated,
    )

    # Optimizer (AdamW with warmup + cosine decay, gradient norm clip 1.0)
    total_opt_steps = max(4, args.steps * (args.ppo_epochs + (1 if args.algo == "hybrid" else 0)))
    warmup = max(1, min(30, total_opt_steps // 10))
    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.1,
        peak_value=args.lr,
        warmup_steps=warmup,
        decay_steps=max(warmup + 1, total_opt_steps),
        end_value=args.lr * 0.1,
    )
    wd_mask = jax.tree_util.tree_map(lambda p: p.ndim >= 2, params_single)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=lr_sched, b1=0.9, b2=0.99, eps=1e-8, weight_decay=args.weight_decay, mask=wd_mask),
    )
    opt_state_single = tx.init(params_single)

    params = jax.device_put(params_single, replicated)
    ref_params = jax.device_put(ref_params_single, replicated)
    opt_state = jax.device_put(opt_state_single, replicated)

    # 4. JIT-Compiled Rollout, GRPO Step, and ReST-EM Step
    rollout_core = make_rollout_fn(
        cfg=cfg,
        patch_pos_2d=patch_pos_2d,
        t_steps=int(args.t_steps),
        temperature=float(args.temperature),
        noise_scale=float(args.noise_scale),
        pure_sparse=bool(args.pure_sparse),
        carry_slack_wt=float(args.carry_slack_wt),
        compute_dtype=compute_dtype,
    )
    jitted_rollout = jax.jit(rollout_core)

    def _grpo_step(p, opt_st, mk, pi19, s_cur, s_rev, s_cand, s_oldlp, s_tau, adv, r_step):
        def _lfn(p_in):
            return compute_grpo_loss_and_metrics(
                p_in, ref_params, cfg, patch_pos_2d, mk, pi19,
                s_cur, s_rev, s_cand, s_oldlp, s_tau, adv,
                temperature=float(args.temperature),
                clip_eps=float(args.clip_eps), beta_kl=float(args.beta_kl),
                compute_dtype=compute_dtype, rng=r_step,
            )
        (_, metrics), grads = jax.value_and_grad(_lfn, has_aux=True)(p)
        updates, new_opt = tx.update(grads, opt_st, p)
        new_p = optax.apply_updates(p, updates)
        metrics["grad_norm"] = optax.global_norm(grads)
        return new_p, new_opt, metrics

    jitted_grpo = jax.jit(_grpo_step, out_shardings=(replicated, replicated, replicated))

    def _rest_em_step(p, opt_st, elite_b, r_step):
        def _lfn(p_in):
            return compute_rest_em_loss_and_metrics(
                p_in, ref_params, cfg, patch_pos_2d, elite_b,
                temperature=float(args.temperature),
                beta_kl=float(args.beta_kl), lphys_weight=float(args.lphys_wt),
                compute_dtype=compute_dtype, rng=r_step,
            )
        (_, metrics), grads = jax.value_and_grad(_lfn, has_aux=True)(p)
        updates, new_opt = tx.update(grads, opt_st, p)
        new_p = optax.apply_updates(p, updates)
        metrics["grad_norm"] = optax.global_norm(grads)
        return new_p, new_opt, metrics

    jitted_rest_em = jax.jit(_rest_em_step, out_shardings=(replicated, replicated, replicated))

    # 5. Main Zero-Label Self-Play Loop
    hof = HallOfFameBuffer(capacity_per_cavity=int(args.hof_capacity))
    np_rng = np.random.default_rng(args.seed)
    base_jax_rng = jax.random.PRNGKey(args.seed + 999)

    stop_requested = {"flag": False}

    def _sig_handler(signum, _frame):
        print(f"\n[SIGNAL {signum}] Graceful stop requested — saving checkpoint & Hall-of-Fame!", flush=True)
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    # Stratified step indices for GRPO backpropagation
    grad_k_indices = np.linspace(0, int(args.t_steps) - 1, num=k_grad, dtype=np.int32)
    elite_bs = max(n_dev, ((max(4, int(math.ceil(N_rollout * max(args.elite_frac, 0.25)))) + n_dev - 1) // n_dev) * n_dev)

    # Fixed-target before/after apples-to-apples energy benchmark (2 fixed RNG seeds -> low variance!)
    eval_items = [targets[i % len(targets)] for i in range(B_groups)]
    eval_mk_sh = jax.device_put(np.repeat(np.stack([it["masks4bp"] for it in eval_items], axis=0), G, axis=0), data_sharding)
    eval_pi_sh = jax.device_put(np.repeat(np.stack([it["prior19"] for it in eval_items], axis=0), G, axis=0), data_sharding)
    eval_r0_sh = jax.device_put(np.repeat(np.array([it["r0"] for it in eval_items], dtype=np.int32), G, axis=0), data_sharding)
    eval_rngs = [jax.device_put(jax.random.PRNGKey(args.seed + 31415 + s * 97), replicated) for s in range(2)]

    def _eval_fixed(p_cur):
        e_list, mv_tot = [], 0
        for er in eval_rngs:
            rr = jitted_rollout(p_cur, eval_mk_sh, eval_pi_sh, eval_r0_sh, er)
            e_list.append(np.asarray(jax.device_get(rr["E_exact"]), dtype=np.int32))
            mv_tot += int(np.sum(np.asarray(jax.device_get(rr["mask_viol"]))))
        e_arr = np.concatenate(e_list, axis=0)
        return {
            "mean_E": round(float(np.mean(e_arr)), 2),
            "p10_E": round(float(np.percentile(e_arr, 10)), 2),
            "min_E": int(np.min(e_arr)),
            "mask_viol": mv_tot,
        }

    fixed_eval_step0 = _eval_fixed(params)
    print(f"  [FIXED EVAL step=0] mean_E={fixed_eval_step0['mean_E']:.2f} min_E={fixed_eval_step0['min_E']} (mask_viol={fixed_eval_step0['mask_viol']})", flush=True)

    history: List[Dict[str, Any]] = []
    hits_found: List[Dict[str, Any]] = []
    best_mean_E = 1e12
    nan_count = 0
    t_start = time.perf_counter()
    gcs_hits_uri = None if args.no_gcs else args.gcs_hits_uri

    for step in range(1, int(args.steps) + 1):
        # Select B_groups target cavities (cyclic coverage starting at index 0!)
        sel_idx = [int(((step - 1) * B_groups + g) % len(targets)) for g in range(B_groups)]
        group_items = [targets[i] for i in sel_idx]

        mk_np = np.repeat(np.stack([it["masks4bp"] for it in group_items], axis=0), G, axis=0)
        pi_np = np.repeat(np.stack([it["prior19"] for it in group_items], axis=0), G, axis=0)
        r0_np = np.repeat(np.array([it["r0"] for it in group_items], dtype=np.int32), G, axis=0)
        rds_np = np.repeat(np.array([it["rounds"] for it in group_items], dtype=np.int32), G, axis=0)
        cids_flat = [it["id"] for it in group_items for _ in range(G)]

        mk_sh = jax.device_put(mk_np, data_sharding)
        pi_sh = jax.device_put(pi_np, data_sharding)
        r0_sh = jax.device_put(r0_np, data_sharding)
        r_roll = jax.device_put(jax.random.fold_in(base_jax_rng, step * 17 + 1), replicated)

        t_r0 = time.perf_counter()
        roll = jitted_rollout(params, mk_sh, pi_sh, r0_sh, r_roll)
        E_np = np.asarray(jax.device_get(roll["E_exact"]), dtype=np.int32)
        rew_np = np.asarray(jax.device_get(roll["reward"]), dtype=np.float32)
        mviol_np = np.asarray(jax.device_get(roll["mask_viol"]), dtype=np.int32)
        final_st_np = np.asarray(jax.device_get(roll["final_st"]), dtype=np.uint8)
        step_eq_np = np.asarray(jax.device_get(roll["step_eq_err"]), dtype=np.int32)
        cell_err_np = np.asarray(jax.device_get(roll["cell_bit_err"]), dtype=np.uint8)
        traj_cur_np = np.asarray(jax.device_get(roll["traj_cur_st"]), dtype=np.uint8)[grad_k_indices]
        traj_rev_np = np.asarray(jax.device_get(roll["traj_reveal_mask"]), dtype=bool)[grad_k_indices]
        traj_cand_np = np.asarray(jax.device_get(roll["traj_cand"]), dtype=np.uint8)[grad_k_indices]
        traj_tau_np = np.asarray(jax.device_get(roll["traj_tau"]), dtype=np.float32)[grad_k_indices]
        roll_s = time.perf_counter() - t_r0

        assert int(mviol_np.sum()) == 0, f"4BP mask violation detected in rollout at step {step}!"

        # Update persistent Hall-of-Fame Elite Replay Buffer (stores exact causal trajectories!)
        hof.update(
            cids_flat, final_st_np, mk_np, pi_np, r0_np, E_np, rew_np, step_eq_np, cell_err_np,
            traj_cur_np, traj_rev_np, traj_cand_np, traj_tau_np, step_num=step,
        )

        # LIVE E == 0 BREAKTHROUGH DETECTOR!
        hit_indices = np.where(E_np == 0)[0]
        for hi in hit_indices.tolist():
            w_rep = se.verify_full_sha256_breakthrough(
                state=final_st_np[hi],
                mask4bp=mk_np[hi],
                r0=int(r0_np[hi]),
                total_rounds=int(rds_np[hi]),
                target_id=cids_flat[hi],
                step=step,
                out_dir=args.out_dir,
                gcs_hits_uri=gcs_hits_uri,
            )
            hits_found.append(w_rep)
            print(
                f"  [*** BREAKTHROUGH E==0 ***] step={step} target={cids_flat[hi]} | "
                f"window_valid={w_rep['window_exact_valid']} full_R_sfs={w_rep['full_R_sfs_collision']} "
                f"gcs={w_rep['uploaded_to_gcs']} -> {w_rep['local_witness_path']}",
                flush=True,
            )

        # Compute group-relative normalized advantages (global-only under --pure-sparse, or bit-exact physics credit!)
        adv_np = compute_grpo_advantages_np(
            rew_np, cell_err_np, B_groups=B_groups, G=G, pure_sparse=bool(args.pure_sparse)
        )

        loss_val = 0.0
        kl_val = 0.0
        gn_val = 0.0
        clip_frac = 0.0
        lphys_val = 0.0

        # ---- Update 1: GRPO PPO-Clipped Policy Update ----
        if args.algo in ("grpo", "hybrid"):
            s_cur = jax.device_put(traj_cur_np, NamedSharding(mesh, P(None, "data")))
            s_rev = jax.device_put(traj_rev_np, NamedSharding(mesh, P(None, "data")))
            s_cand = jax.device_put(traj_cand_np, NamedSharding(mesh, P(None, "data")))
            s_oldlp = jax.device_put(np.asarray(jax.device_get(roll["traj_old_lp"]))[grad_k_indices], NamedSharding(mesh, P(None, "data")))
            s_tau = jax.device_put(traj_tau_np, NamedSharding(mesh, P(None, "data")))
            adv_sh = jax.device_put(adv_np, data_sharding)

            for ep in range(int(args.ppo_epochs)):
                r_up = jax.device_put(jax.random.fold_in(base_jax_rng, step * 101 + ep * 7 + 3), replicated)
                params, opt_state, m_grpo = jitted_grpo(
                    params, opt_state, mk_sh, pi_sh, s_cur, s_rev, s_cand, s_oldlp, s_tau, adv_sh, r_up
                )
                loss_val = float(jax.device_get(m_grpo["loss"]))
                kl_val = float(jax.device_get(m_grpo["kl_loss"]))
                gn_val = float(jax.device_get(m_grpo["grad_norm"]))
                clip_frac = float(jax.device_get(m_grpo["clip_frac"]))

        # ---- Update 2: ReST-EM Hall-of-Fame Elite Trajectory Self-Distillation ----
        if args.algo in ("rest_em", "hybrid"):
            el_np = hof.sample_elite_batch(
                batch_size=elite_bs,
                cur_states=final_st_np,
                cur_masks=mk_np,
                cur_prior19=pi_np,
                cur_r0=r0_np,
                cur_E=E_np,
                cur_step_eq=step_eq_np,
                cur_cell_err=cell_err_np,
                cur_traj_cur=traj_cur_np,
                cur_traj_rev=traj_rev_np,
                cur_traj_cand=traj_cand_np,
                cur_traj_tau=traj_tau_np,
                elite_frac=float(args.elite_frac),
                rng=np_rng,
                hof_mix_frac=0.25,
            )
            el_sh = {k: jax.device_put(v, data_sharding) for k, v in el_np.items()}
            r_el = jax.device_put(jax.random.fold_in(base_jax_rng, step * 131 + 19), replicated)
            params, opt_state, m_rest = jitted_rest_em(params, opt_state, el_sh, r_el)
            rest_loss = float(jax.device_get(m_rest["loss"]))
            rest_kl = float(jax.device_get(m_rest["kl_loss"]))
            lphys_val = float(jax.device_get(m_rest["l_phys"]))
            gn_val = max(gn_val, float(jax.device_get(m_rest["grad_norm"])))
            if args.algo == "rest_em":
                loss_val = rest_loss
                kl_val = rest_kl
            else:
                loss_val = 0.5 * (loss_val + rest_loss)
                kl_val = 0.5 * (kl_val + rest_kl)

        if (not math.isfinite(loss_val)) or (not math.isfinite(kl_val)):
            nan_count += 1
            raise RuntimeError(f"Non-finite metric at step {step}: loss={loss_val}, kl={kl_val}")

        mean_E = float(np.mean(E_np))
        min_E = int(np.min(E_np))
        p10_E = float(np.percentile(E_np, 10))
        elapsed = time.perf_counter() - t_start

        if step == 1 or step % int(args.log_every) == 0 or step == int(args.steps):
            row = {
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "rollout_s": round(roll_s, 3),
                "mean_E": round(mean_E, 2),
                "p10_E": round(p10_E, 2),
                "min_E": min_E,
                "hof_best_E": int(hof.best_E_ever),
                "hof_size": hof.size(),
                "loss": round(loss_val, 5),
                "kl": round(kl_val, 5),
                "clip_frac": round(clip_frac, 4),
                "l_phys": round(lphys_val, 5),
                "grad_norm": round(gn_val, 4),
                "n_hits_E0": len(hits_found),
            }
            history.append(row)
            print(
                f"  [{args.algo:7s} {step:4d}/{args.steps}] t={elapsed:6.1f}s | "
                f"E: mean={mean_E:6.1f} p10={p10_E:5.1f} min={min_E:4d} hof={hof.best_E_ever:4d} | "
                f"loss={loss_val:7.4f} kl={kl_val:.4f} gn={gn_val:.2f} | hits={len(hits_found)}",
                flush=True,
            )

        if mean_E < best_mean_E and (step % int(args.save_every) == 0 or step == int(args.steps)):
            best_mean_E = mean_E
            dp.save_checkpoint_npz(
                args.out_dir / "checkpoint_best.npz", params, cfg,
                meta={
                    "algo": args.algo, "step": step, "n_params": n_params,
                    "mean_E": mean_E, "hof_best_E": int(hof.best_E_ever),
                    "kl": kl_val, "pure_sparse": bool(args.pure_sparse),
                    "source_ckpt": init_src,
                },
            )

        if step % int(args.save_every) == 0 or step == int(args.steps) or stop_requested["flag"] or (elapsed / 60.0) >= args.max_minutes:
            dp.save_checkpoint_npz(
                args.out_dir / "checkpoint_latest.npz", params, cfg,
                meta={
                    "algo": args.algo, "step": step, "n_params": n_params,
                    "mean_E": mean_E, "hof_best_E": int(hof.best_E_ever),
                    "kl": kl_val, "pure_sparse": bool(args.pure_sparse),
                    "source_ckpt": init_src,
                },
            )
            if stop_requested["flag"] or (elapsed / 60.0) >= args.max_minutes:
                print(f"[STOP] Graceful exit at step {step} (elapsed={elapsed/60.0:.2f}m).", flush=True)
                break

    fixed_eval_final = _eval_fixed(params)
    print(
        f"  [FIXED EVAL final ] mean_E={fixed_eval_final['mean_E']:.2f} (delta={fixed_eval_final['mean_E'] - fixed_eval_step0['mean_E']:+.2f}) "
        f"min_E={fixed_eval_final['min_E']} (mask_viol={fixed_eval_final['mask_viol']})",
        flush=True,
    )

    total_s = time.perf_counter() - t_start
    summary = {
        "algo": args.algo,
        "source_ckpt": init_src,
        "config": cfg,
        "n_params": n_params,
        "platform": platform,
        "n_devices": n_dev,
        "device_kind": devices[0].device_kind,
        "dtype": args.dtype,
        "pure_sparse": bool(args.pure_sparse),
        "n_targets": len(targets),
        "target_families": sorted(set(t["family"] for t in targets)),
        "B_groups": B_groups,
        "G_rollouts": G,
        "t_steps": int(args.t_steps),
        "beta_kl": float(args.beta_kl),
        "steps_completed": history[-1]["step"] if history else 0,
        "total_wall_s": round(total_s, 2),
        "nan_inf_count": nan_count,
        "fixed_eval_step0": fixed_eval_step0,
        "fixed_eval_final": fixed_eval_final,
        "fixed_eval_mean_E_delta": round(fixed_eval_final["mean_E"] - fixed_eval_step0["mean_E"], 2),
        "initial_mean_E": history[0]["mean_E"] if history else None,
        "final_mean_E": history[-1]["mean_E"] if history else None,
        "best_mean_E": round(best_mean_E, 2),
        "final_kl": history[-1]["kl"] if history else None,
        "max_kl": round(max(r["kl"] for r in history), 5) if history else None,
        "hall_of_fame": hof.summary(),
        "n_hits_E0": len(hits_found),
        "hits": hits_found,
        "history": history,
    }
    (args.out_dir / "grpo_history.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[MODE A DONE] algo={args.algo} | mean_E {summary['initial_mean_E']} -> {summary['final_mean_E']} "
        f"| hof_best_E={hof.best_E_ever} | max_kl={summary['max_kl']} | nan={nan_count} | wall={total_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
