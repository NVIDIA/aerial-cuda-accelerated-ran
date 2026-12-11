#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Train the M3 ML beamformer (MLBF): conv-H token transformer + unfolded WMMSE.

The model maps the per-UE downlink channels of a co-scheduled group to a joint
precoder. It is trained end to end against a differentiable rate model, so no
precoder labels are needed -- the loss is the rate the precoder itself achieves.

Per batch::

    H (N_ant, K)  ->  rZF init + analytic WMMSE aux (S0, T0)
        ->  [ M3 body -> (S, T, mu) -> physics V-solve -> aux ] x n_stages
        ->  loss on the mutual information of the final (and earlier) V

Only the M3 architecture is built here (see README.md section 2):

* per-UE token: 1x1 convolution over the antenna axis of ``H_k`` plus mean
  pooling, the WMMSE auxiliaries ``(S0, T0)``, SNR and a rank one-hot;
* depth-to-space: each UE becomes ``t_per_ue`` tokens on a fixed canvas;
* one pre-LN transformer layer with multi-query attention (``kv_heads 1``),
  SNR FiLM, output head for ``(dS, dT)`` and a pooled head for ``mu``;
* two unfolded WMMSE stages sharing those weights.

Two recipes ship, see ``run_curriculum.sh``:

``m3``        sum-rate objective with the cap-aware signal, from scratch.
``m3_alpha``  alpha-fairness fine-tune of ``m3`` (``--loss alpha --alpha 0.1``)
              with the MMSE-form rZF (``--rzf_lambda_c 0.3``) and the CUDA-parity
              physics in the loop.

Checkpoints keep the tensor names and ``args`` keys of the reference
implementation. They are not runtime inputs: the CUDA runtime embeds an FP16
MLBFWPK1 weight pack, and no converter is included here (README section 7.2).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


NOISE_VAR = 1.0
N_ANT = 64


# =============================================================================
# BATCH CONFIG
# =============================================================================

@dataclass
class BatchConfig:
    """UE rank layout of one batch (uniform or mixed rank).

    Column block ``offsets[k] : offsets[k] + ranks[k]`` of ``H`` is UE ``k``.
    """
    n_ue: int
    ranks: list[int]
    offsets: list[int]
    K: int

    @staticmethod
    def from_ranks(n_ue: int, ranks: list[int]) -> "BatchConfig":
        """Layout of ``n_ue`` UEs with the given per-UE ranks, packed in order.

        Args:
            n_ue: Number of scheduled UEs.
            ranks: Rank (column count) of each UE, ``len(ranks) == n_ue``.

        Returns:
            The layout, with UE ``k`` on columns
            ``offsets[k] : offsets[k] + ranks[k]`` and ``K = sum(ranks)``.
        """
        offsets = [0]
        for r in ranks:
            offsets.append(offsets[-1] + r)
        return BatchConfig(n_ue=n_ue, ranks=list(ranks), offsets=offsets,
                           K=offsets[-1])

    @staticmethod
    def uniform(n_ue: int, d_s: int) -> "BatchConfig":
        """Layout of ``n_ue`` UEs that all have rank ``d_s``.

        Args:
            n_ue: Number of scheduled UEs.
            d_s: Rank of every UE.

        Returns:
            The layout, labelled ``<n_ue>x<d_s>``.
        """
        return BatchConfig.from_ranks(n_ue, [d_s] * n_ue)

    @property
    def is_uniform(self) -> bool:
        """True when every UE has the same rank."""
        return len(set(self.ranks)) == 1

    @property
    def label(self) -> str:
        """Short name: ``16x2`` when uniform, else e.g. ``4ue_2r4+1r2+1r1``."""
        if self.is_uniform:
            return f"{self.n_ue}x{self.ranks[0]}"
        counts = {r: self.ranks.count(r) for r in sorted(set(self.ranks), reverse=True)}
        return f"{self.n_ue}ue_" + "+".join(f"{c}r{r}" for r, c in counts.items())


def sample_config_mixed(min_ue: int = 2, max_ue: int = 16, max_k: int = 32,
                        mixed_prob: float = 0.5,
                        rank_weights: Optional[list[float]] = None) -> BatchConfig:
    """Draw a random group size and rank layout with ``K <= max_k``."""
    if rank_weights is None:
        rank_weights = [1, 3, 2, 3]
    n_ue = random.randint(min_ue, max_ue)
    if random.random() < mixed_prob:
        ranks = [random.choices([1, 2, 3, 4], weights=rank_weights, k=1)[0]
                 for _ in range(n_ue)]
        while sum(ranks) > max_k:
            idx = max(range(n_ue), key=lambda i: ranks[i])
            ranks[idx] = max(1, ranks[idx] - 1)
            if all(r == 1 for r in ranks) and sum(ranks) > max_k:
                n_ue = max_k
                ranks = [1] * n_ue
                break
    else:
        d_s = random.choices([1, 2, 3, 4], weights=rank_weights, k=1)[0]
        while n_ue * d_s > max_k:
            if d_s > 1:
                d_s -= 1
            else:
                n_ue = max_k
                break
        ranks = [d_s] * n_ue
    return BatchConfig.from_ranks(n_ue, ranks)


# The 12 configs x 6 SNRs = 72 bins every published score is measured over.
EVAL_CONFIGS = [
    BatchConfig.uniform(16, 2), BatchConfig.uniform(8, 4),
    BatchConfig.uniform(16, 1), BatchConfig.uniform(8, 2),
    BatchConfig.uniform(4, 4), BatchConfig.uniform(12, 2),
    BatchConfig.uniform(10, 3), BatchConfig.uniform(6, 4),
    BatchConfig.from_ranks(16, [2] * 8 + [1] * 8),
    BatchConfig.from_ranks(8, [4] * 4 + [2] * 4),
    BatchConfig.from_ranks(8, [3] * 4 + [1] * 4),
    BatchConfig.from_ranks(12, [2] * 6 + [1] * 6),
]
QUICK_EVAL_LABELS = ('16x2', '8x4', '16x1', '8x2')
CAP_BINS = ('16x2@25dB', '8x4@25dB')
CAP_THRESHOLD = 180.0
# Per-UE SNR draws of the eval splits (see eval_snr_table), and the layout of
# wmmse_references.json; bump the version when either changes.
EVAL_SNR_SEED = 42
REF_PROTOCOL_VERSION = 3


# =============================================================================
# DATA
# =============================================================================

class RawChannelDataset(Dataset):
    """All ``H/sample_*`` matrices (``[N_ant, K_max]`` complex64) of a shard list."""

    def __init__(self, h5_files: list[str]) -> None:
        """Load every shard's ``H/sample_*`` into one in-memory tensor."""
        t0 = time.time()
        print(f"  Loading {len(h5_files)} channel files...", end='', flush=True)
        H_list = []
        for fpath in h5_files:
            with h5py.File(fpath, 'r') as f:
                for key in sorted(f['H'].keys()):
                    H_list.append(np.array(f['H'][key]).astype(np.complex64))
        self.channels = torch.from_numpy(np.stack(H_list))
        print(f" {len(self)} samples, {self.channels.nbytes / 1e9:.2f} GB, "
              f"{time.time() - t0:.1f}s")

    def __len__(self) -> int:
        """Number of channel samples over all shards."""
        return self.channels.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Channel matrix ``idx``, ``[N_ant, K_max]`` complex64."""
        return self.channels[idx]


def check_unique_seeds(h5_files: list[str]) -> None:
    """Refuse a dataset where one drop seed is stored in more than one shard.

    The split is by shard, so a seed held twice (e.g. stale shards of an earlier
    generation run with another ``--samples_per_file``) could land in train and
    in a held-out split at once. The check reads each shard's ``seeds`` vector,
    not its file name.
    """
    owner: dict[int, str] = {}
    clashes: dict[tuple[str, str], int] = {}
    for fpath in h5_files:
        name = os.path.basename(fpath)
        with h5py.File(fpath, 'r') as f:
            if 'seeds' not in f:
                raise SystemExit(f"{fpath} has no 'seeds' dataset, so its drops cannot "
                                 f"be told apart; regenerate it with dataset_gen/")
            seeds = np.asarray(f['seeds'][()]).tolist()
        if len(set(seeds)) != len(seeds):
            raise SystemExit(f"{fpath} stores some seeds more than once")
        for seed in seeds:
            prev = owner.setdefault(seed, name)
            if prev != name:
                clashes[(prev, name)] = clashes.get((prev, name), 0) + 1
    if clashes:
        lines = [f"    {a} and {b}: {n} seeds" for (a, b), n in sorted(clashes.items())[:10]]
        more = f"\n    ... and {len(clashes) - 10} more pairs" if len(clashes) > 10 else ""
        raise SystemExit("the same drop seeds are stored in more than one shard, so they "
                         "could enter both train and a held-out split:\n" +
                         "\n".join(lines) + more +
                         "\nKeep one shard per seed range (move the stale ones away).")


def split_shards(channel_dir: str) -> tuple[list[str], list[str], list[str]]:
    """80/10/10 train/val/test split by shard, under a fixed seed."""
    h5_files = sorted(glob.glob(os.path.join(channel_dir, "channels_*.h5")))
    if not h5_files:
        raise SystemExit(f"no channels_*.h5 under {channel_dir}")
    check_unique_seeds(h5_files)
    if len(h5_files) < 10:
        raise SystemExit(f"{len(h5_files)} shards under {channel_dir}; the 80/10/10 "
                         f"split by shard needs at least 10")
    perm = np.random.RandomState(42).permutation(len(h5_files))
    n_train = int(len(h5_files) * 0.8)
    n_val = int(len(h5_files) * 0.1)
    pick = lambda idx: [h5_files[i] for i in sorted(idx)]  # noqa: E731
    return (pick(perm[:n_train]), pick(perm[n_train:n_train + n_val]),
            pick(perm[n_train + n_val:]))


def load_channels(H_raw: torch.Tensor, bcfg: BatchConfig,
                  device: torch.device) -> torch.Tensor:
    """First ``K`` columns as an independent complex64 copy on ``device``.

    Always a copy: the per-UE SNR scaling below works in place and must not
    write back into the dataset tensor (``.to()`` aliases on CPU).
    """
    return H_raw[:, :, :bcfg.K].to(device=device, dtype=torch.complex64, copy=True)


def apply_per_ue_snr(H_c: torch.Tensor, snr_db: torch.Tensor,
                     bcfg: BatchConfig) -> torch.Tensor:
    """Scale each UE's columns by ``sqrt(10^(snr/10))`` in place (unit noise)."""
    for k in range(bcfg.n_ue):
        cols = slice(bcfg.offsets[k], bcfg.offsets[k] + bcfg.ranks[k])
        H_c[:, :, cols] *= torch.sqrt(10 ** (snr_db[:, k:k + 1] / 10.0)).unsqueeze(1)
    return H_c


def frobenius_normalize_c(H_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale each batch item to unit Frobenius norm; return ``(H / ||H||_F, ||H||_F)``."""
    fro = torch.sqrt((torch.abs(H_c) ** 2).sum(dim=(-2, -1), keepdim=True) + 1e-10)
    return H_c / fro, fro


# =============================================================================
# ANALYTIC LAYERS: rZF init, WMMSE aux, MI, iterative WMMSE reference
# =============================================================================

def compute_rzf_torch(H_c: torch.Tensor, K: int, P_total: float = 1.0,
                      lambda_c: Optional[float] = None) -> torch.Tensor:
    """Regularized zero-forcing ``[B, N, K]`` at total power ``P_total``.

    ``lambda_c=None`` is the deployed regularizer ``0.5 K / ||H||_F^2`` (near
    plain ZF). A float selects the MMSE form ``lambda_c * K * noise / P``; it is
    the ``m3_alpha`` setting (0.3), and inference must use the same value.
    """
    H = H_c[:, :, :K].transpose(-1, -2)
    H_fro_sq = (torch.abs(H) ** 2).sum(dim=(-2, -1))
    if lambda_c is None:
        lam = 0.5 * K / (H_fro_sq + 1e-10)
    else:
        lam = torch.full_like(H_fro_sq, lambda_c * K / P_total)
    HH_t = torch.bmm(H, H.conj().transpose(-1, -2))
    I_K = torch.eye(K, dtype=H.dtype, device=H.device).unsqueeze(0)
    V = torch.bmm(H.conj().transpose(-1, -2),
                  torch.linalg.inv(HH_t + lam.view(-1, 1, 1) * I_K))
    col_norms = torch.sqrt((torch.abs(V) ** 2).sum(dim=1, keepdim=True) + 1e-10)
    V = V / (math.sqrt(K) * col_norms)
    pwr = (torch.abs(V) ** 2).sum(dim=(-2, -1), keepdim=True)
    return V * torch.sqrt(torch.tensor(P_total, device=H.device) / (pwr.real + 1e-10))


def wmmse_aux_torch(H_c: torch.Tensor, V_c: torch.Tensor, noise_var: float,
                    bcfg: BatchConfig, d_max: int = 4
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """WMMSE auxiliaries ``S_k = U_k W_k U_k^H`` and ``T_k = U_k W_k`` per UE."""
    K, B = bcfg.K, H_c.shape[0]
    HV = torch.bmm(H_c[:, :, :K].transpose(-1, -2), V_c[:, :, :K])
    S_out = torch.zeros(B, bcfg.n_ue, d_max, d_max, dtype=H_c.dtype, device=H_c.device)
    T_out = torch.zeros_like(S_out)
    for k in range(bcfg.n_ue):
        dk = bcfg.ranks[k]
        sl = slice(bcfg.offsets[k], bcfg.offsets[k] + dk)
        I_dk = torch.eye(dk, dtype=H_c.dtype, device=H_c.device).unsqueeze(0)
        HV_k = HV[:, sl, :]
        R_k = torch.bmm(HV_k, HV_k.conj().transpose(-1, -2)) + noise_var * I_dk
        S_k = HV_k[:, :, sl]
        U_k = torch.linalg.solve(R_k, S_k)
        E_k = I_dk - torch.bmm(S_k.conj().transpose(-1, -2), U_k)
        W_k = torch.linalg.inv(E_k + 1e-8 * I_dk)
        UW = torch.bmm(U_k, W_k)
        S_out[:, k, :dk, :dk] = torch.bmm(UW, U_k.conj().transpose(-1, -2))
        T_out[:, k, :dk, :dk] = UW
    return S_out, T_out


def compute_per_ue_mi(H_c: torch.Tensor, V_c: torch.Tensor, noise_var: float,
                      bcfg: BatchConfig) -> torch.Tensor:
    """Per-UE mutual information ``[B, n_ue]`` in bit/s/Hz."""
    K, B = bcfg.K, H_c.shape[0]
    HV = torch.bmm(H_c[:, :, :K].transpose(-1, -2), V_c[:, :, :K])
    rates = torch.zeros(B, bcfg.n_ue, device=H_c.device)
    for k in range(bcfg.n_ue):
        dk = bcfg.ranks[k]
        sl = slice(bcfg.offsets[k], bcfg.offsets[k] + dk)
        noise_I = noise_var * torch.eye(dk, dtype=HV.dtype, device=HV.device).unsqueeze(0)
        HV_k = HV[:, sl, :]
        S_k = HV_k[:, :, sl]
        total = torch.bmm(HV_k, HV_k.conj().transpose(-1, -2))
        signal = torch.bmm(S_k, S_k.conj().transpose(-1, -2))
        ratio = (torch.linalg.det(total + noise_I)
                 / (torch.linalg.det(total - signal + noise_I) + 1e-10)).real
        rates[:, k] = torch.log2(ratio.clamp(min=1e-10))
    return rates


def compute_mimo_mi(H_c: torch.Tensor, V_c: torch.Tensor, noise_var: float,
                    bcfg: BatchConfig) -> torch.Tensor:
    """Per-sample sum rate ``[B]``, accumulated UE by UE (published order)."""
    per_ue = compute_per_ue_mi(H_c, V_c, noise_var, bcfg)
    rates = torch.zeros(per_ue.shape[0], device=per_ue.device)
    for k in range(bcfg.n_ue):
        rates = rates + per_ue[:, k]
    return rates


@torch.no_grad()
def iterative_wmmse_torch(H_c: torch.Tensor, bcfg: BatchConfig,
                          noise_var: float = 1.0, n_iter: int = 50,
                          P_total: float = 1.0, bisect_steps: int = 60) -> float:
    """Mean sum rate of iterative WMMSE (rZF start, mu bisection, best-of)."""
    K, n_ue = bcfg.K, bcfg.n_ue
    B, N = H_c.shape[0], H_c.shape[1]
    H = H_c[:, :, :K].transpose(-1, -2)
    I_N = torch.eye(N, dtype=H_c.dtype, device=H_c.device).unsqueeze(0)
    V = compute_rzf_torch(H_c, K, P_total)
    best_mi = compute_mimo_mi(H_c, V, noise_var, bcfg)
    best_V = V.clone()
    for _ in range(n_iter):
        HV = torch.bmm(H, V)
        A_sum = torch.zeros(B, N, N, dtype=H_c.dtype, device=H_c.device)
        B_sum = torch.zeros(B, N, K, dtype=H_c.dtype, device=H_c.device)
        for k in range(n_ue):
            dk = bcfg.ranks[k]
            sl = slice(bcfg.offsets[k], bcfg.offsets[k] + dk)
            I_dk = torch.eye(dk, dtype=H_c.dtype, device=H_c.device).unsqueeze(0)
            H_k, HV_k = H[:, sl, :], HV[:, sl, :]
            R_k = torch.bmm(HV_k, HV_k.conj().transpose(-1, -2)) + noise_var * I_dk
            S_k = HV_k[:, :, sl]
            U_k = torch.linalg.solve(R_k, S_k)
            E_k = I_dk - torch.bmm(S_k.conj().transpose(-1, -2), U_k)
            W_k = torch.linalg.inv(E_k + 1e-8 * I_dk)
            UW = torch.bmm(U_k, W_k)
            H_k_H = H_k.conj().transpose(-1, -2)
            A_sum += torch.bmm(torch.bmm(H_k_H, torch.bmm(UW, U_k.conj().transpose(-1, -2))), H_k)
            B_sum[:, :, sl] = torch.bmm(H_k_H, UW)
        mu_lo = torch.full((B,), 1e-10, device=H_c.device, dtype=torch.float64)
        mu_hi = torch.full((B,), 1e6, device=H_c.device, dtype=torch.float64)
        for _ in range(bisect_steps):
            mu = (mu_lo + mu_hi) / 2.0
            V_new = torch.linalg.solve(A_sum + mu.view(-1, 1, 1).to(H_c.dtype) * I_N, B_sum)
            too_high = (torch.abs(V_new) ** 2).sum(dim=(-2, -1)).double() > P_total
            mu_lo = torch.where(too_high, mu, mu_lo)
            mu_hi = torch.where(too_high, mu_hi, mu)
        V = V_new
        cur_mi = compute_mimo_mi(H_c, V, noise_var, bcfg)
        improved = cur_mi > best_mi
        best_mi = torch.where(improved, cur_mi, best_mi)
        best_V[improved] = V[improved]
    return compute_mimo_mi(H_c, best_V, noise_var, bcfg).mean().item()


# =============================================================================
# PHYSICS: the WMMSE V-update  V = (H^H S H + mu I)^-1 H^H T, unit power
# =============================================================================

def _build_block_diag(blocks: torch.Tensor, bcfg: BatchConfig) -> torch.Tensor:
    """``[B, n_ue, d_max, d_max]`` per-UE blocks -> ``[B, K, K]`` block diagonal."""
    out = torch.zeros(blocks.shape[0], bcfg.K, bcfg.K, dtype=blocks.dtype,
                      device=blocks.device)
    for k in range(bcfg.n_ue):
        dk, i = bcfg.ranks[k], bcfg.offsets[k]
        out[:, i:i + dk, i:i + dk] = blocks[:, k, :dk, :dk]
    return out


class WMMSEPhysicsLayer(nn.Module):
    """Reference physics: N x N LU solve (what ``m3`` was trained with)."""

    def __init__(self, n_ant: int = N_ANT) -> None:
        """Physics for ``n_ant`` transmit antennas."""
        super().__init__()
        self.n_ant = n_ant

    def forward(self, H_c: torch.Tensor, S_blocks: torch.Tensor,
                T_blocks: torch.Tensor, mu: torch.Tensor,
                bcfg: BatchConfig) -> torch.Tensor:
        """Precoder ``V = (H^H S H + mu I)^-1 H^H T`` by LU solve, at unit total power."""
        K, N = bcfg.K, self.n_ant
        S = _build_block_diag(S_blocks, bcfg)
        T = _build_block_diag(T_blocks, bcfg)
        H = H_c[:, :, :K].transpose(-1, -2)
        H_H = H_c[:, :, :K].conj()
        A = torch.bmm(H_H, torch.bmm(S, H)) + mu.unsqueeze(-1) * torch.eye(
            N, dtype=H_c.dtype, device=H_c.device).unsqueeze(0)
        V_c = torch.linalg.solve(A, torch.bmm(H_H, T))
        pwr = (torch.abs(V_c) ** 2).sum(dim=(-2, -1), keepdim=True)
        return V_c / torch.sqrt(pwr + 1e-10)


# CUDA physics constants (cuPHY ml_bfw spd_inverse / Woodbury kernel).
CUDA_SPD_REL_FLOOR = 1e-4
CUDA_SPD_ABS_FLOOR = 1e-12
CUDA_DUAL_M_EPS = 1e-6
CUDA_CHOLESKY_DIAG_EPS = 1e-12
CUDA_NORM_EPS = 1e-10


def _cholesky_solve_diag_floor(matrix: torch.Tensor, rhs: torch.Tensor,
                               diag_eps: float) -> torch.Tensor:
    """Hermitian solve by Cholesky with each pivot floored at ``diag_eps``."""
    batch, size = matrix.shape[:2]
    factor = torch.zeros_like(matrix)
    for col in range(size):
        if col:
            prev = factor[:, col, :col]
            corr = (prev * prev.conj()).sum(dim=-1).real
        else:
            corr = torch.zeros(batch, dtype=matrix.real.dtype, device=matrix.device)
        diag = torch.sqrt(torch.clamp(matrix[:, col, col].real - corr, min=diag_eps))
        factor[:, col, col] = diag.to(matrix.dtype)
        if col + 1 < size:
            if col:
                corr_c = torch.einsum("bik,bk->bi", factor[:, col + 1:, :col],
                                      factor[:, col, :col].conj())
            else:
                corr_c = torch.zeros(batch, size - col - 1, dtype=matrix.dtype,
                                     device=matrix.device)
            factor[:, col + 1:, col] = (matrix[:, col + 1:, col] - corr_c) / diag.unsqueeze(-1)
    tmp = torch.linalg.solve_triangular(factor, rhs, upper=False)
    return torch.linalg.solve_triangular(factor.conj().transpose(-1, -2), tmp, upper=True)


class WMMSEPhysicsLayerCudaParity(nn.Module):
    """PyTorch model of the deployed CUDA physics (SPD projection + Woodbury).

    Each S block is projected onto the PD cone (eigenvalues floored at
    ``1e-4 * ||S_k||_2``), then the precoder is solved through the K x K dual
    system ``V = H^H (mu T - (S^-1 + Q/mu)^-1 Q T)``, ``Q = H H^H``, by
    Cholesky. Training ``m3_alpha`` through this layer means the fine-tune sees
    the solve that evaluation and the CUDA runtime execute.

    ``fast_cholesky`` (training) uses ``torch.linalg.cholesky`` with a uniform
    diagonal load instead of the per-pivot floored loop.
    """

    def __init__(self, n_ant: int = N_ANT, d_max: int = 4,
                 fast_cholesky: bool = False) -> None:
        """Physics for ``n_ant`` antennas and ``d_max`` per-UE blocks."""
        super().__init__()
        self.n_ant = n_ant
        self.d_max = d_max
        self.fast_cholesky = fast_cholesky

    @staticmethod
    def _project_spd(S_blocks: torch.Tensor, bcfg: BatchConfig) -> torch.Tensor:
        """Hermitize each UE's S block and floor its eigenvalues, as the CUDA kernel does."""
        out = torch.zeros_like(S_blocks)
        for ue, rank in enumerate(bcfg.ranks):
            blk = S_blocks[:, ue, :rank, :rank]
            blk = 0.5 * (blk + blk.conj().transpose(-1, -2))
            evals, evecs = torch.linalg.eigh(blk)
            floor = torch.clamp(evals.abs().amax(dim=-1, keepdim=True) * CUDA_SPD_REL_FLOOR,
                                min=CUDA_SPD_ABS_FLOOR)
            out[:, ue, :rank, :rank] = torch.matmul(
                evecs * torch.maximum(evals, floor).unsqueeze(-2),
                evecs.conj().transpose(-1, -2))
        return out

    def forward(self, H_c: torch.Tensor, S_blocks: torch.Tensor,
                T_blocks: torch.Tensor, mu: torch.Tensor,
                bcfg: BatchConfig) -> torch.Tensor:
        """Precoder through the K x K Woodbury dual system, at unit total power."""
        K = bcfg.K
        S_work = self._project_spd(S_blocks, bcfg)
        S_inv_blocks = torch.zeros_like(S_work)
        for ue, rank in enumerate(bcfg.ranks):
            S_inv_blocks[:, ue, :rank, :rank] = torch.linalg.inv(S_work[:, ue, :rank, :rank])
        S_inv = _build_block_diag(S_inv_blocks, bcfg)
        T = _build_block_diag(T_blocks, bcfg)
        H = H_c[:, :, :K].transpose(-1, -2)
        H_H = H_c[:, :, :K].conj()
        mu_flat = mu.reshape(H_c.shape[0])
        inv_mu = (1.0 / mu_flat).to(H.dtype).reshape(-1, 1, 1)
        Q = torch.bmm(H, H_H)
        eye = torch.eye(K, dtype=H.dtype, device=H.device).unsqueeze(0)
        matrix = S_inv + inv_mu * Q + CUDA_DUAL_M_EPS * eye
        matrix = 0.5 * (matrix + matrix.conj().transpose(-1, -2))
        rhs = torch.bmm(Q, T)
        if self.fast_cholesky:
            chol = torch.linalg.cholesky(matrix + CUDA_CHOLESKY_DIAG_EPS * eye)
            solved = torch.cholesky_solve(rhs, chol)
        else:
            solved = _cholesky_solve_diag_floor(matrix, rhs, CUDA_CHOLESKY_DIAG_EPS)
        V = torch.bmm(H_H, mu_flat.to(H.dtype).reshape(-1, 1, 1) * T - solved)
        pwr = (torch.abs(V) ** 2).sum(dim=(-2, -1), keepdim=True)
        return V * torch.rsqrt(pwr + CUDA_NORM_EPS)


PHYSICS_MODES = ('fast', 'cuda_parity', 'cuda_parity_fastchol')


def build_physics(mode: str, d_max: int) -> nn.Module:
    """``fast`` is the reference LU solve; ``cuda_parity*`` the CUDA path."""
    if mode == 'fast':
        return WMMSEPhysicsLayer(N_ANT)
    return WMMSEPhysicsLayerCudaParity(
        N_ANT, d_max, fast_cholesky=(mode == 'cuda_parity_fastchol'))


# =============================================================================
# M3 MODEL
# =============================================================================

@dataclass
class M3Config:
    """M3 body dimensions. Defaults are the shipped ``m3`` / ``m3_alpha``."""
    n_ant: int = N_ANT
    n_ue_max: int = 16
    d_max: int = 4
    d_ue: int = 32            # token width (head_dim 8 with 4 heads)
    n_heads: int = 4
    n_kv_heads: int = 1       # 1 = multi-query attention
    n_layers: int = 1
    d_ffn: int = 32
    t_per_ue: int = 2         # depth-to-space tokens per UE
    local_hidden: int = 32
    output_hidden: int = 64
    h_conv_channels: int = 8
    h_pool: str = "mean"      # "mean" (c_h) or "meanmax" (2*c_h)
    dropout: float = 0.1

    @property
    def n_tokens_max(self) -> int:
        """Token canvas length: ``n_ue_max * t_per_ue``."""
        return self.n_ue_max * self.t_per_ue

    @property
    def h_emb_dim(self) -> int:
        """Width of the pooled per-UE channel embedding."""
        return (2 if self.h_pool == "meanmax" else 1) * self.h_conv_channels

    @property
    def d_per_ue(self) -> int:
        """Token input: [H_emb, S0 (re,im), T0 (re,im), snr, rank one-hot]."""
        return self.h_emb_dim + 4 * self.d_max ** 2 + 1 + self.d_max

    @property
    def d_local_out(self) -> int:
        """Local encoder output width: ``t_per_ue`` tokens of ``d_ue``."""
        return self.t_per_ue * self.d_ue

    @property
    def n_per_ue_out(self) -> int:
        """dS (d_max^2 reals, Hermitian-ized) + dT (d_max^2 complex)."""
        return 3 * self.d_max ** 2


class TanhGELU(nn.Module):
    """GELU; ``tanh_approx`` selects CUDA's tanh form (set on the whole model)."""

    def __init__(self) -> None:
        """Start with the exact (erf) GELU."""
        super().__init__()
        self.tanh_approx = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """GELU of ``x``, tanh form when ``tanh_approx`` is set."""
        return F.gelu(x, approximate="tanh" if self.tanh_approx else "none")


class SNRFiLM(nn.Module):
    """Feature-wise linear modulation of each token by its UE's SNR."""

    def __init__(self, d_ue: int) -> None:
        """Two small MLPs mapping SNR/30 to a per-feature scale and shift."""
        super().__init__()
        self.gamma_net = nn.Sequential(nn.Linear(1, d_ue // 4), TanhGELU(),
                                       nn.Linear(d_ue // 4, d_ue))
        self.beta_net = nn.Sequential(nn.Linear(1, d_ue // 4), TanhGELU(),
                                      nn.Linear(d_ue // 4, d_ue))

    def forward(self, x: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
        """``gamma(snr) * x + beta(snr)`` for tokens ``x`` and their SNR in dB."""
        s = (snr_db / 30.0).unsqueeze(-1)
        return self.gamma_net(s) * x + self.beta_net(s)


class MultiQueryAttention(nn.Module):
    """Self-attention with ``n_heads`` query heads sharing ``n_kv_heads`` K/V heads."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 dropout: float) -> None:
        """Projections for ``n_heads`` query heads over ``n_kv_heads`` K/V heads."""
        super().__init__()
        if d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("need d_model % n_heads == 0 and n_heads % n_kv_heads == 0")
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """Attend over tokens ``x``; ``key_padding_mask`` is True on padding."""
        B, S, D = x.shape
        Q = self.q_proj(x).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).view(B, S, self.n_kv_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).view(B, S, self.n_kv_heads, self.d_head).transpose(1, 2)
        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            K = K.repeat_interleave(rep, dim=1)
            V = V.repeat_interleave(rep, dim=1)
        attn_mask = (~key_padding_mask).view(B, 1, 1, S).expand(B, self.n_heads, S, S)
        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, S, D))


class EncoderLayer(nn.Module):
    """Pre-LN transformer layer (attention + GELU FFN), dropout as trained."""

    def __init__(self, cfg: M3Config) -> None:
        """Attention, FFN, two LayerNorms and dropout at width ``cfg.d_ue``."""
        super().__init__()
        self.self_attn = MultiQueryAttention(cfg.d_ue, cfg.n_heads, cfg.n_kv_heads,
                                             cfg.dropout)
        self.linear1 = nn.Linear(cfg.d_ue, cfg.d_ffn)
        self.linear2 = nn.Linear(cfg.d_ffn, cfg.d_ue)
        self.norm1 = nn.LayerNorm(cfg.d_ue)
        self.norm2 = nn.LayerNorm(cfg.d_ue)
        self.activation = TanhGELU()
        self.dropout_attn = nn.Dropout(cfg.dropout)
        self.dropout_ffn = nn.Dropout(cfg.dropout)
        self.dropout_ffn_inner = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """One pre-LN attention + FFN step on tokens ``x``."""
        x = x + self.dropout_attn(self.self_attn(self.norm1(x), key_padding_mask))
        h = self.linear2(self.dropout_ffn_inner(self.activation(self.linear1(self.norm2(x)))))
        return x + self.dropout_ffn(h)


class Encoder(nn.Module):
    """Stack of ``cfg.n_layers`` encoder layers over the UE token canvas."""

    def __init__(self, cfg: M3Config) -> None:
        """Build ``cfg.n_layers`` encoder layers."""
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_layers)])

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """Run the tokens through every layer with the same padding mask."""
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        return x


class M3Precoder(nn.Module):
    """M3 body: predicts ``(S, T, mu_rel)`` for one unfolded WMMSE stage.

    Flow per stage:

    1. per-UE token: ``conv1x1`` (shared ``Linear(2 d_max -> c_h)``) over the
       64 antennas of ``[Re H_k, Im H_k]``, GELU, mean-pool over antennas, then
       concatenate ``S0``, ``T0``, SNR/30 and the rank one-hot;
    2. local encoder MLP -> ``t_per_ue * d_ue``, split into ``t_per_ue``
       tokens on a zero-padded canvas of ``n_ue_max * t_per_ue`` tokens;
    3. SNR FiLM per token, transformer with a key-padding mask;
    4. tokens merged back per UE -> output head -> residual ``(dS, dT)`` on
       ``(S0, T0)``; masked mean-pool -> ``mu`` head
       (``mu_rel = sigmoid * mu_max + mu_min``).

    No positional encoding, so the body is permutation equivariant over UEs.
    """

    def __init__(self, cfg: M3Config, mu_min: float = 0.01,
                 mu_max: float = 1.0) -> None:
        """Build the body for ``cfg``; ``mu_rel`` spans ``[mu_min, mu_min + mu_max]``."""
        super().__init__()
        self.cfg = cfg
        self.mu_min, self.mu_max = mu_min, mu_max
        self.local_encoder = nn.Sequential(
            nn.Linear(cfg.d_per_ue, cfg.local_hidden), TanhGELU(),
            nn.Linear(cfg.local_hidden, cfg.d_local_out))
        self.snr_film = SNRFiLM(cfg.d_ue)
        self.encoder = Encoder(cfg)
        self.ue_output_head = nn.Sequential(
            nn.Linear(cfg.d_local_out, cfg.output_hidden), TanhGELU(),
            nn.Linear(cfg.output_hidden, cfg.n_per_ue_out))
        self.mu_head = nn.Sequential(
            nn.Linear(cfg.d_ue, cfg.d_ue // 2), TanhGELU(),
            nn.Linear(cfg.d_ue // 2, 1))
        self._init_weights()
        # Created after the Xavier pass: the conv keeps PyTorch's default init,
        # as in the reference model.
        self.h_conv = nn.Linear(2 * cfg.d_max, cfg.h_conv_channels)
        self.physics: nn.Module = WMMSEPhysicsLayer(cfg.n_ant)
        self._index_cache: dict = {}

    def _init_weights(self) -> None:
        """Xavier init, with near-zero output heads and an identity SNR FiLM at start."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            for head in (self.ue_output_head, self.mu_head):
                head[-1].weight.mul_(0.01)
                head[-1].bias.zero_()
            for net, bias in ((self.snr_film.gamma_net, 1.0), (self.snr_film.beta_net, 0.0)):
                net[-1].weight.mul_(0.01)
                net[-1].bias.fill_(bias)

    def set_tanh_gelu(self, flag: bool) -> None:
        """CUDA's tanh-form GELU everywhere in the body (``m3_alpha``)."""
        self.tanh_gelu = bool(flag)
        for m in self.modules():
            if isinstance(m, TanhGELU):
                m.tanh_approx = self.tanh_gelu

    def get_mu_params(self) -> list[nn.Parameter]:
        """Parameters of the ``mu`` head (trained at a scaled LR)."""
        return list(self.mu_head.parameters())

    def get_non_mu_params(self) -> list[nn.Parameter]:
        """Every parameter outside the ``mu`` head."""
        mu_ids = {id(p) for p in self.get_mu_params()}
        return [p for p in self.parameters() if id(p) not in mu_ids]

    def _indices(self, bcfg: BatchConfig, device: torch.device
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Column gather index, validity mask and rank one-hot for ``bcfg``."""
        key = (tuple(bcfg.ranks), str(device))
        hit = self._index_cache.get(key)
        if hit is not None:
            return hit
        d_max = self.cfg.d_max
        col = torch.zeros(bcfg.n_ue, d_max, dtype=torch.long)
        valid = torch.zeros(bcfg.n_ue, d_max, dtype=torch.bool)
        for k, (dk, i0) in enumerate(zip(bcfg.ranks, bcfg.offsets)):
            col[k, :dk] = torch.arange(i0, i0 + dk)
            valid[k, :dk] = True
        rank_oh = F.one_hot(torch.tensor([r - 1 for r in bcfg.ranks]), d_max).float()
        hit = (col.reshape(-1).to(device), valid.to(device), rank_oh.to(device))
        self._index_cache[key] = hit
        return hit

    def _features(self, H_c: torch.Tensor, S0: torch.Tensor, T0: torch.Tensor,
                  snr_db: torch.Tensor, bcfg: BatchConfig) -> torch.Tensor:
        """Per-UE token input: channel embedding, S0, T0, SNR/30 and rank one-hot."""
        B, n_ue, n_ant, d_max = H_c.shape[0], bcfg.n_ue, self.cfg.n_ant, self.cfg.d_max
        col, valid, rank_oh = self._indices(bcfg, H_c.device)
        H_ue = H_c.index_select(-1, col).reshape(B, n_ant, n_ue, d_max).permute(0, 2, 1, 3)
        H_ue = H_ue * valid.view(1, n_ue, 1, d_max).to(H_c.dtype)
        H_ri = torch.cat([H_ue.real, H_ue.imag], dim=-1).float()   # [B,n_ue,n_ant,2d]
        h = self.h_conv(H_ri)
        h = F.gelu(h, approximate="tanh" if getattr(self, "tanh_gelu", False) else "none")
        H_emb = h.mean(dim=2)
        if self.cfg.h_pool == "meanmax":
            H_emb = torch.cat([H_emb, h.amax(dim=2)], dim=-1)
        S0p, T0p = S0[:, :, :d_max, :d_max], T0[:, :, :d_max, :d_max]
        S_flat = torch.cat([S0p.real.reshape(B, n_ue, -1), S0p.imag.reshape(B, n_ue, -1)], -1)
        T_flat = torch.cat([T0p.real.reshape(B, n_ue, -1), T0p.imag.reshape(B, n_ue, -1)], -1)
        return torch.cat([H_emb, S_flat, T_flat, (snr_db / 30.0).unsqueeze(-1),
                          rank_oh.unsqueeze(0).expand(B, -1, -1)], dim=-1)

    def _parse_output(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split the head output into Hermitian ``dS`` and complex ``dT`` blocks."""
        B, n_ue = raw.shape[:2]
        d = self.cfg.d_max
        s_raw = raw[:, :, :d * d].reshape(B, n_ue, d, d)
        t_raw = raw[:, :, d * d:].reshape(B, n_ue, d, d, 2)
        s_t = s_raw.transpose(-1, -2)
        S = torch.complex((s_raw + s_t) * 0.5, (s_raw - s_t) * 0.5).to(torch.complex64)
        T = torch.complex(t_raw[..., 0], t_raw[..., 1]).to(torch.complex64)
        return S, T

    def forward(self, H_c: torch.Tensor, snr_db: torch.Tensor, S0: torch.Tensor,
                T0: torch.Tensor, bcfg: BatchConfig
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(S, T, mu_rel)``; ``H_c`` is Frobenius-normalized."""
        cfg = self.cfg
        B, n_ue = H_c.shape[0], bcfg.n_ue
        tpu, d_ue = cfg.t_per_ue, cfg.d_ue
        ue = self.local_encoder(self._features(H_c, S0, T0, snr_db, bcfg))
        n_active = n_ue * tpu
        n_pad = cfg.n_tokens_max - n_active
        tokens = F.pad(ue.reshape(B, n_active, d_ue), (0, 0, 0, n_pad))
        snr_tok = F.pad(snr_db.repeat_interleave(tpu, dim=1), (0, n_pad))
        mask = torch.zeros(B, cfg.n_tokens_max, dtype=torch.bool, device=H_c.device)
        mask[:, n_active:] = True
        ctx = self.encoder(self.snr_film(tokens, snr_tok), mask)
        dS, dT = self._parse_output(
            self.ue_output_head(ctx[:, :n_active].reshape(B, n_ue, tpu * d_ue)))
        valid = (~mask).float().unsqueeze(-1)
        pooled = (ctx * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
        mu_rel = torch.sigmoid(self.mu_head(pooled)) * self.mu_max + self.mu_min
        d = cfg.d_max
        return S0[:, :, :d, :d] + dS, T0[:, :, :d, :d] + dT, mu_rel


def build_model(args: argparse.Namespace, device: torch.device
                ) -> tuple[M3Precoder, M3Config]:
    """Build the M3 body and physics described by ``args`` on ``device``.

    Args:
        args: Parsed trainer arguments; the architecture, ``physics_mode``
            and ``gelu`` flags are used.
        device: Device the model is moved to.

    Returns:
        ``(model, cfg)``: the freshly initialised model and its dimensions.
    """
    cfg = M3Config(d_max=args.d_max, d_ue=args.d_ue, n_heads=args.n_heads,
                   n_kv_heads=args.n_kv_heads, n_layers=args.n_tx_layers,
                   d_ffn=args.d_ffn, t_per_ue=args.t_per_ue,
                   local_hidden=args.local_hidden, output_hidden=args.output_hidden,
                   h_conv_channels=args.h_conv_channels, h_pool=args.h_pool)
    model = M3Precoder(cfg, mu_min=args.mu_min, mu_max=args.mu_max)
    model.physics = build_physics(args.physics_mode, cfg.d_max)
    model.set_tanh_gelu(args.gelu == 'tanh')
    return model.to(device), cfg


# =============================================================================
# UNFOLDED WMMSE
# =============================================================================

@dataclass
class StageOutput:
    """One unfolded stage: its index, the predicted ``mu`` and the precoder ``V``."""
    stage: int
    mu: torch.Tensor
    V: torch.Tensor


def unfold_stages(model: M3Precoder, H_c: torch.Tensor, snr_db: torch.Tensor,
                  bcfg: BatchConfig, V_init: torch.Tensor, S0: torch.Tensor,
                  T0: torch.Tensor, n_stages: int) -> Iterator[StageOutput]:
    """Run ``n_stages`` body + physics + aux iterations, yielding each stage.

    ``V`` is detached before it feeds the next stage's aux.
    """
    energy = (torch.abs(H_c) ** 2).sum(dim=(-2, -1)).unsqueeze(-1) / float(H_c.shape[1])
    H_norm, _ = frobenius_normalize_c(H_c)
    S_base, T_base = S0, T0
    for stage in range(n_stages):
        S, T, mu_rel = model(H_norm, snr_db, S_base, T_base, bcfg)
        mu = mu_rel * energy + NOISE_VAR
        V = model.physics(H_c, S, T, mu, bcfg)
        yield StageOutput(stage, mu, V)
        if stage < n_stages - 1:
            S_base, T_base = wmmse_aux_torch(H_c, V.detach(), NOISE_VAR, bcfg)


def prepare_batch(H_raw: torch.Tensor, bcfg: BatchConfig, snr_db: float,
                  snr_var: float, device: torch.device, rzf_lambda_c: Optional[float],
                  generator: Optional[torch.Generator] = None
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SNR-scaled channel, rZF init and its WMMSE aux for one batch.

    Each UE's SNR is ``snr_db + U(-snr_var, snr_var)`` dB.
    """
    H_c = load_channels(H_raw, bcfg, device)
    snr_pu = snr_db + (torch.rand(H_c.shape[0], bcfg.n_ue, device=device,
                                  generator=generator) * 2 - 1) * snr_var
    apply_per_ue_snr(H_c, snr_pu, bcfg)
    V_c = compute_rzf_torch(H_c, bcfg.K, lambda_c=rzf_lambda_c)
    S0, T0 = wmmse_aux_torch(H_c, V_c, NOISE_VAR, bcfg)
    return H_c, V_c, snr_pu, S0, T0


def eval_snr_table(n: int, n_ue: int, snr_db: float, snr_var: float) -> torch.Tensor:
    """Per-UE SNR ``[n, n_ue]`` in dB of the first ``n`` samples of an eval split.

    ``snr_db + U(-snr_var, snr_var)``, drawn on the CPU from a fixed seed and
    indexed by sample, so the model and both references see the same vector for
    every sample whatever their batch size. ``snr_var = 0`` gives every UE
    ``snr_db``.
    """
    gen = torch.Generator().manual_seed(EVAL_SNR_SEED)
    return snr_db + (torch.rand(n, n_ue, generator=gen) * 2 - 1) * snr_var


def eval_batches(loader: DataLoader, ecfg: BatchConfig, snr_db: float, snr_var: float,
                 n_samples: int, device: torch.device
                 ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """SNR-scaled channels and their per-UE SNR over the first ``n_samples`` of a split.

    The model (``eval_mi``) and the references (``compute_references``) both
    read their bins through here, so each comparison uses the same channels and
    the same SNR vectors.
    """
    n_samples = min(n_samples, len(loader.dataset))
    snr_all = eval_snr_table(n_samples, ecfg.n_ue, snr_db, snr_var)
    n = 0
    for H_raw in loader:
        if n >= n_samples:
            break
        H_raw = H_raw[:n_samples - n]
        B = H_raw.shape[0]
        H_c = load_channels(H_raw, ecfg, device)
        snr = snr_all[n:n + B].to(device)
        apply_per_ue_snr(H_c, snr, ecfg)
        yield H_c, snr
        n += B


@torch.no_grad()
def eval_mi(model: M3Precoder, loader: DataLoader, ecfg: BatchConfig, snr_db: float,
            snr_var: float, n_samples: int, n_stages: int,
            rzf_lambda_c: Optional[float], device: torch.device
            ) -> tuple[float, float]:
    """Mean sum MI and mean mu of the final stage over one ``config@snr`` bin.

    Args:
        model: Model to score, in eval mode.
        loader: Loader over the split, unshuffled.
        ecfg: UE rank layout of the bin.
        snr_db: Bin SNR in dB.
        snr_var: Per-UE spread: each UE gets ``snr_db + U(-snr_var, snr_var)``,
            drawn from the fixed evaluation seed.
        n_samples: Number of leading samples of the split to score.
        n_stages: Unfolded stages to run; the last one is scored.
        rzf_lambda_c: rZF regularizer of the initial precoder; None for the
            deployed one.
        device: Device to run on.

    Returns:
        ``(mean sum MI in bits/s/Hz, mean mu)`` over the scored samples.
    """
    mi_sum = mu_sum = 0.0
    n = 0
    for H_c, snr in eval_batches(loader, ecfg, snr_db, snr_var, n_samples, device):
        B = H_c.shape[0]
        V0 = compute_rzf_torch(H_c, ecfg.K, lambda_c=rzf_lambda_c)
        S0, T0 = wmmse_aux_torch(H_c, V0, NOISE_VAR, ecfg)
        out = None
        for out in unfold_stages(model, H_c, snr, ecfg, V0, S0, T0, n_stages):
            pass
        mi_sum += compute_mimo_mi(H_c, out.V, NOISE_VAR, ecfg).mean().item() * B
        mu_sum += out.mu.mean().item() * B
        n += B
    return mi_sum / max(n, 1), mu_sum / max(n, 1)


def compute_references(ds: Dataset, eval_snrs: list[float], snr_var: float,
                       iters: int, n_samples: int, device: torch.device
                       ) -> dict[str, dict[str, float]]:
    """rZF and iterative-WMMSE sum MI per ``config@snr`` (deployed rZF formula).

    Each bin uses the samples and per-UE SNRs ``eval_mi`` scores the model on.
    """
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    wmmse, rzf = {}, {}
    for ecfg in EVAL_CONFIGS:
        for snr_db in eval_snrs:
            key = f"{ecfg.label}@{int(snr_db)}"
            print(f"  {key}: computing...", end='', flush=True)
            w_sum = r_sum = 0.0
            n = 0
            for H_c, _ in eval_batches(loader, ecfg, snr_db, snr_var, n_samples, device):
                B = H_c.shape[0]
                r_sum += compute_mimo_mi(H_c, compute_rzf_torch(H_c, ecfg.K),
                                         NOISE_VAR, ecfg).mean().item() * B
                w_sum += iterative_wmmse_torch(H_c, ecfg, NOISE_VAR, iters) * B
                n += B
            wmmse[key], rzf[key] = w_sum / n, r_sum / n
            print(f" rZF={rzf[key]:.1f}, WMMSE={wmmse[key]:.1f}")
    return {'wmmse': wmmse, 'rzf': rzf}


def shard_fingerprint(fpath: str) -> str:
    """SHA-256 of a shard's ``seeds`` and every ``H/sample_*`` array, in order.

    Hashes the stored arrays rather than the file bytes, so it identifies the
    channels themselves: the same name in another dataset, or a regenerated
    shard with other contents, gets another fingerprint.
    """
    h = hashlib.sha256()
    with h5py.File(fpath, 'r') as f:
        h.update(np.ascontiguousarray(f['seeds'][()]).tobytes())
        for key in sorted(f['H'].keys()):
            h.update(key.encode())
            h.update(np.ascontiguousarray(f['H'][key][()]).tobytes())
    return h.hexdigest()


def reference_protocol(args: argparse.Namespace, eval_snrs: list[float],
                       val_files: list[str], test_files: list[str]) -> dict:
    """Everything a cached ``wmmse_references.json`` must match to be reused.

    The val and test shards are recorded in order as ``[name, fingerprint]``,
    so references of another dataset or of replaced shards never match.
    """
    return {
        'version': REF_PROTOCOL_VERSION,
        'eval_snrs': [float(s) for s in eval_snrs],
        'eval_snr_var': args.eval_snr_var,
        'eval_snr_seed': EVAL_SNR_SEED,
        'eval_samples': args.eval_samples,
        'wmmse_iters': args.wmmse_ref_iters,
        'rzf': 'deployed',
        'configs': [c.label for c in EVAL_CONFIGS],
        'val_shards': [[os.path.basename(f), shard_fingerprint(f)] for f in val_files],
        'test_shards': [[os.path.basename(f), shard_fingerprint(f)] for f in test_files],
    }


def load_or_compute_references(args: argparse.Namespace, protocol: dict,
                               val_ds: Optional[Dataset], test_ds: Dataset,
                               eval_snrs: list[float], device: torch.device) -> dict:
    """``{'protocol', 'val', 'test'}`` references, from ``--ref_file`` when it matches.

    ``val`` scores the periodic evaluations and checkpoint selection, ``test``
    the final test. A file computed under another protocol (other SNRs, samples,
    shard names or contents, or an older format) is ignored and recomputed.
    With ``val_ds`` None (``--eval_only``) only ``test`` is needed and computed,
    and a file without ``val`` is not reused for training.
    """
    splits = [('test', test_ds)] if val_ds is None else [('val', val_ds), ('test', test_ds)]
    if args.ref_file and os.path.isfile(args.ref_file):
        refs = json.loads(Path(args.ref_file).read_text())
        if refs.get('protocol') == protocol and all(s in refs for s, _ in splits):
            print(f"\n=== Loading references from {args.ref_file} ===")
            return refs
        print(f"\n=== {args.ref_file} was computed under another evaluation "
              f"protocol or lacks a split; recomputing ===")
    refs = {'protocol': protocol}
    for split, ds in splits:
        print(f"\n=== Computing rZF / WMMSE references on the {split} split "
              f"(config x SNR) ===")
        refs[split] = compute_references(ds, eval_snrs, args.eval_snr_var,
                                         args.wmmse_ref_iters, args.eval_samples, device)
    return refs


# =============================================================================
# TRAINING UTILITIES
# =============================================================================

class EMAModel:
    """Exponential moving average of the parameters, applied for evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        """Shadow a copy of every trainable parameter of ``model``."""
        self.decay = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters()
                       if p.requires_grad}
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Move the shadow toward the current parameters by ``1 - decay``."""
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    @torch.no_grad()
    def apply(self, model: nn.Module) -> None:
        """Swap the shadow weights into ``model``, keeping the raw ones for ``restore``."""
        self.backup = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.backup[n] = p.data.clone()
                p.data.copy_(self.shadow[n])

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        """Put back the raw weights saved by ``apply``."""
        for n, p in model.named_parameters():
            if n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup = {}

    def state_dict(self) -> dict:
        """Shadow weights and decay, for checkpoints."""
        return {'shadow': {k: v.clone() for k, v in self.shadow.items()},
                'decay': self.decay}

    def load_state_dict(self, s: dict) -> None:
        """Restore the shadow weights and decay from ``state_dict``."""
        self.decay = s['decay']
        self.shadow = {k: v.clone() for k, v in s['shadow'].items()}


class DecayingCosineWarmRestarts:
    """Cosine annealing with warm restarts; the peak LR decays every cycle.

    ``eta_min`` is one floor shared by every parameter group, exactly as the
    shipped checkpoints were trained. With a small ``--lr`` this floor sits
    above the ``mu`` head's own peak (``lr * mu_lr_scale``), so that group's
    LR rises toward the floor during a cycle; this is kept on purpose for
    reproducibility.
    """

    def __init__(self, optimizer: optim.Optimizer, T_0: int, T_mult: int = 2,
                 eta_min: float = 1e-5, decay_factor: float = 0.5) -> None:
        """First cycle ``T_0`` epochs, each next one ``T_mult`` times longer."""
        self.optimizer = optimizer
        self.T_i = T_0
        self.T_mult = T_mult
        self.decay_factor = decay_factor
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]
        self.eta_mins = [eta_min] * len(self.base_lrs)
        self.T_cur = 0
        self.cycle = 0

    def step(self) -> None:
        """Advance one epoch and set every group's LR."""
        self.T_cur += 1
        if self.T_cur >= self.T_i:
            self.T_cur = 0
            self.cycle += 1
            self.T_i = int(self.T_i * self.T_mult)
            self.base_lrs = [lr * self.decay_factor for lr in self.base_lrs]
        c = (1 + math.cos(math.pi * self.T_cur / self.T_i)) / 2
        for pg, lr, lo in zip(self.optimizer.param_groups, self.base_lrs, self.eta_mins):
            pg['lr'] = lo + (lr - lo) * c

    def state_dict(self) -> dict:
        """Saved in checkpoints for inspection only: ``--resume`` warm-starts the
        weights and starts a fresh schedule, so nothing restores this."""
        return {'base_lrs': self.base_lrs, 'T_cur': self.T_cur,
                'T_i': self.T_i, 'cycle': self.cycle}


class MilestoneLog:
    """Start, each new best, collapses, early stop and completion -> milestones.log."""

    def __init__(self, output_dir: Path) -> None:
        """Append milestones to ``output_dir/milestones.log``."""
        self.path = output_dir / "milestones.log"

    def send(self, subject: str, body: str = "") -> None:
        """Print ``subject`` and append it, time-stamped, with ``body`` to the log."""
        stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"  [MILESTONE] {subject}")
        with open(self.path, 'a') as f:
            f.write(f"[{stamp}] {subject}\n{body}\n\n" if body else f"[{stamp}] {subject}\n")


def alpha_fair_utility(per_ue_mi: torch.Tensor, alpha: float) -> torch.Tensor:
    """``U(x) = (x^(1-a) - 1) / (1 - a)`` (``log x`` at ``a = 1``), mean over UEs."""
    x = per_ue_mi + 1e-4
    if abs(1.0 - alpha) < 1e-6:
        return torch.log(x).mean()
    return ((x ** (1 - alpha) - 1) / (1 - alpha)).mean()


# Flags that define the model a checkpoint holds and how it is scored.
# ``--eval_only`` takes them from the checkpoint, not from the command line.
CKPT_MODEL_ARGS = ('d_max', 'd_ue', 'n_heads', 'n_kv_heads', 'n_tx_layers', 'd_ffn',
                   't_per_ue', 'local_hidden', 'output_hidden', 'h_conv_channels',
                   'h_pool', 'mu_min', 'mu_max', 'n_stages', 'physics_mode', 'gelu',
                   'rzf_lambda_c')


def load_eval_checkpoint(args: argparse.Namespace, device: torch.device) -> dict:
    """Load the ``--eval_only`` checkpoint and adopt its model flags into ``args``.

    A flag in ``CKPT_MODEL_ARGS`` set differently on the command line is
    overridden and reported, so the checkpoint is scored as it was trained.

    Args:
        args: Parsed trainer arguments; ``eval_only`` names the checkpoint and
            ``eval_weights`` selects EMA or raw weights. Updated in place.
        device: Device the checkpoint tensors are loaded onto.

    Returns:
        The checkpoint dict, with ``model_state_dict`` and, when present,
        ``ema_state_dict``.

    Raises:
        SystemExit: The file is missing, is not a trainer checkpoint, or has
            no EMA weights while ``--eval_weights ema`` is asked for.
    """
    path = args.eval_only
    if not os.path.isfile(path):
        raise SystemExit(f'--eval_only {path}: no such file')
    ckpt = torch.load(path, weights_only=True, map_location=device)
    if not isinstance(ckpt, dict) or 'model_state_dict' not in ckpt:
        raise SystemExit(f'--eval_only {path}: not a train_mlbf.py checkpoint')
    if args.eval_weights == 'ema' and 'ema_state_dict' not in ckpt:
        raise SystemExit(f'--eval_only {path} has no EMA weights; pass --eval_weights raw')
    saved = ckpt.get('args') or {}
    for key in CKPT_MODEL_ARGS:
        if key in saved and saved[key] != getattr(args, key):
            print(f"  --{key}: {getattr(args, key)} -> {saved[key]} (from the checkpoint)")
            setattr(args, key, saved[key])
    return ckpt


def score_test_split(model: M3Precoder, test_loader: DataLoader, refs_test: dict,
                     eval_snrs: list[float], args: argparse.Namespace,
                     device: torch.device, title: str) -> tuple[str, dict]:
    """Score ``model`` on every config x SNR bin of the test split.

    Args:
        model: Model to score, with the weights to report already loaded.
        test_loader: Unshuffled loader over the test split.
        refs_test: Test-split references, ``{'rzf': {...}, 'wmmse': {...}}``
            keyed ``<config>@<snr>``.
        eval_snrs: Evaluation SNRs in dB.
        args: Parsed trainer arguments (sample count, SNR spread, stages, rZF).
        device: Device to run on.
        title: Header line of the printed table.

    Returns:
        ``(table, results)``: the printable table with mean gap recovery and
        the cap check, and the per-bin MI and gap keyed ``<config>@<snr>dB``.
    """
    model.eval()
    lines, final = [], {}
    for ecfg in EVAL_CONFIGS:
        for snr_db in eval_snrs:
            mi, _ = eval_mi(model, test_loader, ecfg, snr_db, args.eval_snr_var,
                            args.eval_samples, args.n_stages, args.rzf_lambda_c, device)
            rk = f"{ecfg.label}@{int(snr_db)}"
            r, wm = refs_test['rzf'][rk], refs_test['wmmse'][rk]
            gap = (mi - r) / max(wm - r, 1e-10) * 100
            lines.append(f"  {ecfg.label:>15s} @{int(snr_db):2d}dB: MI={mi:.2f} "
                         f"rZF={r:.2f} WMMSE={wm:.2f} Gap={gap:.1f}%")
            final[f"{rk}dB"] = {'config': ecfg.label, 'snr_db': int(snr_db),
                                'mi': mi, 'gap': gap}
    cap = min(final[k]['mi'] for k in CAP_BINS if k in final) if all(
        k in final for k in CAP_BINS) else float('nan')
    text = (f"\n{'=' * 80}\n  {title}\n{'=' * 80}\n" + "\n".join(lines) +
            f"\n  mean gap recovery: {np.mean([v['gap'] for v in final.values()]):.2f}%"
            f"   cap (min 16x2/8x4 @25dB): {cap:.2f}"
            f" {'PASS' if cap >= CAP_THRESHOLD else 'FAIL'}\n{'=' * 80}\n")
    return text, final


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the trainer, every flag grouped by purpose."""
    p = argparse.ArgumentParser(
        description="Train the M3 ML beamformer (conv-H token transformer + "
                    "unfolded WMMSE)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--channel_dir', required=True)
    p.add_argument('--output_dir', required=True)

    a = p.add_argument_group('M3 architecture')
    a.add_argument('--d_ue', type=int, default=32)
    a.add_argument('--n_heads', type=int, default=4)
    a.add_argument('--kv_heads', dest='n_kv_heads', type=int, default=1,
                   help='K/V heads; 1 = multi-query attention')
    a.add_argument('--n_tx_layers', type=int, default=1)
    a.add_argument('--d_ffn', type=int, default=32)
    a.add_argument('--t_per_ue', type=int, default=2, choices=[1, 2, 4])
    a.add_argument('--local_hidden', type=int, default=32)
    a.add_argument('--output_hidden', type=int, default=64)
    a.add_argument('--h_conv_channels', type=int, default=8)
    a.add_argument('--h_pool', default='mean', choices=['mean', 'meanmax'])
    a.add_argument('--d_max', type=int, default=4,
                   help='per-UE block size; the recipe supports only 4')
    a.add_argument('--n_stages', type=int, default=2)
    a.add_argument('--stage_weights', type=str, default='0.3,1.0')
    a.add_argument('--mu_min', type=float, default=0.01)
    a.add_argument('--mu_max', type=float, default=1.0)
    a.add_argument('--gelu', choices=['erf', 'tanh'], default=None,
                   help='body GELU form; default tanh (CUDA) with cuda_parity '
                        'physics, erf otherwise')

    o = p.add_argument_group('objective')
    o.add_argument('--loss', default='sumrate', choices=['sumrate', 'alpha'],
                   help='sumrate = -sum MI / K; alpha = per-UE alpha-fairness')
    o.add_argument('--alpha', type=float, default=0.1,
                   help='alpha for --loss alpha: 0 sum rate, 1 proportional fair')
    o.add_argument('--cap_hinge', type=float, default=0.0,
                   help='weight of the squared MI deficit below --cap_hinge_target '
                        'on high-load, high-SNR batches (0 disables)')
    o.add_argument('--cap_hinge_target', type=float, default=183.0)
    o.add_argument('--cap_hinge_K', type=int, default=32)
    o.add_argument('--cap_hinge_snr', type=float, default=20.0)
    o.add_argument('--cap_replay_prob', type=float, default=0.0,
                   help='probability a batch is forced to 8x4 or 16x2 at snr_max')

    s = p.add_argument_group('physics and CUDA robustness')
    s.add_argument('--physics_mode', default='fast', choices=PHYSICS_MODES,
                   help='fast = N x N LU reference; cuda_parity = CUDA SPD + '
                        'Woodbury; _fastchol = with torch Cholesky (training)')
    s.add_argument('--rzf_lambda_c', type=float, default=None,
                   help='rZF regularizer lam = c*K (MMSE form); unset = deployed '
                        '0.5*K/||H||^2. Stored in the checkpoint')

    d = p.add_argument_group('sampling')
    d.add_argument('--snr_base', type=float, default=25.0,
                   help='SNR of the quick evaluations and collapse check '
                        '(whole dB, one of --eval_snrs)')
    d.add_argument('--snr_var', type=float, default=5.0,
                   help='per-UE SNR spread: snr + U(-snr_var, snr_var)')
    d.add_argument('--snr_min', type=float, default=0.0)
    d.add_argument('--snr_max', type=float, default=30.0)
    d.add_argument('--snr_dist', default='uniform', choices=['uniform', 'beta'])
    d.add_argument('--eval_snrs', type=str, default='0,5,10,15,20,25',
                   help='whole-dB evaluation SNRs, comma-separated')
    d.add_argument('--min_ue', type=int, default=2)
    d.add_argument('--max_ue', type=int, default=16,
                   help='largest training group (<= 16, the token canvas)')
    d.add_argument('--mixed_prob', type=float, default=0.5)
    d.add_argument('--rank_weights', type=str, default='1,4,2,5',
                   help='sampling weights of ranks 1..4')

    t = p.add_argument_group('optimization')
    t.add_argument('--batch_size', type=int, default=256)
    t.add_argument('--batches_per_epoch', type=int, default=100)
    t.add_argument('--epochs', type=int, default=6000)
    t.add_argument('--lr', type=float, default=1e-3)
    t.add_argument('--mu_lr_scale', type=float, default=0.1)
    t.add_argument('--lr_t0', type=int, default=200)
    t.add_argument('--lr_tmult', type=int, default=2)
    t.add_argument('--lr_decay_factor', type=float, default=0.5)
    t.add_argument('--ema_decay', type=float, default=0.999)
    t.add_argument('--patience', type=int, default=300)
    t.add_argument('--collapse_threshold', type=float, default=0.85)
    t.add_argument('--max_recoveries', type=int, default=5)
    t.add_argument('--seed', type=int, default=None)
    t.add_argument('--gpu', type=int, default=0)

    e = p.add_argument_group('evaluation and checkpoints')
    e.add_argument('--eval_every', type=int, default=5)
    e.add_argument('--full_eval_every', type=int, default=25)
    e.add_argument('--wmmse_ref_iters', type=int, default=50)
    e.add_argument('--eval_samples', type=int, default=2000,
                   help='samples per eval bin, from the start of the val (or test) '
                        'split; the model and both references use the same ones')
    e.add_argument('--eval_snr_var', type=float, default=0.0,
                   help='per-UE SNR spread of the eval bins, shared by the model and '
                        'the references (0: every UE at the bin SNR)')
    e.add_argument('--ref_file', type=str, default='',
                   help='wmmse_references.json of an earlier run (skips recompute)')
    e.add_argument('--select_cap_aware', action='store_true',
                   help='prefer epochs where 16x2@25 and 8x4@25 both reach 180')
    e.add_argument('--select_mode', choices=['gap', 'latest'], default='gap',
                   help='gap: highest mean gap recovery; latest: most recent '
                        'epoch passing the gates (for losses that are not sum rate)')
    e.add_argument('--select_gap_floor', type=float, default=-float('inf'))
    e.add_argument('--ckpt_every', type=int, default=100,
                   help='also save checkpoint_ep<N>.pt every N epochs (0 = off)')
    e.add_argument('--resume', type=str, default='',
                   help='warm-start the raw weights (shape-safe) from a checkpoint; '
                        'optimizer, LR schedule, EMA and epoch start fresh')
    e.add_argument('--eval_only', type=str, default='', metavar='CKPT',
                   help='score CKPT on the test split and exit, without training; '
                        'the architecture, physics and rZF flags are taken from CKPT')
    e.add_argument('--eval_weights', choices=['ema', 'raw'], default='ema',
                   help='with --eval_only: the EMA weights, which the end-of-training '
                        'test reports, or the raw weights, which are deployed')
    return p


def validate_args(args: argparse.Namespace) -> None:
    """Reject unsupported flag combinations before any data or model is built."""
    n_stages = args.n_stages
    stage_weights = [float(w) for w in args.stage_weights.split(',')]
    eval_snrs = [float(s) for s in args.eval_snrs.split(',')]
    rank_weights = [float(w) for w in args.rank_weights.split(',')]
    if len(stage_weights) != n_stages:
        raise SystemExit(f'--stage_weights has {len(stage_weights)} values, '
                         f'--n_stages is {n_stages}')
    if len(rank_weights) != 4 or min(rank_weights) < 0 or sum(rank_weights) <= 0:
        raise SystemExit(f'--rank_weights needs 4 non-negative values, got {args.rank_weights}')
    # Results and references are keyed '<config>@<snr>dB' with whole-dB SNRs,
    # so 7 and 7.5 would share a key; refuse fractional values outright.
    fractional = [s for s in eval_snrs + [args.snr_base] if not float(s).is_integer()]
    if fractional:
        raise SystemExit(f'--eval_snrs and --snr_base must be whole dB, got {fractional}')
    if len(set(eval_snrs)) != len(eval_snrs):
        raise SystemExit(f'--eval_snrs has repeated values: {args.eval_snrs}')
    # snr_base drives the periodic evaluations and checkpoint selection, which
    # --eval_only does not run.
    if not args.eval_only and args.snr_base not in eval_snrs:
        raise SystemExit('--snr_base must be one of --eval_snrs')
    # The token canvas is fixed at 16 UEs: evaluation always covers 16-UE
    # groups and shipped checkpoints are built for that canvas.
    # Sampling and EVAL_CONFIGS use ranks 1..4, and the WMMSE aux blocks and
    # the encoder's feature width are built for 4x4 per-UE blocks, so the recipe
    # supports exactly d_max = 4.
    if args.d_max != 4:
        raise SystemExit(f'--d_max must be 4 (ranks 1..4, 4x4 per-UE blocks), '
                         f'got {args.d_max}')
    if args.eval_samples < 1:
        raise SystemExit(f'--eval_samples must be >= 1, got {args.eval_samples}')
    if args.eval_only and args.resume:
        raise SystemExit('--eval_only scores a checkpoint as it is; drop --resume')
    if not 1 <= args.min_ue <= args.max_ue <= M3Config.n_ue_max:
        raise SystemExit(f'need 1 <= --min_ue <= --max_ue <= {M3Config.n_ue_max}, '
                         f'got {args.min_ue}, {args.max_ue}')


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse and validate ``argv`` and fill the derived and wire-format keys."""
    args = build_parser().parse_args(argv)
    validate_args(args)
    if args.gelu is None:
        args.gelu = 'tanh' if args.physics_mode.startswith('cuda_parity') else 'erf'
    # Checkpoint-format keys of the reference implementation.
    args.arch, args.input_mode, args.mu_mode = 'm1', 'conv_h', 'sigmoid'
    return args


# =============================================================================
# MAIN
# =============================================================================

def main(argv: Optional[list[str]] = None) -> None:
    """Train, evaluate and checkpoint one run; see README section 6."""
    args = parse_args(argv)
    n_stages = args.n_stages
    stage_weights = [float(w) for w in args.stage_weights.split(',')]
    eval_snrs = [float(s) for s in args.eval_snrs.split(',')]
    rank_weights = [float(w) for w in args.rank_weights.split(',')]

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    eval_ckpt = load_eval_checkpoint(args, device) if args.eval_only else None
    n_stages = args.n_stages

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training.log"
    best_path = out_dir / "best_model.pt"
    eval_hist_path = out_dir / "eval_history.jsonl"
    milestones = MilestoneLog(out_dir)

    # ---- Data ----
    train_files, val_files, test_files = split_shards(args.channel_dir)
    print("\n=== Loading datasets ===")
    splits = {}
    if not args.eval_only:
        print("Train:"); splits['train'] = train_ds = RawChannelDataset(train_files)  # noqa: E702
        print("Val:");   splits['val'] = val_ds = RawChannelDataset(val_files)        # noqa: E702
    print("Test:");  splits['test'] = test_ds = RawChannelDataset(test_files)    # noqa: E702
    for split, ds in splits.items():
        if ds.channels.shape[1:] != (N_ANT, 32):
            raise SystemExit(f'expected [{N_ANT}, 32] channels (16 UE x 2 layers), got '
                             f'{list(ds.channels.shape[1:])} in the {split} split; '
                             f'regenerate with dataset_gen/generate_uma_dataset.sh')
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # ---- Model ----
    model, cfg = build_model(args, device)
    if eval_ckpt is not None:
        model.load_state_dict(eval_ckpt['model_state_dict'])
        if args.eval_weights == 'ema':
            ema = EMAModel(model)
            ema.load_state_dict(eval_ckpt['ema_state_dict'])
            ema.apply(model)
        refs = load_or_compute_references(
            args, reference_protocol(args, eval_snrs, val_files, test_files),
            None, test_ds, eval_snrs, device)
        (out_dir / "wmmse_references.json").write_text(json.dumps(refs, indent=2))
        title = (f"EVAL -- {args.eval_only} [{args.eval_weights} weights], epoch "
                 f"{eval_ckpt.get('epoch', '?')}, {n_stages} stages, "
                 f"physics {args.physics_mode}")
        result, final = score_test_split(model, test_loader, refs['test'], eval_snrs,
                                         args, device, title)
        print(result)
        (out_dir / "eval_results.txt").write_text(result)
        (out_dir / "eval_results.json").write_text(json.dumps(final, indent=2))
        return

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=device.type == 'cuda',
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    if args.resume:
        if not os.path.isfile(args.resume):
            raise SystemExit(f'--resume {args.resume}: no such file')
        ckpt = torch.load(args.resume, weights_only=True, map_location=device)
        src, tgt = ckpt['model_state_dict'], model.state_dict()
        keep = {k: v for k, v in src.items()
                if k in tgt and tuple(v.shape) == tuple(tgt[k].shape)}
        model.load_state_dict(keep, strict=False)
        skipped = [k for k in tgt if k not in keep]
        print(f"Resumed from {args.resume}, epoch {ckpt.get('epoch', '?')} "
              f"(loaded {len(keep)}/{len(tgt)} tensors)")
        if skipped:
            print(f"  re-initialised: {skipped}")

    optimizer = optim.AdamW([
        {'params': model.get_non_mu_params(), 'lr': args.lr},
        {'params': model.get_mu_params(), 'lr': args.lr * args.mu_lr_scale},
    ], weight_decay=0.01)
    scheduler = DecayingCosineWarmRestarts(optimizer, T_0=args.lr_t0, T_mult=args.lr_tmult,
                                           eta_min=1e-5, decay_factor=args.lr_decay_factor)
    ema = EMAModel(model, args.ema_decay) if args.ema_decay > 0 else None

    # ---- References ----
    refs = load_or_compute_references(
        args, reference_protocol(args, eval_snrs, val_files, test_files),
        val_ds, test_ds, eval_snrs, device)
    (out_dir / "wmmse_references.json").write_text(json.dumps(refs, indent=2))

    n_params = sum(p.numel() for p in model.parameters())
    header = (
        f"\n{'=' * 80}\n  Train M3 MLBF ({n_stages} stages, loss={args.loss}"
        f"{f' alpha={args.alpha}' if args.loss == 'alpha' else ''})\n{'=' * 80}\n"
        f"  Device:     {device}\n"
        f"  Model:      {n_params:,} params, d_ue={cfg.d_ue} heads={cfg.n_heads}/"
        f"kv{cfg.n_kv_heads} layers={cfg.n_layers} ffn={cfg.d_ffn} "
        f"out_hidden={cfg.output_hidden} gelu={args.gelu}\n"
        f"  Physics:    {args.physics_mode}   rZF lambda_c: {args.rzf_lambda_c}\n"
        f"  Train SNR:  [{args.snr_min}, {args.snr_max}] dB ({args.snr_dist}) "
        f"+/- {args.snr_var} per UE\n"
        f"  Eval:       first {args.eval_samples} val/test samples per bin, "
        f"+/- {args.eval_snr_var} dB per UE (model and references alike)\n"
        f"  Sampling:   n_ue [{args.min_ue}, {args.max_ue}], mixed {args.mixed_prob}, "
        f"rank weights {rank_weights}\n"
        f"  Cap signal: hinge {args.cap_hinge} (target {args.cap_hinge_target}), "
        f"replay {args.cap_replay_prob}, select {args.select_mode}"
        f"{' cap-aware' if args.select_cap_aware else ''}\n"
        f"  LR:         {args.lr} (mu x{args.mu_lr_scale}), T0={args.lr_t0}, "
        f"Tmult={args.lr_tmult}, decay={args.lr_decay_factor}\n"
        f"  Train:      {len(train_ds)} samples, {args.batches_per_epoch} batches/ep, "
        f"{args.epochs} epochs\n{'=' * 80}\n")
    print(header)
    log_path.write_text(header)
    milestones.send("Training started", header)

    def checkpoint(epoch: int, eval_results: Optional[dict]) -> dict:
        """Checkpoint dict for ``epoch``: weights, optimizer, schedule, EMA, args, references."""
        save = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'eval_results': eval_results,
            'config': {'d_max': cfg.d_max, 'd_ue': cfg.d_ue, 'n_heads': cfg.n_heads,
                       'n_layers': cfg.n_layers, 'd_ffn': cfg.d_ffn},
            'args': vars(args),
            'references': refs,
        }
        if ema:
            save['ema_state_dict'] = ema.state_dict()
        return save

    def log(line: str) -> None:
        """Print ``line`` and append it to ``training.log``."""
        print(line)
        with open(log_path, 'a') as f:
            f.write(line + "\n")

    # ---- Training loop ----
    best_sel = best_avg_gap = best_primary_mi = -float('inf')
    last_eval: Optional[dict] = None
    patience_ctr = recovery_count = n_skipped = 0
    min_epochs = 50
    primary_key = f"16x2@{int(args.snr_base)}dB"
    start = time.time()
    train_iter = iter(train_loader)

    def next_batch() -> torch.Tensor:
        """Next training batch, restarting the loader when it runs out."""
        nonlocal train_iter
        try:
            return next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            return next(train_iter)

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        ep_loss = ep_mi = ep_mu = 0.0
        n_batches = 0
        for _ in range(args.batches_per_epoch):
            bcfg = sample_config_mixed(args.min_ue, args.max_ue,
                                       mixed_prob=args.mixed_prob,
                                       rank_weights=rank_weights)
            force_hi = args.cap_replay_prob > 0 and random.random() < args.cap_replay_prob
            if force_hi:
                bcfg = random.choice([BatchConfig.uniform(8, 4), BatchConfig.uniform(16, 2)])
            if force_hi:
                snr_train = args.snr_max
            elif args.snr_dist == 'beta':
                snr_train = args.snr_min + (args.snr_max - args.snr_min) * \
                    random.betavariate(1.5, 2.5)
            else:
                snr_train = random.uniform(args.snr_min, args.snr_max)

            H_c, V_c, snr_pu, S0, T0 = prepare_batch(
                next_batch(), bcfg, snr_train, args.snr_var, device,
                args.rzf_lambda_c)
            K = bcfg.K

            loss = torch.zeros((), device=device)
            mi_last = mu_last = None
            for out in unfold_stages(model, H_c, snr_pu, bcfg, V_c, S0, T0,
                                     n_stages):
                w = stage_weights[out.stage]
                if args.loss == 'alpha':
                    per_ue = compute_per_ue_mi(H_c, out.V, NOISE_VAR, bcfg)
                    mi_last = per_ue.sum(dim=1).mean()
                    loss = loss - w * alpha_fair_utility(per_ue, args.alpha)
                else:
                    mi_last = compute_mimo_mi(H_c, out.V, NOISE_VAR, bcfg).mean()
                    loss = loss - w * mi_last / K
                mu_last = out.mu.mean().item()

            # Cap-margin hinge: on high-load, high-SNR batches push the final
            # MI above the target, so the worst (cap) bins get direct gradient.
            if args.cap_hinge > 0 and K >= args.cap_hinge_K and snr_train >= args.cap_hinge_snr:
                deficit = torch.clamp(args.cap_hinge_target - mi_last, min=0.0)
                loss = loss + args.cap_hinge * deficit.pow(2) / K

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not (torch.isfinite(loss) and torch.isfinite(grad_norm)):
                # One bad batch must not write NaN into every parameter.
                optimizer.zero_grad(set_to_none=True)
                n_skipped += 1
                if n_skipped <= 20 or n_skipped % 100 == 0:
                    print(f"  [skip] non-finite step @ ep{epoch + 1} (total {n_skipped})")
                continue
            optimizer.step()
            if ema:
                ema.update(model)
            ep_loss += loss.item()
            ep_mi += mi_last.item()
            ep_mu += mu_last
            n_batches += 1

        scheduler.step()
        nb = max(n_batches, 1)
        log(f"Ep {epoch + 1:4d}/{args.epochs} ({time.time() - t0:.1f}s) "
            f"LR={optimizer.param_groups[0]['lr']:.1e} loss={ep_loss / nb:.4f} "
            f"MI={ep_mi / nb:.1f} mu={ep_mu / nb:.0f}")

        # ---- Periodic evaluation (EMA weights, validation shards) ----
        if (epoch + 1) % args.eval_every == 0 or epoch == 0:
            full = (epoch + 1) % args.full_eval_every == 0
            if ema:
                ema.apply(model)
            model.eval()
            eval_results = {}
            for ecfg in EVAL_CONFIGS:
                if not full and ecfg.label not in QUICK_EVAL_LABELS:
                    continue
                for snr_db in (eval_snrs if full else [args.snr_base]):
                    mi, mu = eval_mi(model, val_loader, ecfg, snr_db, args.eval_snr_var,
                                     args.eval_samples, n_stages, args.rzf_lambda_c, device)
                    rk = f"{ecfg.label}@{int(snr_db)}"
                    r, wm = refs['val']['rzf'][rk], refs['val']['wmmse'][rk]
                    gap = (mi - r) / max(wm - r, 1e-10) * 100
                    eval_results[f"{rk}dB"] = {'config': ecfg.label, 'snr_db': int(snr_db),
                                               'mi': mi, 'rzf': r, 'wmmse': wm,
                                               'gap_recovery': gap, 'mu': mu}
                    with open(eval_hist_path, 'a') as fh:
                        fh.write(json.dumps({'epoch': epoch + 1, 'config': ecfg.label,
                                             'snr_db': int(snr_db), 'mi': round(mi, 2),
                                             'gap': round(gap, 1)}) + "\n")
            if ema:
                ema.restore(model)
            model.train()

            parts = [f"{lbl}:{eval_results[f'{lbl}@{int(args.snr_base)}dB']['mi']:.1f}"
                     f"({eval_results[f'{lbl}@{int(args.snr_base)}dB']['gap_recovery']:.0f}%)"
                     for lbl in QUICK_EVAL_LABELS]
            log(f"  Eval{' [FULL]' if full else ''}: " + " | ".join(parts))
            last_eval = eval_results
            # Rank on the same grid every time (the quick configs at snr_base),
            # so a full-eval epoch never competes on a different set of bins.
            avg_gap = float(np.mean([eval_results[f"{lbl}@{int(args.snr_base)}dB"]
                                     ['gap_recovery'] for lbl in QUICK_EVAL_LABELS]))
            primary_mi = eval_results[primary_key]['mi']
            cap_ok = min(eval_results.get(k, {}).get('mi', 0.0) for k in CAP_BINS) >= CAP_THRESHOLD
            if args.select_mode == 'latest':
                ok = avg_gap >= args.select_gap_floor and (cap_ok or not args.select_cap_aware)
                sel = float(epoch + 1) if ok else -float('inf')
            else:
                sel = avg_gap + (1e4 if args.select_cap_aware and cap_ok else 0.0)

            if sel > best_sel:
                best_sel, best_avg_gap, best_primary_mi = sel, avg_gap, primary_mi
                patience_ctr = 0
                torch.save(checkpoint(epoch, eval_results), best_path)
                log("  *BEST*")
                milestones.send(f"New best @ ep {epoch + 1}: avg gap {avg_gap:.1f}% "
                                f"16x2={primary_mi:.1f} cap={'PASS' if cap_ok else 'FAIL'}")
            elif epoch >= min_epochs:
                patience_ctr += 1

            # Collapse: roll back to the best checkpoint and halve the LR.
            if (best_primary_mi > 0 and epoch >= min_epochs
                    and primary_mi < best_primary_mi * args.collapse_threshold):
                recovery_count += 1
                milestones.send(f"COLLAPSE ep {epoch + 1}: 16x2 MI={primary_mi:.1f} vs "
                                f"best {best_primary_mi:.1f} (#{recovery_count})")
                if recovery_count > args.max_recoveries:
                    log("  ** max recoveries exceeded")
                    break
                if best_path.is_file():
                    ck = torch.load(best_path, weights_only=True, map_location=device)
                    model.load_state_dict(ck['model_state_dict'])
                    if ema:
                        ema = EMAModel(model, args.ema_decay)
                    # Halve the schedule's peaks too, or its next step would
                    # restore the old LR.
                    for pg in optimizer.param_groups:
                        pg['lr'] *= 0.5
                    scheduler.base_lrs = [lr * 0.5 for lr in scheduler.base_lrs]

            (out_dir / "state.json").write_text(json.dumps({
                'epoch': epoch + 1, 'best_avg_gap': best_avg_gap,
                'best_primary_mi': best_primary_mi, 'eval_results': eval_results,
                'elapsed': time.time() - start}, indent=2))

        if patience_ctr >= args.patience:
            milestones.send(f"Early stop at ep {epoch + 1}: no improvement for "
                            f"{args.patience} evaluations")
            break
        if args.ckpt_every and (epoch + 1) % args.ckpt_every == 0:
            torch.save(checkpoint(epoch, last_eval), out_dir / f"checkpoint_ep{epoch + 1}.pt")

    # ---- Final test (best checkpoint, EMA weights, test shards) ----
    print(f"\n{'=' * 80}\nFinal test with best model...")
    if best_path.is_file():
        ck = torch.load(best_path, weights_only=True, map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        if ema and 'ema_state_dict' in ck:
            ema.load_state_dict(ck['ema_state_dict'])
            ema.apply(model)
    title = f"FINAL TEST -- M3 ({n_stages} stages, loss={args.loss})"
    result, final = score_test_split(model, test_loader, refs['test'], eval_snrs,
                                     args, device, title)
    log(result)
    (out_dir / "results.txt").write_text(result)
    (out_dir / "final_results.json").write_text(json.dumps(final, indent=2))
    milestones.send("Training complete", result)


if __name__ == "__main__":
    main()
