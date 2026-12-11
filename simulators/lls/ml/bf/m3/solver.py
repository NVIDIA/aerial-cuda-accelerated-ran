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

"""Analytic initialization, auxiliary updates and physics for M3 inference."""

from __future__ import annotations

import math
from typing import TypedDict

import torch
import torch.nn as nn

from .utils import BatchConfig

# ── Precoding initialization and auxiliary updates ──────────────────────


def compute_rzf_torch(
    H_c: torch.Tensor, K: int, P_total: float = 1.0, *, lambda_c: float = 0.3
) -> torch.Tensor:
    """Batched regularized Zero-Forcing. H_c: [B, N_ant, K_max] -> V: [B, N_ant, K]."""
    H = H_c[:, :, :K].transpose(-1, -2)

    H_fro_sq = (torch.abs(H) ** 2).sum(dim=(-2, -1))
    lam = torch.full_like(H_fro_sq, lambda_c * K / P_total)

    HH_t = torch.bmm(H, H.conj().transpose(-1, -2))
    I_K = torch.eye(K, dtype=H.dtype, device=H.device).unsqueeze(0)
    inv_term = torch.linalg.inv(HH_t + lam.view(-1, 1, 1) * I_K)
    V = torch.bmm(H.conj().transpose(-1, -2), inv_term)

    col_norms = torch.sqrt((torch.abs(V) ** 2).sum(dim=1, keepdim=True) + 1e-10)
    V = V / (math.sqrt(K) * col_norms)

    pwr = (torch.abs(V) ** 2).sum(dim=(-2, -1), keepdim=True)
    V = V * torch.sqrt(
        torch.tensor(P_total, device=H.device, dtype=torch.float32) / (pwr.real + 1e-10)
    )
    return V


class _PhysicsIndices(TypedDict):
    K: int
    bd_dst_idx: torch.Tensor
    bd_src_idx: torch.Tensor
    row_idx: torch.Tensor
    col_idx: torch.Tensor
    row_valid: torch.Tensor
    block_valid: torch.Tensor
    diag_pad: torch.Tensor


_INDEX_CACHE: dict = {}


def _bcfg_key(
    bcfg: BatchConfig,
    n_ant: int,
    d_max: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[int, tuple[int, ...], int, int, int, str, str]:
    # Key by layout contents rather than object identity. Python can reuse an
    # object's ID after release; different rank layouts with the same K must
    # never share stale scatter/gather indices.
    return (bcfg.n_ue, tuple(bcfg.ranks), bcfg.K, n_ant, d_max, str(device), str(dtype))


def _get_indices(
    bcfg: BatchConfig,
    n_ant: int,
    d_max: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> _PhysicsIndices:
    """Build (and cache) the scatter / gather indices for this bcfg.

    Returns a dict with:
      bd_dst_idx, bd_src_idx : flat indices for _build_block_diag scatter
      hv_row_idx             : (n_ue, d_max) row indices into HV (B, K, K)
      hv_col_idx             : (n_ue, d_max) col indices into HV
      block_valid            : (n_ue, d_max, d_max) bool mask of valid entries
                               in a d_max-padded block
      diag_pad               : (n_ue, d_max, d_max) identity padding for
                               filling invalid slots in the padded blocks
    """
    key = _bcfg_key(bcfg, n_ant, d_max, device, dtype)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached

    K = bcfg.K
    n_ue = bcfg.n_ue

    # ── (A) _build_block_diag scatter ───────────────────────────────────
    dst_rows, dst_cols, src_idx = [], [], []
    for k in range(n_ue):
        dk = bcfg.ranks[k]
        i0 = bcfg.offsets[k]
        for i in range(dk):
            for j in range(dk):
                dst_rows.append(i0 + i)
                dst_cols.append(i0 + j)
                src_idx.append(k * d_max * d_max + i * d_max + j)
    bd_dst_idx = torch.tensor(
        [r * K + c for r, c in zip(dst_rows, dst_cols)], device=device, dtype=torch.long
    )
    bd_src_idx = torch.tensor(src_idx, device=device, dtype=torch.long)

    # ── (B) wmmse_aux gather: for each UE k, indices into HV rows ──────
    # HV shape is (B, K, K). For UE k, the relevant submatrix is
    # HV[:, offsets[k]:offsets[k]+ranks[k], :] of shape (B, d_k, K).
    # We materialise a d_max-padded version (B, n_ue, d_max, K) where
    # invalid rows are 0 (so subsequent matmul with masked padding produces 0).
    row_idx = torch.zeros(n_ue, d_max, device=device, dtype=torch.long)
    row_valid = torch.zeros(n_ue, d_max, device=device, dtype=torch.bool)
    for k in range(n_ue):
        dk = bcfg.ranks[k]
        i0 = bcfg.offsets[k]
        for i in range(d_max):
            if i < dk:
                row_idx[k, i] = i0 + i
                row_valid[k, i] = True
            else:
                # Point at row 0 (any valid row); we mask afterwards.
                row_idx[k, i] = 0
                row_valid[k, i] = False

    # Column indices: for UE k, S_k = HV[:, sl, sl] of shape (B, d_k, d_k).
    # Padded S has shape (B, n_ue, d_max, d_max). We need col indices into
    # the d_max-padded HV row (so within the K columns) at positions
    # offsets[k] + j for j < d_k, else 0 (masked).
    col_idx = torch.zeros(n_ue, d_max, device=device, dtype=torch.long)
    col_valid = torch.zeros(n_ue, d_max, device=device, dtype=torch.bool)
    for k in range(n_ue):
        dk = bcfg.ranks[k]
        i0 = bcfg.offsets[k]
        for j in range(d_max):
            if j < dk:
                col_idx[k, j] = i0 + j
                col_valid[k, j] = True
            else:
                col_idx[k, j] = 0
                col_valid[k, j] = False

    # block_valid[k, i, j] = row_valid[k, i] & col_valid[k, j]
    block_valid = row_valid.unsqueeze(-1) & col_valid.unsqueeze(
        -2
    )  # (n_ue, d_max, d_max)

    # Identity padding to fill invalid slots in (n_ue, d_max, d_max) matrices
    # so that solve/inv don't choke. Pattern: identity on padded diag positions.
    diag_pad = torch.zeros(n_ue, d_max, d_max, device=device, dtype=dtype)
    for k in range(n_ue):
        dk = bcfg.ranks[k]
        for i in range(dk, d_max):
            diag_pad[k, i, i] = 1.0

    out = {
        "K": K,
        "bd_dst_idx": bd_dst_idx,
        "bd_src_idx": bd_src_idx,
        "row_idx": row_idx,
        "col_idx": col_idx,
        "row_valid": row_valid,  # (n_ue, d_max)
        "block_valid": block_valid,  # (n_ue, d_max, d_max)
        "diag_pad": diag_pad,  # (n_ue, d_max, d_max)
    }
    _INDEX_CACHE[key] = out
    return out


# ── P2: vectorised _build_block_diag ─────────────────────────────────────


def build_block_diag_fast(
    blocks: torch.Tensor,
    bcfg: BatchConfig,
    device: torch.device | str,
    dtype: torch.dtype,
    d_max: int = 4,
) -> torch.Tensor:
    """blocks : (B, n_ue, d_max, d_max) → out : (B, K, K).

    Single kernel launch via index_put_ on a flat (B, K*K) buffer.
    """
    idx = _get_indices(bcfg, n_ant=0, d_max=d_max, device=device, dtype=dtype)
    B = blocks.shape[0]
    K = idx["K"]
    out = torch.zeros(B, K * K, dtype=dtype, device=device)
    src_flat = blocks.reshape(B, -1)  # (B, n_ue*d_max*d_max)
    src = src_flat.index_select(1, idx["bd_src_idx"])  # (B, M)
    out.index_copy_(1, idx["bd_dst_idx"], src)
    return out.view(B, K, K)


# ── P3: vectorised wmmse_aux_torch ───────────────────────────────────────


def wmmse_aux_torch_fast(
    H_c: torch.Tensor,
    V_c: torch.Tensor,
    noise_var: float,
    bcfg: BatchConfig,
    d_max: int = 4,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorised version: replaces per-UE Python loop with batched ops on
    d_max-padded (B, n_ue, d_max, d_max) tensors.

    Mathematically equivalent up to the padding scheme (invalid slots get
    identity padding so solve/inv don't fail, and are masked out at the end).
    """
    K = bcfg.K
    B = H_c.shape[0]
    n_ue = bcfg.n_ue
    dtype = H_c.dtype
    device = H_c.device

    idx = _get_indices(bcfg, n_ant=0, d_max=d_max, device=device, dtype=dtype)
    row_idx = idx["row_idx"]  # (n_ue, d_max)
    col_idx = idx["col_idx"]  # (n_ue, d_max)
    row_valid = idx["row_valid"]  # (n_ue, d_max)

    block_valid = idx["block_valid"]  # (n_ue, d_max, d_max)
    diag_pad = idx["diag_pad"]  # (n_ue, d_max, d_max)

    # HV : (B, K, K)
    H = H_c[:, :, :K].transpose(-1, -2)
    HV = torch.bmm(H, V_c[:, :, :K])

    # Build HV_pad : (B, n_ue, d_max, K) by gathering rows.
    # row_idx is (n_ue, d_max). For each batch b, we gather HV[b, row_idx[k,i], :].
    row_idx_flat = row_idx.reshape(-1)  # (n_ue*d_max,)
    HV_pad = HV[:, row_idx_flat, :].reshape(B, n_ue, d_max, K)  # (B, n_ue, d_max, K)
    # Zero out invalid rows
    HV_pad = HV_pad * row_valid.to(dtype).reshape(1, n_ue, d_max, 1)

    # S_pad[b, k, i, j] = HV_pad[b, k, i, col_idx[k, j]]   for j < d_k else 0
    # Gather columns: HV_pad shape (B, n_ue, d_max, K) → pick K dim
    col_idx_exp = col_idx.unsqueeze(0).unsqueeze(2).expand(B, n_ue, d_max, d_max)
    S_pad = torch.gather(HV_pad, dim=3, index=col_idx_exp)  # (B, n_ue, d_max, d_max)
    # Mask invalid (k, i, j) cells
    S_pad = S_pad * block_valid.to(dtype).unsqueeze(0)

    # R_pad = HV_pad @ HV_pad^H + noise·identity   shape (B, n_ue, d_max, d_max)
    HV_HVH = torch.matmul(
        HV_pad, HV_pad.conj().transpose(-1, -2)
    )  # (B, n_ue, d_max, d_max)
    I_dm = torch.eye(d_max, dtype=dtype, device=device)
    R_pad = HV_HVH + noise_var * I_dm.view(1, 1, d_max, d_max)
    # Add identity in invalid padded diagonal positions so solve doesn't fail
    R_pad = R_pad + diag_pad.unsqueeze(0)

    # U_pad = solve(R_pad, S_pad)   shape (B, n_ue, d_max, d_max)
    U_pad = torch.linalg.solve(R_pad, S_pad)

    # E_pad = identity - S^H @ U   (only the d_k×d_k upper-left block matters)
    E_pad = I_dm.view(1, 1, d_max, d_max) - torch.matmul(
        S_pad.conj().transpose(-1, -2), U_pad
    )
    # Pad invalid diag too so inv doesn't fail
    E_pad = E_pad + diag_pad.unsqueeze(0) + eps * I_dm.view(1, 1, d_max, d_max)

    W_pad = torch.linalg.inv(E_pad)
    UW = torch.matmul(U_pad, W_pad)
    S_out = torch.matmul(UW, U_pad.conj().transpose(-1, -2))
    T_out = UW

    # Final mask: outside the valid d_k × d_k subblock should be 0
    mask = block_valid.to(dtype).unsqueeze(0)  # (1, n_ue, d_max, d_max)
    S_out = S_out * mask
    T_out = T_out * mask
    return S_out, T_out


def project_spd_blocks(
    S_blocks: torch.Tensor,
    bcfg: BatchConfig,
    rel_floor: float = 1e-4,
    abs_floor: float = 1e-12,
) -> torch.Tensor:
    """Project each active Hermitian S block onto CUDA Physics' PD cone.

    Every eigenvalue is floored at ``max(rel_floor * ||S_k||_2, abs_floor)``.
    CUDA uses closed-form eigensystems for rank 1/2 and a Jacobi eigensolver
    for rank 3/4; `torch.linalg.eigh` reproduces the algorithm, not CUDA's
    instruction sequence, so results can differ by a few FP32 ulps.

    Args:
        S_blocks: ``[B, n_ue, d_max, d_max]`` complex blocks.
        bcfg: Rank layout; only the leading ``rank x rank`` block of each UE
            is projected, the padding stays zero.

    Returns:
        Projected blocks with the same shape as ``S_blocks``.
    """
    projected = torch.zeros_like(S_blocks)
    for ue, rank in enumerate(bcfg.ranks):
        block = S_blocks[:, ue, :rank, :rank]
        block = 0.5 * (block + block.conj().transpose(-1, -2))
        eigenvalues, eigenvectors = torch.linalg.eigh(block)
        spectral_norm = eigenvalues.abs().amax(dim=-1, keepdim=True)
        floor = torch.clamp(spectral_norm * rel_floor, min=abs_floor)
        clamped = torch.maximum(eigenvalues, floor)
        projected[:, ue, :rank, :rank] = torch.matmul(
            eigenvectors * clamped.unsqueeze(-2), eigenvectors.conj().transpose(-1, -2)
        )
    return projected


def _cholesky_solve_diag_floor(
    matrix: torch.Tensor, rhs: torch.Tensor, diag_eps: float
) -> torch.Tensor:
    """Solve Hermitian ``matrix @ x = rhs`` by Cholesky with floored pivots.

    Like the CUDA kernel, each pivot ``L[j, j]^2`` is clamped to at least
    ``diag_eps`` instead of failing the whole sample. ``matrix`` is
    ``[B, K, K]``; only its lower triangle is read.
    """
    batch, size = matrix.shape[:2]
    factor = torch.zeros_like(matrix)
    for col in range(size):
        if col:
            previous = factor[:, col, :col]
            correction = (previous * previous.conj()).sum(dim=-1).real
        else:
            correction = torch.zeros(
                batch, dtype=matrix.real.dtype, device=matrix.device
            )
        diagonal = torch.sqrt(
            torch.clamp(matrix[:, col, col].real - correction, min=diag_eps)
        )
        factor[:, col, col] = diagonal.to(matrix.dtype)
        if col + 1 < size:
            if col:
                correction = torch.einsum(
                    "bik,bk->bi",
                    factor[:, col + 1 :, :col],
                    factor[:, col, :col].conj(),
                )
            else:
                correction = torch.zeros(
                    batch, size - col - 1, dtype=matrix.dtype, device=matrix.device
                )
            factor[:, col + 1 :, col] = (
                matrix[:, col + 1 :, col] - correction
            ) / diagonal.unsqueeze(-1)
    intermediate = torch.linalg.solve_triangular(factor, rhs, upper=False)
    return torch.linalg.solve_triangular(
        factor.conj().transpose(-1, -2), intermediate, upper=True
    )


class WMMSEPhysicsLayerSpd(nn.Module):
    """FP32 SPD projection and Woodbury solve matching MLsim cuda_spd mode.

    All operations use PyTorch; this layer loads no native cuPHY runtime.
    The stage-0 output remains FP32, matching MLsim's reference mode.
    """

    def __init__(self, n_ant: int = 64, d_max: int = 4) -> None:
        super().__init__()
        self.n_ant = n_ant
        self.d_max = d_max

    @staticmethod
    def _invert_blocks(blocks: torch.Tensor, bcfg: BatchConfig) -> torch.Tensor:
        inverse = torch.zeros_like(blocks)
        for ue, rank in enumerate(bcfg.ranks):
            inverse[:, ue, :rank, :rank] = torch.linalg.inv(blocks[:, ue, :rank, :rank])
        return inverse

    def forward(
        self,
        H_c: torch.Tensor,
        S_blocks: torch.Tensor,
        T_blocks: torch.Tensor,
        mu: torch.Tensor,
        bcfg: BatchConfig,
    ) -> torch.Tensor:
        S_work = project_spd_blocks(S_blocks, bcfg)
        T = build_block_diag_fast(T_blocks, bcfg, H_c.device, H_c.dtype, self.d_max)
        H = H_c[:, :, : bcfg.K].transpose(-1, -2)
        H_H = H_c[:, :, : bcfg.K].conj()
        mu_flat = mu.reshape(H_c.shape[0])
        S_inv = build_block_diag_fast(
            self._invert_blocks(S_work, bcfg), bcfg, H.device, H.dtype, self.d_max
        )
        inv_mu = (1.0 / mu_flat).to(H.dtype).reshape(-1, 1, 1)
        mu_bcast = mu_flat.to(H.dtype).reshape(-1, 1, 1)
        Q = torch.bmm(H, H_H)
        matrix = S_inv + inv_mu * Q
        eye = torch.eye(bcfg.K, dtype=matrix.dtype, device=matrix.device).unsqueeze(0)
        matrix = matrix + 1e-6 * eye
        rhs = torch.bmm(Q, T)
        matrix = 0.5 * (matrix + matrix.conj().transpose(-1, -2))
        solved = _cholesky_solve_diag_floor(matrix, rhs, 1e-12)
        inner = mu_bcast * T - solved
        value = torch.bmm(H_H, inner)
        power = (value.abs() ** 2).sum(dim=(-2, -1), keepdim=True)
        return value * torch.rsqrt(power + 1e-10)


def quantize_complex_fp16(value: torch.Tensor) -> torch.Tensor:
    """Round complex components through FP16 at the rZF storage boundary."""
    return torch.complex(value.real.half().float(), value.imag.half().float())
