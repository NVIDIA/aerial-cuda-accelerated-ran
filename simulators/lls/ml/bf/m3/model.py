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

"""Packed-token architectures for M3 inference and custom bundles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import BatchConfig

# ═══════════════════════════════════════════════════════════════════════════
# Per-UE feature packing (vectorised block gather)
# ═══════════════════════════════════════════════════════════════════════════


class _FeatureIndices(TypedDict):
    col_idx_flat: torch.Tensor
    valid: torch.Tensor
    rank_oh: torch.Tensor


# Module-level cache: immutable layout contents + dimensions + device → index dict
_FEAT_IDX_CACHE: dict = {}


def _feat_key(
    bcfg: BatchConfig, d_max: int, device: torch.device | str
) -> tuple[tuple[int, ...], tuple[int, ...], int, int, int, str]:
    return (
        tuple(bcfg.ranks),
        tuple(bcfg.offsets),
        bcfg.K,
        bcfg.n_ue,
        d_max,
        str(device),
    )


def _get_feat_indices(
    bcfg: BatchConfig, d_max: int, device: torch.device | str
) -> _FeatureIndices:
    """Build (and cache) the column-gather index + validity mask.

    Returns dict with:
      col_idx_flat : (n_ue*d_max,) long — source column in K for each
                     (ue, slot); padded slots point at column 0 (masked out).
      valid        : (n_ue, d_max) bool — True where slot < rank[ue].
      rank_oh      : (n_ue, d_max) float — one-hot of rank[ue]-1.
    """
    key = _feat_key(bcfg, d_max, device)
    cached = _FEAT_IDX_CACHE.get(key)
    if cached is not None:
        return cached

    n_ue = bcfg.n_ue
    col_idx = torch.zeros(n_ue, d_max, dtype=torch.long)
    valid = torch.zeros(n_ue, d_max, dtype=torch.bool)
    for k in range(n_ue):
        dk = bcfg.ranks[k]
        i0 = bcfg.offsets[k]
        for i in range(dk):
            col_idx[k, i] = i0 + i
            valid[k, i] = True
        # slots i >= dk keep col 0 / valid=False (masked to zero below)

    rank_ids = torch.tensor([r - 1 for r in bcfg.ranks], dtype=torch.long)
    out = {
        "col_idx_flat": col_idx.reshape(-1).to(device),
        "valid": valid.to(device),
        "rank_oh": F.one_hot(rank_ids, num_classes=d_max).float().to(device),
    }
    _FEAT_IDX_CACHE[key] = out
    return out


def get_rank_onehot(
    bcfg: BatchConfig, d_max: int, device: torch.device | str
) -> torch.Tensor:
    """(n_ue, d_max) one-hot rank encoding, cached per (bcfg, d_max, device).

    Building this inline in a forward pass copies a freshly-made CPU tensor to
    the GPU, which CUDA-graph capture rejects; it is fully determined by the
    batch config, so it is cached alongside the packing indices.
    """
    return _get_feat_indices(bcfg, d_max, device)["rank_oh"]


def pack_ue_blocks(
    H_c: torch.Tensor, V_c: torch.Tensor, bcfg: BatchConfig, n_ant: int, d_max: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorised replacement for the per-UE packing loop.

    Args:
        H_c : (B, n_ant, K) complex — channel
        V_c : (B, n_ant, K) complex — rZF beamformer
        bcfg, n_ant, d_max : batch config + dims

    Returns:
        H_ue, V_ue : (B, n_ue, n_ant, d_max) complex, zero-padded on
                     invalid (slot >= rank) positions — bit-identical to the
                     original loop output.
    """
    B = H_c.shape[0]
    n_ue = bcfg.n_ue

    idx = _get_feat_indices(bcfg, d_max, H_c.device)
    col = idx["col_idx_flat"]  # (n_ue*d_max,)
    valid = idx["valid"]  # (n_ue, d_max) bool

    # Gather columns → (B, n_ant, n_ue, d_max) → permute to (B, n_ue, n_ant, d_max)
    H_ue = H_c.index_select(-1, col).reshape(B, n_ant, n_ue, d_max).permute(0, 2, 1, 3)
    V_ue = V_c.index_select(-1, col).reshape(B, n_ant, n_ue, d_max).permute(0, 2, 1, 3)

    # Zero out padded slots. Multiply by complex {1, 0} mask (broadcasts).
    m = valid.view(1, n_ue, 1, d_max).to(H_c.dtype)
    H_ue = H_ue * m
    V_ue = V_ue * m
    return H_ue, V_ue


def clear_feature_cache() -> None:
    _FEAT_IDX_CACHE.clear()


class SNRFiLM(nn.Module):
    """Feature-wise Linear Modulation conditioned on per-UE SNR."""

    def __init__(self, d_ue: int = 256) -> None:
        super().__init__()
        self.gamma_net = nn.Sequential(
            nn.Linear(1, d_ue // 4), nn.GELU(), nn.Linear(d_ue // 4, d_ue)
        )
        self.beta_net = nn.Sequential(
            nn.Linear(1, d_ue // 4), nn.GELU(), nn.Linear(d_ue // 4, d_ue)
        )
        with torch.no_grad():
            self.gamma_net[-1].weight.mul_(0.01)
            self.gamma_net[-1].bias.fill_(1.0)
            self.beta_net[-1].weight.mul_(0.01)
            self.beta_net[-1].bias.zero_()

    def forward(self, ue_embed: torch.Tensor, snr_per_ue: torch.Tensor) -> torch.Tensor:
        snr_norm = (snr_per_ue / 30.0).unsqueeze(-1)
        gamma = self.gamma_net(snr_norm)
        beta = self.beta_net(snr_norm)
        return gamma * ue_embed + beta


# ═══════════════════════════════════════════════════════════════════════════
# Packed-token canvas (the M1 family)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class PackedTokenConfig:
    """M1 architecture config with depth-to-space tokenization."""

    n_ant: int = 64
    n_ue_max: int = 16
    d_max: int = 4
    d_ue: int = 64  # token width (baseline: 256)
    n_heads: int = 4  # attention heads (baseline: 8)
    n_layers: int = 5  # encoder layers (baseline: 4)
    d_ffn: int = 128  # FFN hidden dim (baseline: 512)
    # Inner MLP widths outside the transformer. d_local_out must stay
    # t_per_ue*d_ue for depth-to-space, but these bottlenecks can be reduced.
    local_hidden: int | None = None
    output_hidden: int | None = None
    # Number of Linear layers in the local encoder / output head MLPs.
    # 2 = Linear-GELU-Linear (default); 1 = a single Linear (drops one GEMM
    # and one GELU per block for latency).
    local_depth: int = 2
    output_depth: int = 2
    dropout: float = 0.1
    t_per_ue: int = 2  # NEW: tokens generated per UE

    @property
    def n_tokens_max(self) -> int:
        """Fixed canvas length = n_ue_max * t_per_ue (= 32 by default)."""
        return self.n_ue_max * self.t_per_ue

    @property
    def d_per_ue(self) -> int:
        """Raw input feature dim per UE (per-UE feature packing)."""
        base = 2 * self.n_ant * self.d_max * 2 + 2 * self.d_max**2 * 2 + 1
        return base + self.d_max  # +rank_oh, no positional embedding

    @property
    def d_local_out(self) -> int:
        """Local encoder output dim per UE (before depth-to-space split)."""
        return self.t_per_ue * self.d_ue  # 128 = 2 * 64

    @property
    def d_local_hidden(self) -> int:
        return self.local_hidden or self.d_local_out

    @property
    def d_output_hidden(self) -> int:
        return self.output_hidden or self.d_local_out

    @property
    def n_per_ue_out(self) -> int:
        """Output dim per UE: d_max^2 (for dS) + 2*d_max^2 (for dT)."""
        return self.d_max**2 + self.d_max**2 * 2


# ── M1 model ────────────────────────────────────────────────────────────────


class PackedTokenPrecoder(nn.Module):
    """
    M1 variant with depth-to-space tokenization on a fixed token canvas.

    Forward flow:
      1. Per-UE feature extraction (per-UE feature packing)
      2. Local encoder: [B, n_ue, d_per_ue] → [B, n_ue, t_per_ue * d_ue]
      3. Depth-to-space: split each UE into t_per_ue tokens of d_ue dim
         and zero-pad to fixed canvas (n_tokens_max tokens)
      4. SNR FiLM per token (each UE's SNR broadcast to its t_per_ue tokens)
      5. Transformer encoder with key_padding_mask (ignores pad positions)
      6. Space-to-depth: concatenate t_per_ue tokens back to per-UE
      7. Predicted auxiliary updates
    """

    def __init__(
        self,
        cfg: PackedTokenConfig | None = None,
        mu_mode: str = "sigmoid",
        mu_min: float = 0.01,
        mu_max: float = 1.0,
    ) -> None:
        super().__init__()
        if cfg is None:
            cfg = PackedTokenConfig()
        self.cfg = cfg
        self.mu_mode = mu_mode
        self.mu_min = mu_min
        self.mu_max = mu_max

        # Local encoder maps each UE's raw features → t_per_ue × d_ue,
        # which is then reshaped via depth-to-space into t_per_ue tokens.
        if getattr(cfg, "local_depth", 2) == 1:
            self.local_encoder = nn.Sequential(
                nn.Linear(cfg.d_per_ue, cfg.d_local_out),
            )
        else:
            self.local_encoder = nn.Sequential(
                nn.Linear(cfg.d_per_ue, cfg.d_local_hidden),
                nn.GELU(),
                nn.Linear(cfg.d_local_hidden, cfg.d_local_out),
            )

        # SNR FiLM operates on token dim = d_ue (per token, not per UE).
        self.snr_film = SNRFiLM(cfg.d_ue)

        # Transformer encoder over fixed canvas (n_tokens_max = 32).
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_ue,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ffn,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)

        # Output head consumes the *concatenation* of t_per_ue tokens per UE.
        if getattr(cfg, "output_depth", 2) == 1:
            self.ue_output_head = nn.Sequential(
                nn.Linear(cfg.d_local_out, cfg.n_per_ue_out),
            )
        else:
            self.ue_output_head = nn.Sequential(
                nn.Linear(cfg.d_local_out, cfg.d_output_hidden),
                nn.GELU(),
                nn.Linear(cfg.d_output_hidden, cfg.n_per_ue_out),
            )

        # mu_head: global regularizer from mean-pool of valid tokens only.
        self.mu_head = nn.Sequential(
            nn.Linear(cfg.d_ue, cfg.d_ue // 2),
            nn.GELU(),
            nn.Linear(cfg.d_ue // 2, 1),
        )

        self._init_weights()

    def configure_tanh_gelu(self, enabled: bool = True) -> None:
        """Select MLsim's FP32 tanh-GELU reference body after checkpoint loading."""
        approximation = "tanh" if enabled else "none"
        self.gelu_approximation = approximation
        for module in self.modules():
            if isinstance(module, nn.GELU):
                module.approximate = approximation
            elif isinstance(module, GQATransformerEncoderLayer):
                module.gelu_approximation = approximation
            elif isinstance(module, nn.TransformerEncoderLayer):
                module.activation = nn.GELU(approximate=approximation)
                module.activation_relu_or_gelu = 0

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.ue_output_head[-1].weight.mul_(0.01)
            self.ue_output_head[-1].bias.zero_()
            self.mu_head[-1].weight.mul_(0.01)
            self.mu_head[-1].bias.zero_()
            self.snr_film.gamma_net[-1].weight.mul_(0.01)
            self.snr_film.gamma_net[-1].bias.fill_(1.0)
            self.snr_film.beta_net[-1].weight.mul_(0.01)
            self.snr_film.beta_net[-1].bias.zero_()

    # ── Feature extraction (packed-token inputs) ──────────────────────────

    def _extract_features(
        self,
        H_c: torch.Tensor,
        V_c: torch.Tensor,
        S0: torch.Tensor,
        T0: torch.Tensor,
        snr_per_ue: torch.Tensor,
        bcfg: BatchConfig,
    ) -> torch.Tensor:
        B, n_ant, d_max = H_c.shape[0], self.cfg.n_ant, self.cfg.d_max
        n_ue = bcfg.n_ue
        device = H_c.device

        H_ue, V_ue = pack_ue_blocks(H_c, V_c, bcfg, n_ant, d_max)

        H_flat = torch.cat([H_ue.real, H_ue.imag], dim=-1).reshape(B, n_ue, -1)
        V_flat = torch.cat([V_ue.real, V_ue.imag], dim=-1).reshape(B, n_ue, -1)

        S0p = S0[:, :, :d_max, :d_max]
        T0p = T0[:, :, :d_max, :d_max]
        S_flat = torch.cat(
            [S0p.real.reshape(B, n_ue, -1), S0p.imag.reshape(B, n_ue, -1)], dim=-1
        )
        T_flat = torch.cat(
            [T0p.real.reshape(B, n_ue, -1), T0p.imag.reshape(B, n_ue, -1)], dim=-1
        )
        snr_norm = (snr_per_ue / 30.0).unsqueeze(-1)

        rank_oh = get_rank_onehot(bcfg, d_max, device).unsqueeze(0).expand(B, -1, -1)

        return torch.cat([H_flat, V_flat, S_flat, T_flat, snr_norm, rank_oh], dim=-1)

    # ── Depth-to-space / space-to-depth ─────────────────────────────────────

    def _depth_to_space(
        self, ue_feats: torch.Tensor, snr_per_ue: torch.Tensor, bcfg: BatchConfig
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Convert per-UE features to fixed-canvas tokens via depth-to-space.

        Args:
            ue_feats: [B, n_ue, d_local_out] (d_local_out = t_per_ue * d_ue)
            snr_per_ue: [B, n_ue]
            bcfg: batch config

        Returns:
            tokens: [B, n_tokens_max, d_ue]   (zero-padded)
            snr_per_token: [B, n_tokens_max]  (each UE's SNR repeated t_per_ue times)
            key_padding_mask: [B, n_tokens_max] (True = pad / ignore in attention)
            n_active: int                     (number of non-pad tokens = n_ue * t_per_ue)
        """
        B = ue_feats.shape[0]
        n_ue = bcfg.n_ue
        t_per_ue = self.cfg.t_per_ue
        d_ue = self.cfg.d_ue
        n_tokens_max = self.cfg.n_tokens_max
        device = ue_feats.device

        # Depth-to-space:
        #   [B, n_ue, t_per_ue * d_ue]
        # → [B, n_ue, t_per_ue, d_ue]
        # → [B, n_ue * t_per_ue, d_ue]
        tokens = ue_feats.reshape(B, n_ue, t_per_ue, d_ue).reshape(
            B, n_ue * t_per_ue, d_ue
        )

        # Broadcast SNR per UE to t_per_ue tokens
        # [B, n_ue] → [B, n_ue, t_per_ue] → [B, n_ue * t_per_ue]
        snr_per_token = (
            snr_per_ue.unsqueeze(-1)
            .expand(-1, -1, t_per_ue)
            .reshape(B, n_ue * t_per_ue)
        )

        # Zero-pad to fixed canvas
        n_active = n_ue * t_per_ue
        n_pad = n_tokens_max - n_active
        if n_pad > 0:
            pad_tokens = torch.zeros(B, n_pad, d_ue, dtype=tokens.dtype, device=device)
            tokens = torch.cat([tokens, pad_tokens], dim=1)
            pad_snr = torch.zeros(B, n_pad, dtype=snr_per_token.dtype, device=device)
            snr_per_token = torch.cat([snr_per_token, pad_snr], dim=1)

        # Key-padding mask (True = ignore)
        mask = torch.zeros(B, n_tokens_max, dtype=torch.bool, device=device)
        if n_pad > 0:
            mask[:, n_active:] = True

        return tokens, snr_per_token, mask, n_active

    def _space_to_depth(
        self, tokens: torch.Tensor, n_active: int, n_ue: int
    ) -> torch.Tensor:
        """
        Inverse of depth-to-space: aggregate t_per_ue tokens back into one
        per-UE vector of dim t_per_ue * d_ue.

        Args:
            tokens: [B, n_tokens_max, d_ue]
            n_active: number of non-pad tokens = n_ue * t_per_ue
            n_ue: number of UEs

        Returns:
            [B, n_ue, t_per_ue * d_ue]
        """
        B = tokens.shape[0]
        t_per_ue = self.cfg.t_per_ue
        d_ue = self.cfg.d_ue

        valid = tokens[:, :n_active, :]  # [B, n_ue * t_per_ue, d_ue]
        return valid.reshape(B, n_ue, t_per_ue, d_ue).reshape(B, n_ue, t_per_ue * d_ue)

    # ── Output parsing (packed-token inputs) ──────────────────────────────

    def _parse_output(
        self, raw: torch.Tensor, B: int, n_ue: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_max = self.cfg.d_max
        n_s = d_max * d_max
        s_raw = raw[:, :, :n_s].reshape(B, n_ue, d_max, d_max)
        t_raw = raw[:, :, n_s:].reshape(B, n_ue, d_max, d_max, 2)

        # Hermitian S, vectorized (identical to the per-element loop below):
        #   real part = symmetric part of s_raw  → (s + sᵀ)/2
        #   imag part = antisymmetric part        → (s − sᵀ)/2  (0 on diagonal)
        # so S[i,j] = re + j·im for i<j and S[j,i] = re − j·im (conjugate).
        s_t = s_raw.transpose(-1, -2)
        sym = (s_raw + s_t) * 0.5
        asym = (s_raw - s_t) * 0.5
        S = torch.complex(sym, asym).to(torch.complex64)

        T = torch.complex(t_raw[..., 0], t_raw[..., 1]).to(torch.complex64)
        return S, T

    # ── Shared encoder ──────────────────────────────────────────────────────

    def _run_encoder(
        self, tokens: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        out = tokens
        for layer in self.encoder.layers:
            out = layer(out, src_mask=None, src_key_padding_mask=mask, is_causal=False)
        return out

    # ── Forward ─────────────────────────────────────────────────────────────

    def forward(
        self,
        H_c: torch.Tensor,
        V_c: torch.Tensor,
        snr_per_ue: torch.Tensor,
        S0: torch.Tensor,
        T0: torch.Tensor,
        bcfg: BatchConfig,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = H_c.shape[0]
        n_ue = bcfg.n_ue

        feats = self._extract_features(H_c, V_c, S0, T0, snr_per_ue, bcfg)
        ue_local = self.local_encoder(feats)

        tokens, snr_per_token, mask, n_active = self._depth_to_space(
            ue_local, snr_per_ue, bcfg
        )

        tokens = self.snr_film(tokens, snr_per_token)
        ctx = self._run_encoder(tokens, mask)

        per_ue_ctx = self._space_to_depth(ctx, n_active, n_ue)
        raw = self.ue_output_head(per_ue_ctx)
        dS, dT = self._parse_output(raw, B, n_ue)

        valid_mask = (~mask).float().unsqueeze(-1)
        global_pool = (ctx * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)
        mu_raw = self.mu_head(global_pool)
        if self.mu_mode == "sigmoid":
            mu_rel = torch.sigmoid(mu_raw) * self.mu_max + self.mu_min
        else:
            mu_rel = F.softplus(mu_raw) + 1e-6

        d_max = self.cfg.d_max
        S_out = S0[:, :, :d_max, :d_max] + dS
        T_out = T0[:, :, :d_max, :d_max] + dT
        return S_out, T_out, mu_rel


# ═══════════════════════════════════════════════════════════════════════════
# DropInput trim
# ═══════════════════════════════════════════════════════════════════════════

_BLOCK_SIZE_FACTOR = 2  # H_flat block size = _BLOCK_SIZE_FACTOR * n_ant * d_max

_NO_DROP_MODES = ("full", "concat", "")
_VALID_MODES = (
    "full",
    "concat",
    "drop_V",
    "drop_H",
    "sum_learn",
    "sum_ln",
    "conv_h",
)


def _validate_mode(mode: str) -> str:
    if mode not in _VALID_MODES:
        raise ValueError(
            f"Unknown input_mode '{mode}'. Expected one of: {_VALID_MODES}"
        )
    return mode


@dataclass
class PackedTokenConfigDropInput(PackedTokenConfig):
    """M1 config with configurable input feature composition.

    `input_mode` selects how the per-UE input vector is built from
    (H_flat, V_flat, S_flat, T_flat, snr, rank_oh). See module docstring.

    `conv_h` replaces the flattened 512-float H block with an antenna-structured
    extractor: a shared conv1x1 (Linear 2*d_max→h_conv_channels) over the 64
    antennas, then a pool (mean, or mean+max) over the antenna axis, giving an
    H embedding of width (1 or 2)*h_conv_channels. V is dropped. This shrinks the
    local-encoder input from 581 to ~69+2*c_h while the added conv is cheap.
    """

    input_mode: str = "full"
    # conv_h knobs (only used when input_mode == "conv_h").
    h_conv_channels: int = 8  # c_h: conv1x1 output channels (shared/antenna)
    h_pool: str = "meanmax"  # "meanmax" (2*c_h) or "mean" (c_h)

    def __post_init__(self) -> None:
        _validate_mode(self.input_mode)
        if self.h_pool not in ("meanmax", "mean"):
            raise ValueError(f"h_pool must be 'meanmax' or 'mean', got {self.h_pool}")

    def _h_emb_dim(self) -> int:
        return (2 if self.h_pool == "meanmax" else 1) * self.h_conv_channels

    @property
    def d_per_ue(self) -> int:
        base_full = super().d_per_ue  # 1093 with default dims
        block = _BLOCK_SIZE_FACTOR * self.n_ant * self.d_max  # 512 by default
        if self.input_mode in _NO_DROP_MODES:
            return base_full
        if self.input_mode == "conv_h":
            # drop BOTH H (512) and V (512) flat blocks, add the H embedding:
            #   [H_emb, S(32), T(32), snr(1), rank(d_max)]
            non_hv = base_full - 2 * block
            return non_hv + self._h_emb_dim()
        # drop_V / drop_H / sum_*: collapse one 2*n_ant*d_max block
        return base_full - block


class PackedTokenPrecoderDropInput(PackedTokenPrecoder):
    """M1 model with configurable input feature composition.

    Overrides `_extract_features` to drop / fuse the H or V blocks before
    they are concatenated into the per-UE feature vector. The downstream
    local encoder is automatically sized via `cfg.d_per_ue`, which the
    parent class already uses to construct `self.local_encoder`.
    """

    def __init__(
        self,
        cfg: PackedTokenConfigDropInput | None = None,
        mu_mode: str = "sigmoid",
        mu_min: float = 0.01,
        mu_max: float = 1.0,
    ) -> None:
        if cfg is None:
            cfg = PackedTokenConfigDropInput()
        super().__init__(cfg, mu_mode, mu_min, mu_max)

        mode = cfg.input_mode
        block = _BLOCK_SIZE_FACTOR * cfg.n_ant * cfg.d_max  # 512 by default

        # Learnable mixers for sum_learn and sum_ln (only built when needed).
        if mode == "sum_learn":
            # alpha, beta initialised so the sum is the average (preserves
            # variance similar to plain concat in the linear that follows).
            self.alpha_HV = nn.Parameter(torch.tensor(1.0))
            self.beta_HV = nn.Parameter(torch.tensor(1.0))
        elif mode == "sum_ln":
            self.ln_H = nn.LayerNorm(block)
            self.ln_V = nn.LayerNorm(block)
        elif mode == "conv_h":
            # conv1x1 over the antenna axis: shared Linear(2*d_max → c_h) applied
            # to each of the n_ant antennas (re/im stacked), then pooled.
            self.h_conv = nn.Linear(_BLOCK_SIZE_FACTOR * cfg.d_max, cfg.h_conv_channels)

    # ── Feature extraction (overridden) ──────────────────────────────────

    def _extract_features(
        self,
        H_c: torch.Tensor,
        V_c: torch.Tensor,
        S0: torch.Tensor,
        T0: torch.Tensor,
        snr_per_ue: torch.Tensor,
        bcfg: BatchConfig,
    ) -> torch.Tensor:
        """Same as parent, but with configurable H/V composition."""
        B = H_c.shape[0]
        n_ant = self.cfg.n_ant
        d_max = self.cfg.d_max
        n_ue = bcfg.n_ue
        device = H_c.device

        H_ue, V_ue = pack_ue_blocks(H_c, V_c, bcfg, n_ant, d_max)

        mode = self.cfg.input_mode
        if mode == "conv_h":
            # Antenna-structured H extractor (no dense 512-float flatten):
            #   H_ue [B,n_ue,n_ant,d_max] (complex) → stack re/im → [.., 2*d_max]
            #   conv1x1 shared over antennas: Linear(2*d_max → c_h) → [.., n_ant, c_h]
            #   pool over the n_ant axis (mean [+ max]) → [B, n_ue, (1|2)*c_h]
            H_ri = torch.cat([H_ue.real, H_ue.imag], dim=-1)  # [B,n_ue,n_ant,2*d_max]
            h = F.gelu(
                self.h_conv(H_ri),
                approximate=getattr(self, "gelu_approximation", "none"),
            )  # [B,n_ue,n_ant,c_h]
            mean_p = h.mean(dim=2)  # [B,n_ue,c_h]
            if self.cfg.h_pool == "meanmax":
                max_p = h.amax(dim=2)  # [B,n_ue,c_h]
                H_emb = torch.cat([mean_p, max_p], dim=-1)  # [B,n_ue,2*c_h]
            else:
                H_emb = mean_p
        else:
            H_flat = torch.cat([H_ue.real, H_ue.imag], dim=-1).reshape(B, n_ue, -1)
            V_flat = torch.cat([V_ue.real, V_ue.imag], dim=-1).reshape(B, n_ue, -1)

        S0p = S0[:, :, :d_max, :d_max]
        T0p = T0[:, :, :d_max, :d_max]
        S_flat = torch.cat(
            [S0p.real.reshape(B, n_ue, -1), S0p.imag.reshape(B, n_ue, -1)], dim=-1
        )
        T_flat = torch.cat(
            [T0p.real.reshape(B, n_ue, -1), T0p.imag.reshape(B, n_ue, -1)], dim=-1
        )
        snr_norm = (snr_per_ue / 30.0).unsqueeze(-1)

        rank_oh = get_rank_onehot(bcfg, d_max, device).unsqueeze(0).expand(B, -1, -1)

        if mode in _NO_DROP_MODES:
            blocks = [H_flat, V_flat]
        elif mode == "conv_h":
            blocks = [H_emb]
        elif mode == "drop_V":
            blocks = [H_flat]
        elif mode == "drop_H":
            blocks = [V_flat]
        elif mode == "sum_learn":
            mixed = self.alpha_HV * H_flat + self.beta_HV * V_flat
            blocks = [mixed]
        elif mode == "sum_ln":
            mixed = self.ln_H(H_flat) + self.ln_V(V_flat)
            blocks = [mixed]
        else:  # pragma: no cover — guarded by config validator
            raise ValueError(f"Unknown input_mode '{mode}'")

        return torch.cat(blocks + [S_flat, T_flat, snr_norm, rank_oh], dim=-1)


# ═══════════════════════════════════════════════════════════════════════════
# Grouped-query attention trim
# ═══════════════════════════════════════════════════════════════════════════

# ── Grouped-Query Attention ─────────────────────────────────────────────────


class GroupedQueryAttention(nn.Module):
    """Self-attention with n_heads Q-heads but only n_kv_heads K/V-heads.

    Each KV-head is shared by (n_heads // n_kv_heads) Q-heads via
    `repeat_interleave` along the head dimension before the attention matmul.

    Args:
        d_model      : token width
        n_heads      : number of Q-heads
        n_kv_heads   : number of K/V-heads (1 = MQA, n_heads = standard MHA)
        dropout      : attention dropout probability

    """

    def __init__(
        self, d_model: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            )
        if n_kv_heads < 1 or n_kv_heads > n_heads:
            raise ValueError(f"n_kv_heads ({n_kv_heads}) must be in [1, n_heads]")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, n_heads * self.d_head)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Args:
            x : (B, S, d_model)
            key_padding_mask : (B, S) bool, True = ignore (pad)
        Returns:
            (B, S, d_model)
        """
        B, S, _ = x.shape

        Q = self.q_proj(x).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).view(B, S, self.n_kv_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).view(B, S, self.n_kv_heads, self.d_head).transpose(1, 2)

        # Replicate K, V along the head dimension to match Q's n_heads.
        # This is mathematically the GQA "share K/V across groups" step.
        if self.n_rep > 1:
            K = K.repeat_interleave(self.n_rep, dim=1)
            V = V.repeat_interleave(self.n_rep, dim=1)

        # Build attention mask: PyTorch SDPA wants bool with True = ATTEND
        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, S), True = pad/ignore
            # Build a (B, 1, 1, S) mask of valid keys (True = attend)
            attn_mask = (
                (~key_padding_mask).view(B, 1, 1, S).expand(B, self.n_heads, S, S)
            )

        # Use SDPA (PyTorch 2.0+) when available for speed
        out = F.scaled_dot_product_attention(
            Q,
            K,
            V,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )

        out = out.transpose(1, 2).contiguous().view(B, S, self.d_model)
        return self.out_proj(out)


# ── Custom Transformer Encoder Layer using GQA ──────────────────────────────


class GQATransformerEncoderLayer(nn.Module):
    """Pre-LN Transformer encoder layer with GQA self-attention.

    Layout matches nn.TransformerEncoderLayer(norm_first=True, activation='gelu')
    so it is a drop-in replacement inside nn.TransformerEncoder.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = GroupedQueryAttention(
            d_model, n_heads, n_kv_heads, dropout=dropout
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)
        self.dropout_ffn_inner = nn.Dropout(dropout)

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = src
        x = x + self._sa_block(self.norm1(x), src_key_padding_mask)
        x = x + self._ff_block(self.norm2(x))
        return x

    def _sa_block(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        attn_out = self.self_attn(x, key_padding_mask=key_padding_mask)
        return self.dropout_attn(attn_out)

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear2(
            self.dropout_ffn_inner(
                F.gelu(
                    self.linear1(x),
                    approximate=getattr(self, "gelu_approximation", "none"),
                )
            )
        )
        return self.dropout_ffn(x)


# ── M1-GQA configuration and model ──────────────────────────────────────────


def _make_gqa_layers(cfg: PackedTokenConfig, n_kv_heads: int) -> nn.ModuleList:
    """Build a fresh stack of GQA encoder layers from a config."""
    return nn.ModuleList(
        [
            GQATransformerEncoderLayer(
                d_model=cfg.d_ue,
                n_heads=cfg.n_heads,
                n_kv_heads=n_kv_heads,
                dim_feedforward=cfg.d_ffn,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ]
    )


@dataclass
class PackedTokenConfigGQA(PackedTokenConfig):
    """M1 config with grouped-query attention.

    n_kv_heads == 0  → defaults to n_heads (standard MHA, drop-in replacement)
    n_kv_heads == 1  → Multi-Query Attention (MQA)
    1 < n_kv_heads < n_heads → Grouped-Query Attention (GQA)
    n_kv_heads == n_heads    → Standard MHA
    """

    n_kv_heads: int = 0


class PackedTokenPrecoderGQA(PackedTokenPrecoder):
    """M1 model with optional Grouped-Query / Multi-Query attention.

    Only the encoder stack is replaced; everything else (local_encoder,
    SNRFiLM, output head, mu_head, physics) inherits from M1 unchanged.
    """

    def __init__(
        self,
        cfg: PackedTokenConfigGQA | None = None,
        mu_mode: str = "sigmoid",
        mu_min: float = 0.01,
        mu_max: float = 1.0,
    ) -> None:
        if cfg is None:
            cfg = PackedTokenConfigGQA()
        super().__init__(cfg, mu_mode, mu_min, mu_max)

        n_kv = getattr(cfg, "n_kv_heads", 0) or cfg.n_heads  # 0 → MHA
        if n_kv != cfg.n_heads:
            self._build_gqa_encoder(cfg, n_kv)
        # If n_kv == n_heads we keep the standard nn.TransformerEncoder
        # initialised by the superclass (mathematically equivalent).

    def _build_gqa_encoder(self, cfg: PackedTokenConfig, n_kv_heads: int) -> None:
        """Replace self.encoder with a stack of GQATransformerEncoderLayer."""
        self.encoder = _GQATransformerEncoder(_make_gqa_layers(cfg, n_kv_heads))

        # Re-initialise the new weights with Xavier (parent's _init_weights
        # only saw the old encoder).
        for m in self.encoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class _GQATransformerEncoder(nn.Module):
    """Minimal stand-in for nn.TransformerEncoder that supports our layers."""

    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers

    def forward(
        self, src: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        out = src
        for layer in self.layers:
            out = layer(
                out,
                src_mask=None,
                src_key_padding_mask=src_key_padding_mask,
                is_causal=False,
            )
        return out


# ═══════════════════════════════════════════════════════════════════════════
# Low-rank local-encoder trim
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class PackedTokenConfigLowRank(PackedTokenConfig):
    """M1 config with optional low-rank local encoder.

    encoder_rank == 0  → full Linear (identical to M1)
    encoder_rank > 0   → low-rank factorization (U·V) of the first encoder
                          Linear, leaves second Linear and rest unchanged.
    """

    encoder_rank: int = 0


class PackedTokenPrecoderLowRank(PackedTokenPrecoder):
    """M1 model with optional low-rank local encoder.

    All other components (SNRFiLM, Transformer, output head, mu_head, physics)
    are inherited unchanged.
    """

    def __init__(
        self,
        cfg: PackedTokenConfigLowRank | None = None,
        mu_mode: str = "sigmoid",
        mu_min: float = 0.01,
        mu_max: float = 1.0,
    ) -> None:
        if cfg is None:
            cfg = PackedTokenConfigLowRank()
        super().__init__(cfg, mu_mode, mu_min, mu_max)

        r = getattr(cfg, "encoder_rank", 0)
        if r and r > 0:
            self._build_lowrank_local_encoder(cfg, r)

    def _build_lowrank_local_encoder(
        self, cfg: PackedTokenConfigLowRank, r: int
    ) -> None:
        """Replace local_encoder's first Linear with low-rank factorisation.

        Original: Linear(d_per_ue, d_local_out) → GELU → Linear(d_local_out, d_local_out)
        New     : Linear(d_per_ue, r, bias=False) → Linear(r, d_local_out)
                  → GELU → Linear(d_local_out, d_local_out)

        The two-Linear factorisation has rank r and approximates the original
        Linear(d_per_ue, d_local_out). No non-linearity between U and V to
        preserve the equivalence with a single rank-r Linear.
        """
        self.local_encoder = nn.Sequential(
            nn.Linear(cfg.d_per_ue, r, bias=False),  # U
            nn.Linear(r, cfg.d_local_out),  # V
            nn.GELU(),
            nn.Linear(cfg.d_local_out, cfg.d_local_out),
        )
        # Re-init the new layers (parent _init_weights ran on the
        # superclass's self.local_encoder which we've now replaced).
        for m in self.local_encoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


# ═══════════════════════════════════════════════════════════════════════════
# DropInput + GQA (what every shipped ckpt uses)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class PackedTokenConfigDropGQA(PackedTokenConfigDropInput, PackedTokenConfigGQA):
    """Config exposing both `input_mode` and `n_kv_heads`."""

    pass


class PackedTokenPrecoderDropGQA(
    PackedTokenPrecoderDropInput,
    PackedTokenPrecoderGQA,
):
    """Triple-stack model: M1 + Drop input + GQA attention."""

    def __init__(
        self,
        cfg: PackedTokenConfigDropGQA | None = None,
        mu_mode: str = "sigmoid",
        mu_min: float = 0.01,
        mu_max: float = 1.0,
    ) -> None:
        if cfg is None:
            cfg = PackedTokenConfigDropGQA()
        super().__init__(cfg, mu_mode, mu_min, mu_max)


# ═══════════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════════


def build_model(
    arch: str,
    ckpt_args: Mapping[str, int | float | str | list[int] | tuple[int, ...] | None],
    device: torch.device | str,
) -> tuple[PackedTokenPrecoder, PackedTokenConfig]:
    """Instantiate the right model class from saved training args.

    Returns (model, cfg).
    """

    if arch != "m1":
        raise ValueError(f"Unknown arch: {arch}")

    n_kv_heads = int(ckpt_args.get("n_kv_heads", 0) or 0)
    n_heads_eff = ckpt_args.get("n_heads", 4)
    input_mode = str(ckpt_args.get("input_mode", "full") or "full")
    t_per_ue = int(ckpt_args.get("t_per_ue", 2) or 2)
    encoder_rank = int(ckpt_args.get("encoder_rank", 0) or 0)
    enc_kw = (
        {"n_layers": int(ckpt_args["n_tx_layers"])}
        if ckpt_args.get("n_tx_layers") is not None
        else {}
    )
    depth_kw = dict(
        local_depth=int(ckpt_args.get("local_depth", 2) or 2),
        output_depth=int(ckpt_args.get("output_depth", 2) or 2),
    )
    use_gqa = n_kv_heads > 0 and n_kv_heads != n_heads_eff
    use_drop = input_mode not in ("full", "")

    common = dict(
        mu_mode=ckpt_args.get("mu_mode", "sigmoid"),
        mu_min=ckpt_args.get("mu_min", 0.01),
        mu_max=ckpt_args.get("mu_max", 1.0),
    )

    if use_drop:
        # DropGQA handles both MHA (n_kv_heads=0) and GQA (n_kv_heads>0) with a
        # dropped input; route every drop_* input here so MHA+drop reloads with
        # the same input width it was trained with (n_kv_heads=0 ⇒ MHA).
        cfg = PackedTokenConfigDropGQA(
            d_max=ckpt_args.get("d_max", 4),
            d_ue=ckpt_args.get("d_ue", 64),
            n_heads=n_heads_eff,
            d_ffn=ckpt_args.get("d_ffn", 128),
            local_hidden=ckpt_args.get("local_hidden"),
            output_hidden=ckpt_args.get("output_hidden"),
            n_kv_heads=n_kv_heads,
            input_mode=input_mode,
            t_per_ue=t_per_ue,
            h_conv_channels=int(ckpt_args.get("h_conv_channels", 8) or 8),
            h_pool=str(ckpt_args.get("h_pool", "meanmax") or "meanmax"),
            **depth_kw,
            **enc_kw,
        )
        model = PackedTokenPrecoderDropGQA(cfg, **common).to(device)
    elif use_gqa:
        cfg = PackedTokenConfigGQA(
            d_max=ckpt_args.get("d_max", 4),
            d_ue=ckpt_args.get("d_ue", 64),
            n_heads=n_heads_eff,
            d_ffn=ckpt_args.get("d_ffn", 128),
            local_hidden=ckpt_args.get("local_hidden"),
            output_hidden=ckpt_args.get("output_hidden"),
            n_kv_heads=n_kv_heads,
            t_per_ue=t_per_ue,
            **depth_kw,
            **enc_kw,
        )
        model = PackedTokenPrecoderGQA(cfg, **common).to(device)
    elif encoder_rank > 0:
        cfg = PackedTokenConfigLowRank(
            d_max=ckpt_args.get("d_max", 4),
            d_ue=ckpt_args.get("d_ue", 64),
            n_heads=n_heads_eff,
            d_ffn=ckpt_args.get("d_ffn", 128),
            local_hidden=ckpt_args.get("local_hidden"),
            output_hidden=ckpt_args.get("output_hidden"),
            encoder_rank=encoder_rank,
            t_per_ue=t_per_ue,
            **depth_kw,
            **enc_kw,
        )
        model = PackedTokenPrecoderLowRank(cfg, **common).to(device)
    else:
        cfg = PackedTokenConfig(
            d_max=ckpt_args.get("d_max", 4),
            d_ue=ckpt_args.get("d_ue", 64),
            n_heads=n_heads_eff,
            d_ffn=ckpt_args.get("d_ffn", 128),
            local_hidden=ckpt_args.get("local_hidden"),
            output_hidden=ckpt_args.get("output_hidden"),
            t_per_ue=t_per_ue,
            **depth_kw,
            **enc_kw,
        )
        model = PackedTokenPrecoder(cfg, **common).to(device)
    return model, cfg
