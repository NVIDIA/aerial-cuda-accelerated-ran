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

"""Shifted-window attention (Swin) block along the frequency axis.

Attention scores are q.k scaled by a learned per-head query scale plus a relative
position bias, normalised with an approximate exponential that is bit-exact with an
fp16 inference kernel (``exp_approx_fp16``; no row-max subtraction). Training
back-propagates through the exact softmax (straight-through estimator).
"""
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models import layers
from models.layers import RESID_CLAMP, GEGLU_MAXCLAMP_INIT, ApproxGELU, Linear, PowerNorm, smooth_upper_clamp

# constants of the fp16 approximate exponential (bit-exact with the inference kernel)
EXP_APPROX_CLAMP_LO = 1.03125
EXP_APPROX_CLAMP_HI = 1.5693359375
EXP_APPROX_SHIFT_BITS = 5
EXP_APPROX_DENOM_EPS = 6.2e-05
EXP_APPROX_INPUT_SCALE_HALF = 0.044921875
EXP_APPROX_OFFSET_HALF = 1.30078125


def get_window_padding(stride: int, padding: int, shift: int, length: int) -> Tuple[int, int, int]:
    """Padding before / after a sequence of `length` so that whole windows cover it."""
    pad_before = padding + shift
    padded_min_length = padding + shift + length + padding
    num_windows = -(-(padded_min_length - 2 * padding) // stride)
    padded_length = num_windows * stride + 2 * padding
    pad_after = padded_length - length - pad_before
    return pad_before, pad_after, num_windows


def exp_approx_fp16(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact fp16 approximation of exp() used by the inference kernel (no row max)."""
    input_dtype = x.dtype
    x_half = x.to(dtype=torch.float16)
    mapped = (x_half.float() * EXP_APPROX_INPUT_SCALE_HALF + EXP_APPROX_OFFSET_HALF).half()
    mapped = mapped.clamp(EXP_APPROX_CLAMP_LO, EXP_APPROX_CLAMP_HI)
    bits = mapped.contiguous().view(torch.int16).to(torch.int32)
    out_bits = ((bits - 0x3C00) << EXP_APPROX_SHIFT_BITS).to(torch.int16)
    return out_bits.view(torch.float16).to(dtype=input_dtype)


class ApproxSoftmax(nn.Module):
    """Normalised approximate exp. Eval: pure approximation. Train: forward value of the
    approximation with the gradient of the exact (masked) softmax."""

    def __init__(self, denom_epsilon: float = EXP_APPROX_DENOM_EPS) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.denom_epsilon = float(denom_epsilon)

    def forward(self, scores: torch.Tensor, valid_keys: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        weights = exp_approx_fp16(scores)
        if valid_keys is not None:
            weights = weights * valid_keys.to(dtype=weights.dtype)
        approx = weights / weights.sum(dim=-1, keepdim=True).clamp_min(self.denom_epsilon)
        if not self.training:
            return approx
        exact_scores = scores.float()
        if valid_keys is not None:
            exact_scores = exact_scores.masked_fill(~valid_keys, float("-inf"))
        # NaN-safe softmax (rows whose keys are all masked)
        row_max = exact_scores.amax(dim=-1, keepdim=True)
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        exact_weights = torch.nan_to_num(torch.exp(exact_scores - row_max))
        exact = (exact_weights / exact_weights.sum(dim=-1, keepdim=True).clamp_min(self.denom_epsilon)
                 ).to(dtype=scores.dtype)
        return exact + (approx - exact).detach()


class WindowAttention(nn.Module):
    """Multi-head attention inside non-overlapping (h, w) windows of a channels-last
    [B, H, W, C] map, with an optional cyclic-free shift (windows are padded with
    ``pad_mode`` rather than rolled)."""

    def __init__(self, dim: int, heads: int, head_dim: int, window_size: Tuple[int, int],
                 padding: Tuple[int, int] = (0, 0), pad_mode: str = "replicate") -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.inner_dim = head_dim * heads
        self.heads = heads
        self.stride_h, self.stride_w = window_size
        self.padding_h, self.padding_w = padding
        self.window_size_h = self.stride_h + 2 * self.padding_h
        self.window_size_w = self.stride_w + 2 * self.padding_w
        self.pad_mode = pad_mode

        self.to_qkv = Linear(dim, self.inner_dim * 3, bias=False)
        idx = torch.tensor(np.array([[x, y] for x in range(self.window_size_h) for y in range(self.window_size_w)]))
        rel = idx[None, :, :] - idx[:, None, :]
        rel[:, :, 0] += self.window_size_h - 1
        rel[:, :, 1] += self.window_size_w - 1
        self.register_buffer("relative_indices", rel, persistent=False)
        self.pos_embedding = nn.Parameter(torch.randn(heads, 2 * self.window_size_h - 1, 2 * self.window_size_w - 1))
        self.to_out = Linear(self.inner_dim, dim)
        self.query_scale = nn.Parameter(torch.full((heads,), 1.0, dtype=torch.float32))
        self.smax = ApproxSoftmax()

    def forward(self, x: torch.Tensor, shift: Tuple[int, int],
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, H, W, C]; attention_mask: optional [B, 1, H, W] (1 = valid key)."""
        batch_size, height, width = x.shape[0], int(x.shape[1]), int(x.shape[2])
        feature_dim = self.inner_dim // self.heads
        shift_h, shift_w = int(shift[0]), int(shift[1])
        pad_top, pad_bottom, nwh = get_window_padding(self.stride_h, self.padding_h, shift_h, height)
        pad_left, pad_right, nww = get_window_padding(self.stride_w, self.padding_w, shift_w, width)
        padded_x = F.pad(x, [0, 0, pad_left, pad_right, pad_top, pad_bottom], mode=self.pad_mode)
        padded_h, padded_w = int(padded_x.shape[1]), int(padded_x.shape[2])
        wh, ww = self.window_size_h, self.window_size_w

        valid_keys = None
        if attention_mask is not None:
            # unfold the key-validity mask onto the same window grid as the keys
            padded_mask = F.pad(attention_mask.to(device=x.device, dtype=x.dtype),
                                [pad_left, pad_right, pad_top, pad_bottom], mode="replicate")
            valid_keys = (padded_mask.unfold(2, wh, self.stride_h).unfold(3, ww, self.stride_w)
                          .reshape(batch_size, 1, nwh, nww, 1, wh * ww) > 0.5)

        def to_windows(t: torch.Tensor) -> torch.Tensor:  # -> [B, heads, nwh, nww, feature_dim, wh*ww]
            """Reshape [B, heads*dim, H, W] into windows [B, heads, nwh, nww, dim, wh*ww]."""
            return (t.view(batch_size, self.heads, feature_dim, padded_h, padded_w)
                    .unfold(dimension=3, size=wh, step=self.stride_h)
                    .unfold(dimension=4, size=ww, step=self.stride_w)
                    .permute(0, 1, 3, 4, 2, 5, 6)
                    .reshape(batch_size, self.heads, nwh, nww, feature_dim, wh * ww))

        q, k, v = self.to_qkv(padded_x).permute(0, 3, 1, 2).chunk(3, dim=1)
        k, v, q = to_windows(k), to_windows(v), to_windows(q)
        qs = self.query_scale.to(dtype=q.dtype).view(1, self.heads, 1, 1, 1, 1)
        dots = torch.matmul((q * qs).transpose(-2, -1), k)

        embed = self.pos_embedding[..., self.relative_indices[:, :, 0], self.relative_indices[:, :, 1]]
        # shift the largest positive bias to 0 (cancels in the normalisation) so the
        # approximate exp stays in its calibrated input range
        if layers.fp16_islands() and not self.training:
            embed = (embed - embed.amax(dim=(-2, -1), keepdim=True).clamp_min(0.0)).to(dots.dtype)
        else:
            ef = embed.float()
            embed = (ef - ef.amax(dim=(-2, -1), keepdim=True).clamp_min(0.0)).to(dots.dtype)
        dots = dots + embed[None, :, None, None, ...]
        attn = self.smax(dots, valid_keys=valid_keys)
        out = torch.matmul(attn, v.transpose(-2, -1))
        out = out.view(batch_size, self.heads, nwh, nww, wh, ww, feature_dim)
        out = out.permute(0, 2, 4, 3, 5, 1, 6).reshape(
            batch_size, nwh * self.stride_h, nww * self.stride_w, self.heads * feature_dim)
        out = out[:, shift_h:shift_h + height, shift_w:shift_w + width]
        return self.to_out(out)


class FeedForward(nn.Module):
    """Linear -> GELU -> Linear (parameters under ``net.0`` / ``net.2``)."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.net = nn.Sequential(Linear(dim, hidden_dim), ApproxGELU(), Linear(hidden_dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        return self.net(x)


class GeGLUFeedForward(nn.Module):
    """value * GELU(gate) -> learnable smooth upper bound -> Linear, with fp16 overflow guards."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.value_proj = Linear(dim, hidden_dim)
        self.gate_proj = Linear(dim, hidden_dim)
        self.act = ApproxGELU()
        self.fc2 = Linear(hidden_dim, dim)
        self.gmc_b = nn.Parameter(torch.full((hidden_dim,), float(GEGLU_MAXCLAMP_INIT)))
        self.gmc_log_tau = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        v = self.value_proj(x).clamp(-64.0, 64.0)
        g = self.gate_proj(x).clamp(-64.0, 64.0)
        h = (v * self.act(g)).clamp(-64.0, 64.0)
        h = smooth_upper_clamp(h, self.gmc_b, self.gmc_log_tau)
        return self.fc2(h.clamp(-64.0, 64.0))


class SwinBlock(nn.Module):
    """x + Attn(PN(x)) -> guard -> x + FFN(PN(x)) -> guard, channels-last.

    The guard is a learnable smooth two-sided clamp of the residual stream (fp16 safety).
    ``ffn``: "mlp" (Linear-GELU-Linear) or "geglu".
    """

    def __init__(self, dim: int, heads: int, head_dim: int, mlp_dim: int, window_size: Tuple[int, int],
                 padding: Tuple[int, int] = (0, 0), pad_mode: str = "replicate", ffn: str = "mlp") -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.clamp_a = nn.Parameter(torch.tensor(-float(RESID_CLAMP), dtype=torch.float32))
        self.clamp_gap = nn.Parameter(torch.tensor(2.0 * float(RESID_CLAMP), dtype=torch.float32))
        self.clamp_ta = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.clamp_tb = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.window_norm = PowerNorm(dim)
        self.window_attention = WindowAttention(dim, heads, head_dim, window_size, padding, pad_mode)
        self.ff_norm = PowerNorm(dim)
        if ffn == "geglu":
            self.feed_forward = GeGLUFeedForward(dim, mlp_dim)
        elif ffn == "mlp":
            self.feed_forward = FeedForward(dim, mlp_dim)
        else:
            raise ValueError(f"unknown ffn {ffn!r}")

    def _guard(self, x: torch.Tensor) -> torch.Tensor:
        """Learnable smooth two-sided clamp of the residual stream (fp16 guard)."""
        if layers.fp16_islands() and not self.training:
            a = self.clamp_a.to(x.dtype)
            b = a + F.softplus(self.clamp_gap).to(x.dtype)
            ta = F.softplus(self.clamp_ta).to(x.dtype) + 1e-4
            tb = F.softplus(self.clamp_tb).to(x.dtype) + 1e-4
            xf = 0.5 * (x + b - torch.sqrt((x - b) ** 2 + tb * tb))
            return 0.5 * (xf + a + torch.sqrt((xf - a) ** 2 + ta * ta))
        xf = x.float()
        a = self.clamp_a
        b = a + F.softplus(self.clamp_gap)
        ta = F.softplus(self.clamp_ta) + 1e-4
        tb = F.softplus(self.clamp_tb) + 1e-4
        xf = 0.5 * (xf + b - torch.sqrt((xf - b) ** 2 + tb * tb))
        xf = 0.5 * (xf + a + torch.sqrt((xf - a) ** 2 + ta * ta))
        return xf.to(x.dtype)

    def forward(self, x: torch.Tensor, shift: Tuple[int, int],
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        x = self._guard(self.window_attention(self.window_norm(x), shift, attention_mask=attention_mask) + x)
        return self._guard(self.feed_forward(self.ff_norm(x)) + x)


class SwinModule(nn.Module):
    """One SwinBlock on an NCHW map (permuted to channels-last internally)."""

    def __init__(self, in_channels: int, num_heads: int, head_dim: int, window_size: Tuple[int, int],
                 mlp_expansion: float = 2, padding: Tuple[int, int] = (0, 0), pad_mode: str = "replicate",
                 ffn: str = "mlp") -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.block = SwinBlock(dim=in_channels, heads=num_heads, head_dim=head_dim,
                               mlp_dim=int(round(in_channels * float(mlp_expansion))),
                               window_size=window_size, padding=padding, pad_mode=pad_mode, ffn=ffn)

    def forward(self, x: torch.Tensor, shift: Tuple[int, int] = (0, 0),
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        x = self.block(x.permute(0, 2, 3, 1), shift, attention_mask=attention_mask)
        return x.permute(0, 3, 1, 2)
