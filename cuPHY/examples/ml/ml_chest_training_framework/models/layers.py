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

"""Basic layers shared by the channel-estimation network.

Numerics notes
--------------
* The network is trained with fp16 autocast. A few numerically sensitive ops
  (power-norm statistics, smooth clamps, the attention Q/K scale) run as fp32
  "islands" during training.
* ``set_fp16_islands(True)`` makes those islands run in the input dtype (fp16) in
  EVAL mode only, which matches an all-fp16 inference engine. ``train.py`` enables
  it so that validation reflects deployment numerics; training is unaffected.
"""
import math
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_FP16_ISLANDS = False

PN_MOMENTUM = 0.05        # running-statistics momentum of the power norms
SOFT_CLAMP_INIT = 6.0     # init of the learnable soft-clamp bounds beta * tanh(x / beta)
GEGLU_MAXCLAMP_INIT = 8.0  # init of the learnable smooth upper bound after GeGLU gates
RESID_CLAMP = 64.0        # fp16 overflow guard on residual streams


def set_fp16_islands(flag: bool) -> None:
    """Run the fp32 islands in the native (fp16) dtype at eval time."""
    global _FP16_ISLANDS
    _FP16_ISLANDS = bool(flag)


def fp16_islands() -> bool:
    """True when the fp32 islands run in fp16 at eval time."""
    return _FP16_ISLANDS


class Conv2d(nn.Conv2d):
    """Conv2d with replicate padding along frequency and a uniform(+-sqrt(3/out)) init."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: Union[int, Tuple[int, int]], stride: int = 1,
                 padding: Union[int, Tuple[int, int]] = 0, groups: int = 1, bias: bool = True) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                         groups=groups, bias=bias, padding_mode="replicate")
        lim = math.sqrt(12 / self.out_channels) / 2
        nn.init.uniform_(self.weight, -lim, lim)
        nn.init.zeros_(self.bias)


class Linear(nn.Linear):
    """Linear layer with a uniform(+-sqrt(3/out)) init and zero bias."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__(in_features, out_features, bias=bias)
        lim = math.sqrt(12 / self.out_features) / 2
        nn.init.uniform_(self.weight, -lim, lim)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class ApproxGELU(nn.Module):
    """Piecewise-polynomial GELU approximation (exact for |x| >= 2 up to the linear tail)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        y = torch.clamp(x, -2, 2)
        return x * (0.5 + y * (61.0 / 4.0 / 37.0 - 3.0 / 37.0 * torch.abs(y)))


def soft_clamp(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Two-sided soft clamp b * tanh(x / b)."""
    return b * torch.tanh(x / b)


def smooth_upper_clamp(x: torch.Tensor, b: torch.Tensor, log_tau: torch.Tensor) -> torch.Tensor:
    """Learnable smooth upper bound 0.5 * (x + b - sqrt((x - b)^2 + tau^2)), tau = softplus(log_tau)."""
    if _FP16_ISLANDS:
        bf = b.to(x.dtype)
        tau = (F.softplus(log_tau.float()) + 1e-4).to(x.dtype)
        return 0.5 * (x + bf - torch.sqrt((x - bf) ** 2 + tau * tau))
    xf = x.float()
    bf = b.float()
    tau = F.softplus(log_tau.float()) + 1e-4
    xf = 0.5 * (xf + bf - torch.sqrt((xf - bf) ** 2 + tau * tau))
    return xf.to(x.dtype)


class PowerNorm(nn.Module):
    """Per-channel normalisation by the running second moment (no mean subtraction) for
    channels-last tokens [..., C]. A frozen per-channel affine at inference (foldable)."""

    def __init__(self, dim: int, eps: float = 1e-3) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.dim = dim
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("running_sqmean", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("_pn_init", torch.zeros(1))  # unused; kept for checkpoint compatibility

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        lead = x.shape[:-1]
        if _FP16_ISLANDS and not self.training:
            xf = x.reshape(-1, self.dim)
            y = (xf * torch.rsqrt(self.running_sqmean.to(x.dtype) + self.eps)
                 * self.weight.to(x.dtype) + self.bias.to(x.dtype))
            return y.reshape(*lead, self.dim)
        xf = x.reshape(-1, self.dim).float()
        if self.training:
            sq = (xf * xf).mean(dim=0)
            with torch.no_grad():
                self.running_sqmean.mul_(1 - PN_MOMENTUM).add_(PN_MOMENTUM * sq.detach())
        else:
            sq = self.running_sqmean.float()
        y = xf * torch.rsqrt(sq + self.eps) * self.weight.float() + self.bias.float()
        return y.reshape(*lead, self.dim).to(x.dtype)


class PowerNorm2d(nn.Module):
    """PowerNorm for NCHW tensors followed by a learnable smooth two-sided saturation
    (smooth min at ``clamp_b``, smooth max at ``clamp_a``)."""

    def __init__(self, C: int, eps: float = 1e-3) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.C = int(C)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.C))
        self.bias = nn.Parameter(torch.zeros(self.C))
        self.register_buffer("running_sqmean", torch.ones(self.C))
        self.register_buffer("_pn_init", torch.zeros(1))  # unused; kept for checkpoint compatibility
        self.clamp_b = nn.Parameter(torch.tensor(64.0))
        self.clamp_a = nn.Parameter(torch.tensor(-64.0))
        self.clamp_tb = nn.Parameter(torch.tensor(1.0))
        self.clamp_ta = nn.Parameter(torch.tensor(1.0))

    def _saturate(self, v: torch.Tensor) -> torch.Tensor:
        """Learnable smooth saturation between clamp_a and clamp_b."""
        b = self.clamp_b; tb = F.softplus(self.clamp_tb) + 1e-4
        v = 0.5 * (v + b - torch.sqrt((v - b) ** 2 + tb * tb))
        a = self.clamp_a; ta = F.softplus(self.clamp_ta) + 1e-4
        return 0.5 * (v + a + torch.sqrt((v - a) ** 2 + ta * ta))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        C = self.C
        if _FP16_ISLANDS and not self.training:
            sq = self.running_sqmean.to(x.dtype)
            v = (x * torch.rsqrt(sq + self.eps).view(1, C, 1, 1)
                 * self.weight.to(x.dtype).view(1, C, 1, 1)
                 + self.bias.to(x.dtype).view(1, C, 1, 1))
            return self._saturate(v)
        xf = x.float()
        if self.training:
            sq = (xf * xf).mean(dim=(0, 2, 3))
            with torch.no_grad():
                self.running_sqmean.mul_(1 - PN_MOMENTUM).add_(PN_MOMENTUM * sq.detach())
        else:
            sq = self.running_sqmean.float()
        v = (xf * torch.rsqrt(sq + self.eps).view(1, C, 1, 1)
             * self.weight.float().view(1, C, 1, 1) + self.bias.float().view(1, C, 1, 1))
        return self._saturate(v).to(x.dtype)


class BlockDenseLocalMix(nn.Module):
    """Block-dense frequency convolution: a k-tap (k x 1) convolution whose channel mixing
    is block-diagonal (full ``block x block`` matrices inside each group of ``block``
    channels). Generalises a depthwise conv at a fraction of a dense conv's cost.

    weight: [k, groups, block, out_block]; init = identity on the centre tap.
    ``out_c`` != ``c`` gives a rectangular (expanding / reducing) block-dense map.
    ``fp32_accum`` runs the block matmul in fp32 (overflow-safe).
    """

    def __init__(self, c: int, kernel: int, block: int = 32, stride: int = 1, dilation: int = 1,
                 pad: Optional[int] = None, fp32_accum: bool = False, out_c: Optional[int] = None) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        assert c % block == 0, f"c={c} not divisible by block={block}"
        self.c = int(c); self.k = int(kernel); self.g = c // block
        self.block = int(block); self.stride = int(stride); self.dilation = int(dilation)
        self.out_c = int(c if out_c is None else out_c)
        assert self.out_c % self.g == 0, f"out_c={self.out_c} not divisible by groups={self.g}"
        self.out_block = self.out_c // self.g
        self.fp32_accum = bool(fp32_accum)
        self.pad = None if pad is None else int(pad)
        self.weight = nn.Parameter(torch.zeros(self.k, self.g, block, self.out_block))
        self.bias = nn.Parameter(torch.zeros(self.out_c))
        with torch.no_grad():
            kc = self.k // 2
            for i in range(min(block, self.out_block)):
                self.weight[kc, :, i, i] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        b, c, h, _ = x.shape
        p = (self.k // 2) * self.dilation if self.pad is None else self.pad
        if p > 0:
            x = F.pad(x, (0, 0, p, p), mode="replicate")
        q = F.unfold(x, kernel_size=(self.k, 1), dilation=(self.dilation, 1), stride=(self.stride, 1))
        M = q.shape[-1]
        q = q.reshape(b, c, self.k, M).reshape(b, self.g, self.block, self.k, M)
        q = q.permute(0, 4, 3, 1, 2)                           # [B, M, k, g, block]
        if self.fp32_accum:
            # autocast would run the einsum in fp16 despite the fp32 inputs
            with torch.autocast(device_type=q.device.type, enabled=False):
                y = torch.einsum("bmtgc,tgcn->bmgn", q.float(), self.weight.float())
                y = y.reshape(b, M, self.out_c) + self.bias.float()
            y = y.to(q.dtype)
        else:
            y = torch.einsum("bmtgc,tgcn->bmgn", q, self.weight.to(q.dtype))
            y = y.reshape(b, M, self.out_c) + self.bias.to(q.dtype)
        Wd = x.shape[3]
        return y.reshape(b, M // Wd, Wd, self.out_c).permute(0, 3, 1, 2)


class RepBlockDense(nn.Module):
    """Re-parameterisable block-dense conv: parallel BlockDenseLocalMix branches with
    kernels ``branch_kernels`` are summed. Being linear, they are equivalent to ONE
    BlockDenseLocalMix with the largest kernel (centre-aligned sum of the weights), so
    deployment costs a single conv. Init: largest branch = identity, others zero."""

    def __init__(self, c: int, branch_kernels: Sequence[int], block: int = 16, dilation: int = 1,
                 out_c: Optional[int] = None, fp32_accum: bool = True) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.ks = sorted(set(int(k) for k in branch_kernels), reverse=True)
        assert all(k % 2 == 1 for k in self.ks), f"odd kernels required, got {self.ks}"
        self.branches = nn.ModuleList([
            BlockDenseLocalMix(c, kernel=k, block=block, dilation=dilation, stride=1,
                               out_c=out_c, fp32_accum=fp32_accum)
            for k in self.ks])
        with torch.no_grad():
            for br in self.branches[1:]:
                br.weight.zero_(); br.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        out = self.branches[0](x)
        for br in self.branches[1:]:
            out = out + br(x)
        return out

    @torch.no_grad()
    def fold(self) -> BlockDenseLocalMix:
        """Return the single equivalent BlockDenseLocalMix (for deployment)."""
        big = self.branches[0]
        fused = BlockDenseLocalMix(big.c, big.k, block=big.block, dilation=big.dilation,
                                   out_c=big.out_c, fp32_accum=big.fp32_accum).to(big.weight)
        fused.weight.zero_(); fused.bias.zero_()
        for br in self.branches:
            off = (big.k - br.k) // 2
            fused.weight[off:off + br.k] += br.weight
            fused.bias += br.bias
        return fused
