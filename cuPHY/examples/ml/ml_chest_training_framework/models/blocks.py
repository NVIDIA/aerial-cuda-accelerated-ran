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

"""U-Net building blocks: conv-GeGLU blocks, patch merging / splatting (with the
decoder skip fusions) and the encoder / decoder stages."""
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers import (SOFT_CLAMP_INIT, ApproxGELU, BlockDenseLocalMix, Conv2d, PowerNorm2d,
                           RepBlockDense, soft_clamp)
from models.swin import SwinModule


class ConvGeGLUBlock(nn.Module):
    """Attention-free residual block on NCHW maps:

        x + out_pw( soft_clamp( v * GELU(g) ) ),  [v | g] = pw( RepBlockDense_k( PN(x) ) )

    The block-dense frequency conv uses parallel branches ``[kf] + reparam_branches``
    (foldable to a single kf-tap block-dense conv). ``out_pw`` is zero-initialised so the
    block starts as the identity.
    """

    def __init__(self, dim: int, kf: int = 15, reparam_branches: Sequence[int] = (9, 1)) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        C = int(dim)
        self.norm = PowerNorm2d(C)
        self.dense = RepBlockDense(C, [int(kf)] + [int(k) for k in reparam_branches],
                                   block=16 if C % 16 == 0 else 8, fp32_accum=False)
        self.pw = nn.Conv2d(C, 2 * C, kernel_size=1, bias=True)
        self.act = ApproxGELU()
        self.beta = nn.Parameter(torch.full((C,), float(SOFT_CLAMP_INIT)))
        self._H = C
        self.out_pw = nn.Conv2d(C, C, kernel_size=1, bias=True)
        with torch.no_grad():
            self.out_pw.weight.zero_()
            self.out_pw.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        h = self.dense(self.norm(x)).clamp(-64.0, 64.0)
        h = self.pw(h).clamp(-64.0, 64.0)
        out = h[:, :self._H] * self.act(h[:, self._H:])
        beta = self.beta.abs().view(1, -1, 1, 1).float() + 1e-4
        out = soft_clamp(out.float().clamp(-64.0, 64.0), beta).to(out.dtype)
        out = self.out_pw(out).clamp(-64.0, 64.0)
        return (x + out).clamp(-64.0, 64.0)


class ConvGeGLUStack(nn.Module):
    """Stack of ConvGeGLUBlocks; drop-in replacement for a SwinModule (shift / mask ignored)."""

    def __init__(self, dim: int, layers: int = 1, kf: int = 15) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.blocks = nn.ModuleList([ConvGeGLUBlock(dim, kf=kf) for _ in range(int(layers))])

    def forward(self, x: torch.Tensor, shift: Optional[Tuple[int, int]] = None,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        for blk in self.blocks:
            x = blk(x)
        return x


class PatchMerging(nn.Module):
    """Space-to-depth along (freq, time) by (h_factor, w_factor) followed by a 1x1 conv."""

    def __init__(self, in_channels: int, out_channels: int, h_factor: int = 2, w_factor: int = 1) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.h_f, self.w_f = h_factor, w_factor
        self.linear = Conv2d(in_channels * h_factor * w_factor, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        B, C, H, W = x.shape
        pad_h = (self.h_f - H % self.h_f) % self.h_f
        pad_w = (self.w_f - W % self.w_f) % self.w_f
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            _, _, H, W = x.shape
        new_h, new_w = H // self.h_f, W // self.w_f
        x = x.view(B, C, new_h, self.h_f, new_w, self.w_f).permute(0, 1, 3, 5, 2, 4).contiguous()
        return self.linear(x.view(B, C * self.h_f * self.w_f, new_h, new_w))


# Decoder skip fusions (value of ``dec_feat_skip_mode``; one entry per decoder stage,
# ordered shallow -> deep). The names are kept from the original experiments:
#   geglu  : PN(concat) -> block-dense k-tap freq conv -> 1x1 GeGLU -> soft clamp -> 3x1 conv
#   coarse : PN(concat) -> space-to-depth(s2d) -> block-dense k-tap reduce (s2d*2C -> C)
#            -> gate -> block-dense expand (C -> s2d*C) -> depth-to-space(s2d)
#            gate = "geglu" (1x1 GeGLU + soft clamp) or "pw" (plain 1x1 conv)
SKIP_FUSIONS = {
    "concat_geglu_blockdense16_c3_k33_1tap": dict(kind="geglu", kernel=33, dilation=2, block=16),
    "concat_s2d4_bd16_rk33_geglu_coarse": dict(kind="coarse", gate="geglu", kernel=33, s2d=4,
                                               expand_kernel=3, expand_block=16),
    "concat_s2d4_bd16_k15_pwgate_bd32exp_coarse": dict(kind="coarse", gate="pw", kernel=15, s2d=4,
                                                       expand_kernel=3, expand_block=32),
}


class PatchSplatting(nn.Module):
    """1x1 conv + depth-to-space upsampling by (h_factor, w_factor); optionally fuses an
    encoder skip connection (``skip_mode``: None or a key of ``SKIP_FUSIONS``).

    The fusion receives concat(upsampled, skip) normalised by a PowerNorm2d.
    """

    def __init__(self, in_channels: int, out_channels: int, h_factor: int = 2, w_factor: int = 1,
                 skip_mode: Optional[str] = None, dense_groups: int = 4) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.h_f, self.w_f = h_factor, w_factor
        self.out_channels = out_channels
        self.linear = Conv2d(in_channels, out_channels * h_factor * w_factor, kernel_size=1)
        self.skip_mode = None
        if skip_mode is None:
            return
        if skip_mode not in SKIP_FUSIONS:
            raise ValueError(f"unknown decoder skip fusion {skip_mode!r}; supported: {list(SKIP_FUSIONS)}")
        spec = SKIP_FUSIONS[skip_mode]
        self.skip_mode = spec["kind"]
        C, C2 = int(out_channels), 2 * int(out_channels)
        self.skip_norm = PowerNorm2d(C2)
        if spec["kind"] == "geglu":
            self.skip_geglu_dw = nn.Sequential(
                BlockDenseLocalMix(C2, kernel=spec["kernel"], block=spec["block"], dilation=spec["dilation"]))
            g = dense_groups if (dense_groups > 1 and C % dense_groups == 0) else 1
            self.skip_post_conv = nn.Conv2d(C, C, kernel_size=(3, 1), padding=(1, 0), groups=g, bias=True)
            with torch.no_grad():  # identity init (per-group diagonal centre tap)
                self.skip_post_conv.weight.zero_()
                self.skip_post_conv.bias.zero_()
                for i in range(C):
                    self.skip_post_conv.weight[i, i % (C // g), 1, 0] = 1.0
            self.skip_geglu_v = Conv2d(C2, C, kernel_size=1)
            self.skip_geglu_g = Conv2d(C2, C, kernel_size=1)
            self.skip_act = ApproxGELU()
            self.soft_clamp_beta = nn.Parameter(torch.full((C,), float(SOFT_CLAMP_INIT)))
        else:
            self.cg_gate = spec["gate"]
            self.cg_s2d_factor = sf = spec["s2d"]
            # built RNG-neutrally (identity-initialised blocks; keeps the init of later modules)
            rng = torch.get_rng_state()
            self.cg_reduce = BlockDenseLocalMix(sf * C2, kernel=spec["kernel"], block=16, out_c=C, fp32_accum=True)
            if self.cg_gate == "pw":
                self.cg_pw = nn.Conv2d(C, C, kernel_size=1, bias=True)
                with torch.no_grad():
                    self.cg_pw.weight.zero_()
                    for c in range(C):
                        self.cg_pw.weight[c, c, 0, 0] = 1.0
                    self.cg_pw.bias.zero_()
            else:
                self.cg_geglu_pw = nn.Conv2d(C, 2 * C, kernel_size=1, bias=True)
                self.cg_geglu_act = ApproxGELU()
                self.cg_geglu_beta = nn.Parameter(torch.full((C,), float(SOFT_CLAMP_INIT)))
                with torch.no_grad():  # value path = identity, gate bias so that GELU(gate) ~= 1
                    self.cg_geglu_pw.weight.zero_()
                    for c in range(C):
                        self.cg_geglu_pw.weight[c, c, 0, 0] = 1.0
                    self.cg_geglu_pw.bias.zero_()
                    self.cg_geglu_pw.bias[C:].fill_(1.146)
            self.cg_expand = BlockDenseLocalMix(C, kernel=spec["expand_kernel"], block=spec["expand_block"],
                                                out_c=sf * C, fp32_accum=True)
            torch.set_rng_state(rng)

    def _fuse_geglu(self, fused: torch.Tensor) -> torch.Tensor:
        """Level-2 skip fusion: block-dense conv, 1x1 GeGLU, soft clamp, grouped conv."""
        fused = self.skip_geglu_dw(fused)
        h = self.skip_geglu_v(fused) * self.skip_act(self.skip_geglu_g(fused))
        beta = self.soft_clamp_beta.abs().view(1, -1, 1, 1).float() + 1e-4
        h = soft_clamp(h.float().clamp(-64.0, 64.0), beta).to(h.dtype)
        return self.skip_post_conv(h)

    def _fuse_coarse(self, fused: torch.Tensor) -> torch.Tensor:
        """Coarse skip fusion: space-to-depth, block-dense reduce / GeGLU / expand, depth-to-space."""
        f = self.cg_s2d_factor
        H0 = fused.shape[2]
        pad = (f - H0 % f) % f
        z = F.pad(fused, (0, 0, 0, pad), mode="replicate") if pad else fused
        B, C, H, W = z.shape                     # space-to-depth along frequency
        z = z.view(B, C, H // f, f, W).permute(0, 1, 3, 2, 4).reshape(B, C * f, H // f, W)
        z = z.clamp(-64.0, 64.0)
        z = self.cg_reduce(z).clamp(-64.0, 64.0)
        if self.cg_gate == "pw":
            z = self.cg_pw(z).clamp(-64.0, 64.0)
        else:
            v, g = self.cg_geglu_pw(z).chunk(2, dim=1)
            h = v * self.cg_geglu_act(g)
            b = self.cg_geglu_beta.abs().view(1, -1, 1, 1).float() + 1e-4
            z = (b * torch.tanh(h.float().clamp(-64.0, 64.0) / b)).to(h.dtype)
        z = self.cg_expand(z).clamp(-64.0, 64.0)
        B, Cf, H2, W = z.shape                   # depth-to-space along frequency
        z = z.view(B, Cf // f, f, 1, H2, W).permute(0, 1, 4, 2, 5, 3).reshape(B, Cf // f, H2 * f, W)
        return z[:, :, :H0, :].clamp(-64.0, 64.0)

    def forward(self, x: torch.Tensor, skip_connection: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        x = self.linear(x)
        B, _, H, W = x.shape
        x = x.view(B, self.out_channels, self.h_f, self.w_f, H, W).permute(0, 1, 4, 2, 5, 3).contiguous()
        x = x.reshape(B, self.out_channels, H * self.h_f, W * self.w_f)
        if skip_connection is None:
            return x
        h_skip, w_skip = skip_connection.shape[2], skip_connection.shape[3]
        if x.shape[2] != h_skip or x.shape[3] != w_skip:
            x = x[:, :, :h_skip, :w_skip]
        fused = self.skip_norm(torch.cat([x, skip_connection.to(dtype=x.dtype)], dim=1))
        return self._fuse_geglu(fused) if self.skip_mode == "geglu" else self._fuse_coarse(fused)


def _make_body(block_type: str, channels: int, swin_args: Optional[Dict[str, Any]],
               conv_kernel: int) -> nn.Module:
    """Stage body: a conv-GeGLU stack or a Swin module."""
    if block_type == "conv_geglu":
        return ConvGeGLUStack(channels, layers=1, kf=conv_kernel)
    if block_type == "swin":
        return SwinModule(in_channels=channels, **swin_args)
    raise ValueError(f"unknown block type {block_type!r}")


class EncoderStage(nn.Module):
    """Body block (Swin or conv-GeGLU) followed by PatchMerging (omitted at the bottleneck)."""

    def __init__(self, in_channels: int, block_type: str, swin_args: Optional[Dict[str, Any]], conv_kernel: int,
                 pool_out_channels: Optional[int] = None, h_factor: int = 2) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.swin = _make_body(block_type, in_channels, swin_args, conv_kernel)
        self.pool = PatchMerging(in_channels, pool_out_channels, h_factor=h_factor) \
            if pool_out_channels is not None else None

    def forward(self, x: torch.Tensor, shift: Tuple[int, int],
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass (see the class docstring)."""
        out = self.swin(x, shift=shift, attention_mask=attention_mask)
        return out, (self.pool(out) if self.pool is not None else None)


class DecoderStage(nn.Module):
    """PatchSplatting upsample + skip fusion followed by the body block."""

    def __init__(self, up_in_channels: int, out_channels: int, block_type: str, swin_args: Dict[str, Any],
                 conv_kernel: int, h_factor: int, skip_mode: str) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.up = PatchSplatting(up_in_channels, out_channels, h_factor=h_factor, skip_mode=skip_mode)
        self.swin = _make_body(block_type, out_channels, swin_args, conv_kernel)

    def forward(self, prev: torch.Tensor, skip: torch.Tensor, shift: Tuple[int, int],
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        return self.swin(self.up(prev, skip), shift=shift, attention_mask=attention_mask)
