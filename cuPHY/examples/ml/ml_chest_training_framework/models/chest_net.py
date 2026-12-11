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

"""PUSCH DMRS channel estimator: a frequency U-Net with Swin / conv-GeGLU stages.

Data flow for one DMRS symbol (``single_symbol``; T = 1) with R = 4 Rx antennas:

    x [B, 2R, F, 1]   (R real channels, then R imaginary channels; F DMRS sub-carriers)
      -> pad F to a multiple of the total frequency down-sampling (replicate)
      -> DespreadEmbedding: even/odd sub-carrier split (F/2), de-spreading block, body
      -> 3 encoder stages (body + PatchMerging) -> bottleneck -> 3 decoder stages
         (PatchSplatting + skip fusion + body); attention can ignore keys outside the
         allocated band (``use_allocation_attention_mask``)
      -> embedding skip -> SplitHead (fuses the de-spread F/2 features, un-splits to F)
    y [B, 2R, F, 1]   channel estimate on the DMRS sub-carriers

``forward(..., raw_input=True)`` accepts the complex LS estimate [B, F, P, R, T], applies
the same normalisation as the training transform, and returns the estimate on the full
sub-carrier grid [B, R, P, 2F, T] (cubic interpolation of the in-between sub-carriers).
"""
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import DecoderStage, EncoderStage, PatchSplatting
from models.layers import (GEGLU_MAXCLAMP_INIT, ApproxGELU, BlockDenseLocalMix, Conv2d, PowerNorm2d)


def _s2d_freq(x: torch.Tensor, group: int) -> torch.Tensor:
    """Space-to-depth along frequency: [B, C, H, W] -> [B, C*group, H/group, W]."""
    b, c, h, w = x.shape
    pad_h = (group - h % group) % group
    if pad_h > 0:
        x = F.pad(x, (0, 0, 0, pad_h), mode="replicate")
    hp = x.shape[2]
    x = x.view(b, c, hp // group, group, w).permute(0, 1, 3, 2, 4).contiguous()
    return x.view(b, c * group, hp // group, w)


def _hard_swish(x: torch.Tensor) -> torch.Tensor:
    """Hard-swish activation x * clamp((x + 3) / 6, 0, 1)."""
    return x * torch.clamp((x + 3.0) / 6.0, 0.0, 1.0)


class DespreadEmbedding(nn.Module):
    """Even/odd sub-carrier split followed by a de-spreading block and the body projection.

    The 2x space-to-depth packs adjacent DMRS sub-carriers into channels; with FD-OCC (CDM)
    the pair carries (h1 + h2, h1 - h2), with FDM two samples of one channel, so the
    de-spreading conv can learn both cases.

        d = x2 + hswish(pw(conv3(PN(x2))))            [B, 2C_in, F/2]   (exposed to the head)
        y = hswish(pw(BlockDense(d)))                  [B, C_out, F/2]
    All convs are identity-initialised.
    """

    def __init__(self, in_ch: int, out_ch: int, despread_kernel: int = 3, body_kernel: int = 3) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        c1 = in_ch * 2
        self._gelu = ApproxGELU()  # unused (kept for module parity with released checkpoints)
        self.v4_dn = PowerNorm2d(c1)
        self.v4_dconv1 = nn.Conv2d(c1, c1, (despread_kernel, 1), padding=(despread_kernel // 2, 0), bias=True)
        self.v4_dpw = nn.Conv2d(c1, c1, 1, bias=True)
        self.v4_body_bd = BlockDenseLocalMix(c1, kernel=body_kernel, block=16 if c1 % 16 == 0 else c1,
                                             fp32_accum=True, out_c=out_ch)
        self.v4_body_pw = nn.Conv2d(out_ch, out_ch, 1, bias=True)
        with torch.no_grad():
            for conv in (self.v4_dconv1, self.v4_dpw, self.v4_body_pw):
                conv.weight.zero_(); conv.bias.zero_()
                kc = conv.kernel_size[0] // 2
                for i in range(conv.out_channels):
                    conv.weight[i, i, kc, 0] = 1.0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass (see the class docstring)."""
        h = _s2d_freq(x, 2)
        d = self.v4_dconv1(self.v4_dn(h)).clamp(-64.0, 64.0)
        d = self.v4_dpw(d).clamp(-64.0, 64.0)
        d = (h + _hard_swish(d)).clamp(-64.0, 64.0)
        b = self.v4_body_bd(d).clamp(-64.0, 64.0)
        b = self.v4_body_pw(b).clamp(-64.0, 64.0)
        b = _hard_swish(b).clamp(-64.0, 64.0)
        return b.clamp(-64.0, 64.0), d


class Embedding(nn.Module):
    """Input embedding: wraps DespreadEmbedding (even/odd split, de-spreading, projection)."""
    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.proj = DespreadEmbedding(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        return self.proj(x)


class ChannelNorm2d(nn.Module):
    """Wrapper kept for checkpoint key compatibility (``<name>._pw.*``)."""

    def __init__(self, num_channels: int) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self._pw = PowerNorm2d(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        return self._pw(x)


class EmbeddingSkip(nn.Module):
    """GELU(Norm(decoder + scale * embedding)); ``scale`` is zero-initialised (ReZero)."""

    def __init__(self, channels: int) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.direct_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.direct_norm = ChannelNorm2d(channels)
        self.direct_act = nn.GELU()

    def forward(self, prev_feat: torch.Tensor, curr_feat: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        if prev_feat.shape[2:] != curr_feat.shape[2:]:
            prev_feat = F.interpolate(prev_feat, size=curr_feat.shape[2:], mode="bilinear", align_corners=False)
        prev_feat = prev_feat.to(dtype=curr_feat.dtype)
        return self.direct_act(self.direct_norm(curr_feat + self.direct_scale * prev_feat))


class SplitHead(nn.Module):
    """Output head operating in the even/odd split space (F/2):

        concat[ despread skip (F/2), PW(decoder feature) ] -> conv5 GeGLU -> PatchSplatting x2 -> F
    """

    def __init__(self, feat_ch: int, split_ch: int = 16, out_ch: int = 8, kf: int = 5) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        rng = torch.get_rng_state()   # RNG-neutral construction (keeps the init of later modules)
        self.head_2x = Conv2d(feat_ch, split_ch, kernel_size=(1, 1))
        torch.set_rng_state(rng)
        self._gelu = ApproxGELU()
        self.fuse_v = Conv2d(2 * split_ch, split_ch, kernel_size=(kf, 1), padding=(kf // 2, 0))
        self.fuse_g = Conv2d(2 * split_ch, split_ch, kernel_size=(kf, 1), padding=(kf // 2, 0))
        self.up = PatchSplatting(split_ch, out_ch)

    def forward(self, feature: torch.Tensor, despread: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        h = self.head_2x(feature)
        if despread.shape[2:] != h.shape[2:]:
            despread = F.interpolate(despread.float(), size=h.shape[2:], mode="bilinear",
                                     align_corners=False).to(h.dtype)
        h = torch.cat([despread, h], dim=1)
        h = self.fuse_v(h) * self._gelu(self.fuse_g(h))
        return self.up(h)


class _SeparableFreqFuse(nn.Module):
    """Depthwise frequency conv followed by a 1x1 GeGLU (value * GELU(gate))."""
    def __init__(self, in_ch: int, out_ch: int, kernel_f: int) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.dw = Conv2d(in_ch, in_ch, kernel_size=(kernel_f, 1), padding=(kernel_f // 2, 0), groups=in_ch)
        self.pw_v = Conv2d(in_ch, out_ch, kernel_size=1)
        self.pw_g = Conv2d(in_ch, out_ch, kernel_size=1)


class _UnusedLegacyHead(nn.Module):
    """Output head of the original implementation that the forward pass never used. It is
    NOT part of the model; it is only instantiated and discarded by ``_consume_legacy_rng``
    to reproduce the original random-number consumption (``legacy_rng_compat``)."""

    def __init__(self, in_ch: int = 32, hidden: int = 64, out_ch: int = 8, kernel_f: int = 5) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.expand = _SeparableFreqFuse(in_ch, hidden, kernel_f)
        self.hidden_norm = ChannelNorm2d(hidden)
        self.gmc_b = nn.Parameter(torch.full((hidden,), float(GEGLU_MAXCLAMP_INIT)))
        self.gmc_log_tau = nn.Parameter(torch.zeros(hidden))
        self.upsample = PatchSplatting(hidden, out_ch, h_factor=2)
        for m in self.modules():
            if isinstance(m, Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")


class ChestEstimator(nn.Module):
    """See the module docstring. Constructor arguments mirror ``configs.model.ModelConfig``."""

    def __init__(
            self,
            num_signals: int = 4,
            embed_in_channels: int = 2,
            enc_channel_pattern: Sequence[int] = (32, 64, 128),
            dec_channel_pattern: Sequence[int] = (32, 64, 128),
            enc_block_type_pattern: Sequence[str] = ("swin", "conv_geglu", "swin"),
            dec_block_type_pattern: Sequence[str] = ("swin", "conv_geglu", "swin"),
            enc_num_heads_pattern: Sequence[int] = (2, 2, 6),
            dec_num_heads_pattern: Sequence[int] = (2, 2, 6),
            enc_head_dim_pattern: Sequence[int] = (16, 16, 16),
            dec_head_dim_pattern: Sequence[int] = (16, 16, 16),
            enc_window_h_pattern: Sequence[int] = (16, 16, 16),
            dec_window_h_pattern: Sequence[int] = (32, 32, 16),
            enc_ffn_pattern: Sequence[str] = ("mlp", "mlp", "mlp"),
            dec_ffn_pattern: Sequence[str] = ("mlp", "mlp", "geglu"),
            mlp_expansion: float = 2,
            stage_downsample_factors: Sequence[int] = (4, 4, 2),
            conv_geglu_kernel: int = 25,
            bottleneck_conv_geglu_kernel: int = 19,
            dec_feat_skip_mode: Sequence[str] = ("concat_s2d4_bd16_k15_pwgate_bd32exp_coarse",
                                                 "concat_s2d4_bd16_rk33_geglu_coarse",
                                                 "concat_geglu_blockdense16_c3_k33_1tap"),
            embed_freq_factor: int = 2,
            pad_mode: str = "replicate",
            use_allocation_attention_mask: bool = True,
            single_symbol: bool = True,
            legacy_rng_compat: bool = True,
    ) -> None:
        """Per-stage patterns have one entry per U-Net level. Ordering (kept from the
        original configuration format):

        * level order, shallow -> deep: all ``enc_*`` patterns, ``stage_downsample_factors``,
          ``dec_channel_pattern``, ``dec_num_heads_pattern``, ``dec_feat_skip_mode``
        * decoder execution order, deep -> shallow: ``dec_block_type_pattern``,
          ``dec_head_dim_pattern``, ``dec_window_h_pattern``, ``dec_ffn_pattern``

        ``legacy_rng_compat`` reproduces the random-number consumption of the original
        training code at construction (bit-identical random init of every parameter); it
        has no effect on the parameter set or on the forward pass."""
        super().__init__()
        self.normalize_raw_input = True   # False: a network trained without input normalisation (see _preprocess_input)
        depth = len(enc_channel_pattern)
        patterns = dict(dec_channel_pattern=dec_channel_pattern, enc_block_type_pattern=enc_block_type_pattern,
                        dec_block_type_pattern=dec_block_type_pattern, enc_num_heads_pattern=enc_num_heads_pattern,
                        dec_num_heads_pattern=dec_num_heads_pattern, enc_head_dim_pattern=enc_head_dim_pattern,
                        dec_head_dim_pattern=dec_head_dim_pattern, enc_window_h_pattern=enc_window_h_pattern,
                        dec_window_h_pattern=dec_window_h_pattern, enc_ffn_pattern=enc_ffn_pattern,
                        dec_ffn_pattern=dec_ffn_pattern, stage_downsample_factors=stage_downsample_factors,
                        dec_feat_skip_mode=dec_feat_skip_mode)
        for name, p in patterns.items():
            if len(p) != depth:
                raise ValueError(f"{name} must have {depth} entries (one per level), got {len(p)}")
        if list(enc_channel_pattern) != list(dec_channel_pattern):
            raise ValueError("encoder and decoder channel patterns must match (skip fusion)")

        self.unet_depth = depth
        self.single_symbol = bool(single_symbol)
        self.normalize_input = True
        self.use_allocation_attention_mask = bool(use_allocation_attention_mask)
        self.signal_channels = signal_channels = num_signals * embed_in_channels
        self.enc_channels = [int(c) for c in enc_channel_pattern]
        self._stage_h_factors = [int(f) for f in stage_downsample_factors]
        self._embed_freq_f = int(embed_freq_factor)
        if self._embed_freq_f != 2:
            raise ValueError("the de-spreading embedding down-samples frequency by exactly 2")

        def swin_args(heads: int, head_dim: int, window_h: int, ffn: str) -> Dict[str, Any]:
            """Keyword arguments of one SwinModule stage."""
            return dict(num_heads=int(heads), head_dim=int(head_dim), window_size=(int(window_h), 1),
                        mlp_expansion=mlp_expansion, padding=(0, 0), pad_mode=pad_mode, ffn=ffn)

        self.embed = Embedding(signal_channels, self.enc_channels[0])
        self.embed_skip_feat = EmbeddingSkip(self.enc_channels[0])
        self.enc_stages = nn.ModuleList([
            EncoderStage(self.enc_channels[i], enc_block_type_pattern[i],
                         swin_args(enc_num_heads_pattern[i], enc_head_dim_pattern[i],
                                   enc_window_h_pattern[i], enc_ffn_pattern[i]),
                         conv_kernel=conv_geglu_kernel,
                         pool_out_channels=self.enc_channels[min(i + 1, depth - 1)],
                         h_factor=self._stage_h_factors[i])
            for i in range(depth)])
        self.bottleneck = EncoderStage(self.enc_channels[-1], "conv_geglu", None,
                                       conv_kernel=bottleneck_conv_geglu_kernel)
        # decoder stages run deep -> shallow; dec_stages[k] belongs to level depth-1-k
        dec_channels = [int(c) for c in dec_channel_pattern] + [self.enc_channels[-1]]
        self.dec_stages = nn.ModuleList()
        for k, i in enumerate(reversed(range(depth))):   # k: decoder order, i: level
            self.dec_stages.append(DecoderStage(
                dec_channels[i + 1], dec_channels[i], dec_block_type_pattern[k],
                swin_args(dec_num_heads_pattern[i], dec_head_dim_pattern[k], dec_window_h_pattern[k],
                          dec_ffn_pattern[k]),
                conv_kernel=conv_geglu_kernel, h_factor=self._stage_h_factors[i],
                skip_mode=dec_feat_skip_mode[i]))
        # decoder windows are shifted by half a window (the encoder stage of the same level
        # has one unshifted block)
        self._dec_shifts = [(int(w) // 2, 0) for w in dec_window_h_pattern]

        if legacy_rng_compat:
            _consume_legacy_rng(dec_channels[0], signal_channels)
        self.split_ffr = SplitHead(feat_ch=dec_channels[0], split_ch=2 * signal_channels, out_ch=signal_channels)

    # ------------------------------------------------------------------ forward
    def forward(self, input_tensor: torch.Tensor, snr_db: Optional[torch.Tensor] = None, raw_input: bool = False,
                pilot_sc_parity: Optional[torch.Tensor] = None, reliability_mask: Optional[torch.Tensor] = None,
                allocation_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        input_tensor     : [B, 2R, F, T] real (or [B, F, P, R, T] complex with raw_input=True)
        allocation_mask  : [B, F] 1 inside the allocated band (training/validation)
        reliability_mask : [B, 1, F] edge-ramp reliability (> 0.5 inside the band); used as the
                           allocation mask when ``allocation_mask`` is not given (inference)
        pilot_sc_parity  : raw_input only, DMRS comb (0 even / 1 odd) per sample for placing
                           the estimate on the full grid
        ``snr_db`` is accepted for API compatibility and ignored.
        """
        if raw_input and not self.training:
            x = self._preprocess_input(input_tensor)
            out = self._forward_core(x, reliability_mask=reliability_mask, allocation_mask=allocation_mask)
            return self._postprocess_output(out, pilot_sc_parity=pilot_sc_parity)
        return self._forward_core(input_tensor, reliability_mask=reliability_mask, allocation_mask=allocation_mask)

    def freq_alignment(self) -> int:
        """Input frequency sizes are padded to a multiple of this (total down-sampling)."""
        prod_h = 1
        for f in self._stage_h_factors:
            prod_h *= f
        return max(32, self._embed_freq_f * prod_h)

    def _forward_core(self, x: torch.Tensor, reliability_mask: Optional[torch.Tensor] = None,
                      allocation_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Network on normalised input [B, C, F, T]: pad to the alignment, U-Net, head, crop."""
        orig_h, orig_w = x.shape[-2], x.shape[-1]
        align = self.freq_alignment()
        pad_h = (align - (orig_h % align)) % align
        pad_top = pad_h // 2
        pad_bot = pad_h - pad_top
        # replicate-pad (at most orig_h - 1 per side), zero-fill any excess
        max_repl = orig_h - 1
        excess_top, excess_bot = max(0, pad_top - max_repl), max(0, pad_bot - max_repl)
        repl_top, repl_bot = pad_top - excess_top, pad_bot - excess_bot
        if repl_top > 0 or repl_bot > 0:
            x = F.pad(x, (0, 0, repl_top, repl_bot), mode="replicate").half()
        else:
            x = x.half()
        if excess_top > 0 or excess_bot > 0:
            x = F.pad(x, (0, 0, excess_top, excess_bot), mode="constant", value=0.0)
        B, _, H, W = x.shape

        # attention key mask: binary allocation mask at the input resolution, max-pooled
        # down to every stage (a token is valid if any of its sub-carriers is)
        alloc = None
        src = allocation_mask if allocation_mask is not None else reliability_mask
        if self.use_allocation_attention_mask and src is not None:
            am = src.to(device=x.device, dtype=x.dtype)
            if am.dim() == 2:
                am = am[:, None, :, None]
            elif am.dim() == 3:
                am = am.unsqueeze(-1)
            if not (am.dim() == 4 and am.shape[0] == B and am.shape[1] == 1
                    and am.shape[2] == orig_h and am.shape[3] in (1, orig_w)):
                raise ValueError(f"allocation/reliability mask shape {tuple(src.shape)} is incompatible "
                                 f"with the input (expected [B={B}, 1, F={orig_h}, 1 or {orig_w}])")
            am = F.pad((am > 0.5).to(x.dtype), (0, 0, pad_top, pad_bot), mode="constant", value=0.0)
            if am.shape[3] == 1 and W != 1:
                am = am.expand(-1, -1, -1, W)
            alloc = am

        def attn_mask(t: torch.Tensor) -> Optional[torch.Tensor]:
            """Allocation mask max-pooled to the resolution of tensor t (None without a mask)."""
            if alloc is None:
                return None
            if alloc.shape[-2] > t.shape[-2] or alloc.shape[-1] > t.shape[-1]:
                return F.adaptive_max_pool2d(alloc, t.shape[-2:])
            return alloc

        act, despread = self.embed(x)
        embed_act = act
        skips = []
        for stage in self.enc_stages:
            skip, act = stage(act, (0, 0), attention_mask=attn_mask(act))
            skips.append(skip)
        act, _ = self.bottleneck(act, (0, 0))
        for stage, shift in zip(self.dec_stages, self._dec_shifts):
            skip = skips.pop()
            act = stage(act, skip, shift, attention_mask=attn_mask(skip))
        act = self.embed_skip_feat(embed_act, act)
        out = self.split_ffr(act, despread)
        return out[:, :, pad_top:pad_top + orig_h, :orig_w]

    # ------------------------------------------------------------------ raw (complex) I/O
    def _preprocess_input(self, x: torch.Tensor) -> torch.Tensor:
        """[B, F, P, R, T] complex -> [B*P, 2R, F, T] fp16, per-sample unit power.

        With ``normalize_raw_input`` false (a network trained with ``train.normalize_input`` false) the input is not
        divided by its RMS and the output is not scaled back, as in the training transform."""
        x = x.permute(0, 2, 3, 1, 4)
        B, P, R, F_dim, T = x.shape
        self.saved_shape = (B, P, R, F_dim, T)
        x = x.reshape(B * P, R, F_dim, T) / math.sqrt(2)
        if self.normalize_raw_input:
            self.norm_factor = torch.sqrt(torch.mean(torch.abs(x) ** 2, dim=(1, 2, 3), keepdim=True))
            x = x / (self.norm_factor + 1e-9)
        else:
            self.norm_factor = torch.ones(B * P, 1, 1, 1, device=x.device, dtype=x.real.dtype)
        return torch.cat([x.real, x.imag], dim=1).half()

    def _postprocess_output(self, out: torch.Tensor, pilot_sc_parity: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[B*P, 2R, F, T] -> complex [B, R, P, 2F, T] on the full sub-carrier grid.

        The DMRS comb keeps the network output; the other comb is filled with the
        4-tap Catmull-Rom midpoint (-y0 + 9y1 + 9y2 - y3) / 16."""
        B, P, R, _, _ = self.saved_shape
        z = torch.complex(out[:, :R], out[:, R:2 * R])
        z = z.view(B, P, R, z.shape[-2], z.shape[-1]) * self.norm_factor.view(B, P, 1, 1, 1)
        z = z.permute(0, 1, 2, 4, 3)                                   # frequency last
        Bb, Pp, Rr, S, Ff = z.shape
        padded = torch.cat([z[..., 0:1], z, z[..., -1:], z[..., -1:]], dim=-1)
        mid = (9.0 * (padded[..., 1:-2] + padded[..., 2:-1]) - (padded[..., :-3] + padded[..., 3:])) * 0.0625
        up = torch.empty(Bb, Pp, Rr, S, 2 * Ff, dtype=z.dtype, device=z.device)
        if pilot_sc_parity is None or not pilot_sc_parity.any().item():
            up[..., 0::2] = z
            up[..., 1::2] = mid
        else:
            even = torch.empty_like(up)
            even[..., 0::2] = z
            even[..., 1::2] = mid
            odd = torch.empty_like(up)
            odd[..., 1::2] = z
            odd[..., 0::2] = torch.cat([mid[..., 0:1], mid[..., :-1]], dim=-1)
            p = pilot_sc_parity.to(device=z.device).view(-1)
            if p.numel() == Bb:
                mask = p.bool().view(Bb, 1, 1, 1, 1)
            elif p.numel() == Bb * Pp:
                mask = p.bool().view(Bb, Pp, 1, 1, 1)
            else:
                raise ValueError(f"pilot_sc_parity numel {p.numel()} cannot be broadcast to (B={Bb}, P={Pp})")
            up = torch.where(mask, odd, even)
        return up.permute(0, 1, 2, 4, 3).permute(0, 2, 1, 3, 4)


def _consume_legacy_rng(head_in_ch: int, signal_channels: int) -> None:
    """Draw and discard the random numbers that the original implementation consumed at
    this point of the construction for modules the forward pass never used (an output
    head and a refinement block). Keeps the random init of the following modules
    bit-identical to the original; creates no parameters of this model."""
    _UnusedLegacyHead(in_ch=head_in_ch, out_ch=signal_channels)
    c = 2 * signal_channels
    for k in (5, 3, 1):
        Conv2d(c, c, kernel_size=(k, 1), padding=(k // 2, 0))
    for _ in range(2):
        Conv2d(c, signal_channels, kernel_size=1)
