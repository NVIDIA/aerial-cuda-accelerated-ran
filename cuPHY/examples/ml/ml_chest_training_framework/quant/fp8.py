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

"""FP8 (OCP E4M3FN) helpers: rounding, the registry of quantised operators and the weight quantiser.

Every GEMM-like operator of the deployed network (the *quantised operators*, listed in QOPS) runs in FP8 with a
static power-of-two scale per input activation and a per-output-channel fp32 scale per weight:

    y = (sum A_q * W_q) * (sA * sW[o]) + bias[o],   A_q = e4m3(A / sA),   W_q = e4m3(W / sW[o])

This module only implements what the export needs: the rounding, the operator registry and the weight codes / scales.
"""
from typing import Any, Dict, List, Optional, Tuple

import torch

E4M3_MAX = 448.0


def e4m3_round(x: torch.Tensor) -> torch.Tensor:
    """Round to E4M3FN (round-to-nearest-even, saturating) and return the value as fp32.

    Args:
        x: Any floating-point tensor.

    Returns:
        fp32 tensor holding the nearest representable E4M3FN values.
    """
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


class _RoundSte(torch.autograd.Function):
    """E4M3 rounding with a straight-through gradient (identity)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return e4m3_round(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return grad


def e4m3_round_ste(x: torch.Tensor) -> torch.Tensor:
    """``e4m3_round`` whose gradient is the identity (straight-through estimator).

    The forward value is exactly ``e4m3_round(x)``.
    """
    return _RoundSte.apply(x)


def e4m3_codes(x: torch.Tensor) -> torch.Tensor:
    """Convert to E4M3FN bit patterns (round-to-nearest-even, saturating).

    Args:
        x: Any floating-point tensor.

    Returns:
        uint8 tensor of the same shape holding the E4M3FN codes.
    """
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


# ------------------------------------------------------------------------------------------------ operator registry
def _swin(prefix: str, gated: bool = False) -> List[Tuple[str, str]]:
    """Quantised operators of one windowed-attention block (attention projections and feed-forward)."""
    block = prefix + ".block"
    ops = [(block + ".window_attention.to_qkv", "lin"), (block + ".window_attention.to_out", "lin")]
    if gated:
        ops += [(block + ".feed_forward.value_proj", "lin"), (block + ".feed_forward.gate_proj", "lin"),
                (block + ".feed_forward.fc2", "lin")]
    else:
        ops += [(block + ".feed_forward.net.0", "lin"), (block + ".feed_forward.net.2", "lin")]
    return ops


def _dense(prefix: str) -> List[Tuple[str, str]]:
    """Quantised operators of one block-dense stage (block-dense convolution and two point-wise layers)."""
    return [(prefix + ".dense", "bd"), (prefix + ".pw", "pw"), (prefix + ".out_pw", "pw")]


# (name, kind): kind is "lin" (linear), "pw" (1x1 convolution), "bd" (block-dense convolution [k, groups, in, out])
# or "conv" (grouped k-tap convolution). The order is the order of the fused kernel stages of the runtime and the
# order in which the quantised tensors are written to the weight file.
QOPS: List[Tuple[str, str]] = (
    _swin("enc_stages.0.swin")
    + [("enc_stages.0.pool.linear", "pw")] + _dense("enc_stages.1.swin.blocks.0")
    + [("enc_stages.1.pool.linear", "pw")] + _swin("enc_stages.2.swin")
    + [("enc_stages.2.pool.linear", "pw")] + _dense("bottleneck.swin.blocks.0") + [("dec_stages.0.up.linear", "pw")]
    + [("dec_stages.0.up.skip_geglu_dw.0", "bd"), ("dec_stages.0.up.skip_geglu_v", "pw"),
       ("dec_stages.0.up.skip_geglu_g", "pw"), ("dec_stages.0.up.skip_post_conv", "conv")]
    + _swin("dec_stages.0.swin") + [("dec_stages.1.up.linear", "pw")]
    + [("dec_stages.1.up.cg_reduce", "bd"), ("dec_stages.1.up.cg_geglu_pw", "pw"), ("dec_stages.1.up.cg_expand", "bd")]
    + _dense("dec_stages.1.swin.blocks.0") + [("dec_stages.2.up.linear", "pw")]
    + [("dec_stages.2.up.cg_reduce", "bd"), ("dec_stages.2.up.cg_pw", "pw"), ("dec_stages.2.up.cg_expand", "bd")]
    + _swin("dec_stages.2.swin", gated=True)
)
OP_KIND: Dict[str, str] = dict(QOPS)
QNAMES: List[str] = [name for name, _ in QOPS]

# Operators that consume the same tensor share one activation scale; the value maps an operator to the one whose
# key is used in the scale table.
ACT_ALIAS: Dict[str, str] = {
    "dec_stages.0.up.skip_geglu_g": "dec_stages.0.up.skip_geglu_v",
    "dec_stages.2.swin.block.feed_forward.gate_proj": "dec_stages.2.swin.block.feed_forward.value_proj",
}


def act_key(name: str) -> str:
    """Key of the activation scale of a quantised operator (shared between operators with the same input)."""
    return ACT_ALIAS.get(name, name)


# ------------------------------------------------------------------------------------------------ weight quantiser
def channel_amax(weight: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-output-channel max of |weight|.

    Args:
        weight: Operator weight ([out, in] for lin, [out, ...] for pw / conv, [k, g, in, out]
            for bd).
        kind: Operator kind, see QOPS.

    Returns:
        [out_channels] tensor; for bd the channel index is group * out + n.
    """
    if kind == "lin":
        return weight.abs().amax(dim=1)
    if kind in ("pw", "conv"):
        return weight.abs().amax(dim=(1, 2, 3))
    _, groups, _, out = weight.shape
    return weight.abs().amax(dim=(0, 2)).reshape(groups * out)


def broadcast_scale(scale: torch.Tensor, weight: torch.Tensor, kind: str) -> torch.Tensor:
    """Reshape a per-output-channel scale so that it broadcasts against weight."""
    if kind == "lin":
        return scale.view(-1, 1)
    if kind in ("pw", "conv"):
        return scale.view(-1, 1, 1, 1)
    _, groups, _, out = weight.shape
    return scale.view(1, groups, 1, out)


def weight_scale(weight: torch.Tensor, kind: str, headroom: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-output-channel weight scale amax / 448 times an optional power-of-two accumulator headroom factor."""
    scale = (channel_amax(weight.detach().float(), kind) / E4M3_MAX).clamp_min(1e-12)
    if headroom is not None:
        scale = scale * headroom
    return scale


def quantize_weight(weight: torch.Tensor, kind: str,
                    headroom: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantise one weight tensor.

    Args:
        weight: fp32 weight (computed on the tensor's device: the same input on CPU can differ by one ulp in the scale).
        kind: Operator kind, see QOPS.
        headroom: Optional [out_channels] power-of-two factors that keep the fp16 accumulator in range.

    Returns:
        (codes, scale): uint8 E4M3FN codes with the shape of weight and the fp32 per-channel scale.
    """
    w = weight.float()
    scale = weight_scale(w, kind, headroom)
    return e4m3_codes(w.detach() / broadcast_scale(scale, w, kind)), scale
