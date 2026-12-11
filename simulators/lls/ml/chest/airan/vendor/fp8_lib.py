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

"""Shared FP8 (OCP E4M3FN) helpers for the st0gelu body-UNet FP8 port (see FP8_CONTRACT.md).

* e4m3 rounding and code conversion
* the Q-op registry (state-dict prefixes, kind, activation-scale sharing)
* per-output-channel weight quantiser
"""
from __future__ import annotations

import torch
from torch import Tensor

E4M3_MAX = 448.0

# ----------------------------------------------------------------------------- rounding
def e4m3_rn(x: Tensor) -> Tensor:
    """RN-even, saturating E4M3FN of fp32 `x` -> fp32 holding the representable value."""
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def e4m3_codes(x: Tensor) -> Tensor:
    """fp32 -> uint8 E4M3FN bit patterns (saturating RN-even)."""
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


# ----------------------------------------------------------------------------- Q-op registry
def _swin(pfx: str, geglu: bool=False) -> list[tuple[str, str]]:
    b = pfx + '.block'
    ops = [(b + '.window_attention.to_qkv', 'lin'), (b + '.window_attention.to_out', 'lin')]
    if geglu:
        ops += [(b + '.feed_forward.value_proj', 'lin'), (b + '.feed_forward.gate_proj', 'lin'),
                (b + '.feed_forward.fc2', 'lin')]
    else:
        ops += [(b + '.feed_forward.net.0', 'lin'), (b + '.feed_forward.net.2', 'lin')]
    return ops


def _cg(pfx: str) -> list[tuple[str, str]]:
    return [(pfx + '.dense', 'bd'), (pfx + '.pw', 'pw'), (pfx + '.out_pw', 'pw')]


QOPS = (
    _swin('enc_stages.0.swin')
    + [('enc_stages.0.pool.linear', 'pw')] + _cg('enc_stages.1.swin.blocks.0')
    + [('enc_stages.1.pool.linear', 'pw')] + _swin('enc_stages.2.swin')
    + [('enc_stages.2.pool.linear', 'pw')] + _cg('bottleneck.swin.blocks.0') + [('dec_stages.0.up.linear', 'pw')]
    + [('dec_stages.0.up.skip_geglu_dw.0', 'bd'), ('dec_stages.0.up.skip_geglu_v', 'pw'),
       ('dec_stages.0.up.skip_geglu_g', 'pw'), ('dec_stages.0.up.skip_post_conv', 'conv')]
    + _swin('dec_stages.0.swin') + [('dec_stages.1.up.linear', 'pw')]
    + [('dec_stages.1.up.cg_reduce', 'bd'), ('dec_stages.1.up.cg_geglu_pw', 'pw'), ('dec_stages.1.up.cg_expand', 'bd')]
    + _cg('dec_stages.1.swin.blocks.0') + [('dec_stages.2.up.linear', 'pw')]
    + [('dec_stages.2.up.cg_reduce', 'bd'), ('dec_stages.2.up.cg_pw', 'pw'), ('dec_stages.2.up.cg_expand', 'bd')]
    + _swin('dec_stages.2.swin', geglu=True)
)
KIND = dict(QOPS)
QNAMES = [n for n, _ in QOPS]

# ops that consume the *same* tensor share one activation scale (leader is the key used in sA)
ACT_ALIAS = {
    'dec_stages.0.up.skip_geglu_g': 'dec_stages.0.up.skip_geglu_v',
    'dec_stages.2.swin.block.feed_forward.gate_proj': 'dec_stages.2.swin.block.feed_forward.value_proj',
}


def act_key(name: str) -> str:
    return ACT_ALIAS.get(name, name)


# ----------------------------------------------------------------------------- weights
def chan_amax(W: Tensor, kind: str) -> Tensor:
    """per-output-channel |W| max. returns [Cout] (BlockDense [k,g,in,out] -> channel g*out+n)."""
    if kind == 'lin':
        return W.abs().amax(dim=1)
    if kind in ('pw', 'conv'):
        return W.abs().amax(dim=(1, 2, 3))
    k, g, i, o = W.shape
    return W.abs().amax(dim=(0, 2)).reshape(g * o)


def _bcast(s: Tensor, W: Tensor, kind: str) -> Tensor:
    if kind == 'lin':
        return s.view(-1, 1)
    if kind in ('pw', 'conv'):
        return s.view(-1, 1, 1, 1)
    k, g, i, o = W.shape
    return s.view(1, g, 1, o)


def weight_scale(W: Tensor, kind: str, adj: Tensor | None=None) -> Tensor:
    """sW[o] = amax_o/448 (* power-of-two headroom factor adj[o] >= 1 chosen by the accumulator check)."""
    s = (chan_amax(W.detach().float(), kind) / E4M3_MAX).clamp_min(1e-12)
    if adj is not None:
        s = s * adj
    return s


def quant_weight(W: Tensor, kind: str, adj: Tensor | None=None) -> tuple[Tensor, Tensor, Tensor]:
    """returns (deq fp32 weight [same shape], sW[o], codes uint8 [same shape])"""
    Wf = W.float()
    s = weight_scale(Wf, kind, adj)
    sb = _bcast(s, Wf, kind)
    q = e4m3_rn(Wf.detach() / sb)
    deq = q * sb
    codes = e4m3_codes(Wf.detach() / sb)
    return deq, s, codes
