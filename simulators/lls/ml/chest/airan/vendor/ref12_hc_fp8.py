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

"""FP8 QAT inference numerics for the body U-Net.

Each Q-op rounds its input to E4M3 using the calibrated activation scale.
Weights hold dequantized E4M3 values prepared by setup(); fp16_ops bypass
quantization for the selected GEMMs. The variable-height embed and head
use FP16 islands from ref12_hc. Clamp families and folded norms use ref12_hc.
ST.cap stores accumulators needed by the PS2 producer epilogue.
"""
from __future__ import annotations

import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from . import fp8_lib as L
from . import ref12_hc as R
from .ref12_hc import (
    _c,
    _skip_s2d,
    d2s,
    exp_approx,
    gelu_ap,
    gmc,
    guard,
    pn_plain,
    pn_sat,
    s2d,
)


def reflect_rows(x_blc: Tensor, top: int, bot: int) -> Tensor:
    """Replicate Swin edge rows for the deployed attention-masked model."""
    if top == 0 and bot == 0:
        return x_blc
    return torch.nn.functional.pad(x_blc.permute(0, 2, 1), (top, bot), mode='replicate').permute(0, 2, 1)


def softclamp(x: Tensor, beta: Tensor) -> Tensor:
    return R.softclamp(x, beta)

ST = types.SimpleNamespace(fp16_ops=set(), sA={}, sW={}, cap_names=set(), cap={})
MASK = None          # None or (vlo [B], vhi [B], full input height) on CUDA


def key_valid(B: int, L: int, pad_top: int, pad_bot: int, win: int, dev: torch.device) -> Tensor | None:
    """-> [B,1,nw,1,win] float (1 = valid key) or None."""
    if MASK is None:
        return None
    vlo, vhi, H = MASK
    f = H // L
    j = torch.arange(-pad_top, L + pad_bot, device=dev).clamp(0, L - 1)
    a = (j * f).view(1, -1)
    v = (a <= vhi.view(-1, 1)) & (a + f - 1 >= vlo.view(-1, 1))
    nw = (L + pad_top + pad_bot) // win
    return v.float().view(B, 1, nw, 1, win)


def _capture(name: str, acc: Tensor, sc: Tensor) -> None:
    if name in ST.cap_names:
        ST.cap[name] = (acc, sc)


# ----------------------------------------------------------------------------- activation quantiser
def qa(name: str, x: Tensor) -> Tensor:
    """Fake-quant the GEMM input of a quantized body Q-op."""
    if name in ST.fp16_ops:
        return x
    sA = ST.sA[L.act_key(name)]
    xs = x.float() / sA
    return L.e4m3_rn(xs) * sA


def qop(name: str, x: Tensor, P: Mapping[str, Tensor], core: Callable[[Tensor, Tensor], Tensor], cdim: int, bias: bool=True) -> Tensor:
    """core(x, W) -> bias-free GEMM output ; adds bias[o] along dim `cdim` afterwards."""
    W = P[name + '.weight']
    xq = qa(name, x)
    y = core(xq, W)
    if name in ST.cap_names and name not in ST.fp16_ops:
        sc = (ST.sA[L.act_key(name)] * ST.sW[name]).float().to(y.device)
        shp = [1] * y.dim()
        shp[cdim] = -1
        _capture(name, y.float() / sc.view(shp), sc)
    if bias and (name + '.bias') in P:
        shp = [1] * y.dim()
        shp[cdim] = -1
        y = y + P[name + '.bias'].view(shp)
    return y


# ----------------------------------------------------------------------------- op wrappers (ref12 layouts)
def lin(name: str, x_blc: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    return qop(name, x_blc, P, lambda x, W: x @ W.t(), -1)


def pwq(name: str, x: Tensor, P: Mapping[str, Tensor]) -> Tensor:                           # x [B,C,H], 1x1 conv
    return qop(name, x, P, lambda x, W: R.pw(x, W, torch.zeros(W.shape[0], device=W.device)), 1)


def bdq(name: str, x: Tensor, P: Mapping[str, Tensor], dil: int=1, pad: int | None=None) -> Tensor:          # BlockDenseLocalMix, x [B,C,H]
    def core(x: Tensor, W: Tensor) -> Tensor:
        return R.blockdense(x, W, torch.zeros(W.shape[1] * W.shape[3], device=W.device), dil=dil, pad=pad)
    return qop(name, x, P, core, 1)


def convq(name: str, x: Tensor, P: Mapping[str, Tensor], groups: int=1, pad_mode: str='zeros') -> Tensor:
    def core(x: Tensor, W: Tensor) -> Tensor:
        return R.conv_f(x, W, torch.zeros(W.shape[0], device=W.device), groups=groups, pad_mode=pad_mode)
    return qop(name, x, P, core, 1)


def pm(x: Tensor, P: Mapping[str, Tensor], pfx: str, f: int) -> Tensor:
    return pwq(pfx + '.linear', s2d(x, f), P)


def ps_linear(x: Tensor, P: Mapping[str, Tensor], pfx: str, f: int, outc: int) -> Tensor:
    return d2s(pwq(pfx + '.linear', x, P), f)


# ----------------------------------------------------------------------------- blocks
def swin_block(x: Tensor, P: Mapping[str, Tensor], pfx: str, heads: int, win: int, pad_top: int, pad_bot: int, ffn: str='gelu') -> Tensor:
    B, C, H = x.shape
    kv = key_valid(B, H, pad_top, pad_bot, win, x.device)
    xt = x.permute(0, 2, 1)
    blk = pfx + '.block'
    wa = blk + '.window_attention'

    n1 = pn_plain(xt, P, blk + '.window_norm')
    n1p = reflect_rows(n1, pad_top, pad_bot)
    Hp = n1p.shape[1]
    nw = Hp // win
    qkv = lin(wa + '.to_qkv', n1p, P)
    inner = qkv.shape[-1] // 3
    d = inner // heads
    q, k, v = qkv[..., :inner], qkv[..., inner:2 * inner], qkv[..., 2 * inner:]

    def split(t: Tensor) -> Tensor:
        return t.reshape(B, nw, win, heads, d).permute(0, 3, 1, 2, 4)
    q, k, v = split(q), split(k), split(v)
    q = q * P[wa + '.query_scale'].view(1, heads, 1, 1, 1)
    ri = P[wa + '.relative_indices'].long()
    pe = P[wa + '.pos_embedding']
    bias = pe[:, ri[..., 0], ri[..., 1]]
    bias = bias - bias.amax(dim=(-2, -1), keepdim=True).clamp_min(0.0)
    s = q @ k.transpose(-1, -2) + bias.view(1, heads, 1, win, win).to(q.dtype)
    e = exp_approx(s)
    if kv is not None:
        e = e * kv.to(e.dtype)
    e = e.to(s.dtype)
    prob = e / e.sum(-1, keepdim=True).clamp_min(6.2e-5)
    o = prob @ v
    o = o.permute(0, 2, 3, 1, 4).reshape(B, Hp, inner)
    o = o[:, pad_top:pad_top + H]
    o = lin(wa + '.to_out', o, P)                                        # Q-op
    x1 = guard(o + xt, P, blk, 'attn')
    n2 = pn_plain(x1, P, blk + '.ff_norm')
    ff = blk + '.feed_forward'
    if ffn == 'gelu':
        h = lin(ff + '.net.0', n2, P)
        h = gelu_ap(h)
        h = lin(ff + '.net.2', h, P)
    else:
        vv = lin(ff + '.value_proj', n2, P)
        gg = lin(ff + '.gate_proj', n2, P)
        h = _c(_c(vv) * gelu_ap(_c(gg)))
        h = _c(gmc(h, P, ff))
        h = lin(ff + '.fc2', h, P)
    x2 = guard(h + x1, P, blk, 'ffn')
    return x2.permute(0, 2, 1)


def convgeglu_block(x: Tensor, P: Mapping[str, Tensor], pfx: str, dil: int=1) -> Tensor:
    h = pn_sat(x, P, pfx + '.norm')
    h = _c(bdq(pfx + '.dense', h, P, dil=dil))
    h = _c(pwq(pfx + '.pw', h, P))
    H = h.shape[1] // 2
    out = h[:, :H] * gelu_ap(h[:, H:])
    out = softclamp(out, P[pfx + '.beta'])
    out = _c(pwq(pfx + '.out_pw', out, P))
    return _c(x + out)


# ----------------------------------------------------------------------------- variable-height stages
def win_pad(L: int, win: int, shift: int) -> tuple[int, int, int]:
    """tiny_swin.get_window_padding(stride=win, padding=0, shift, L) -> (pad_top, pad_bot, n_windows)."""
    nw = -(-(L + shift) // win)
    return shift, nw * win - L - shift, nw


def s2d2_embed_in(x: Tensor) -> Tensor:
    """x[B,8,H] -> [B,16,H/2], channel = c*2 + parity (embed s2d2)."""
    B, C, H = x.shape
    return x.reshape(B, C, H // 2, 2).permute(0, 1, 3, 2).reshape(B, C * 2, H // 2)


k11_head = R.k11_head


def k0_embed(x: Tensor, P: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
    h = s2d2_embed_in(x)
    x16 = h
    p = 'embed.proj.'
    d = R.pn_sat(h, P, p + 'v4_dn')
    d = R._c(R.conv_f(d, P[p + 'v4_dconv1.weight'], P[p + 'v4_dconv1.bias']))
    d = R._c(R.pw(d, P[p + 'v4_dpw.weight'], P[p + 'v4_dpw.bias']))
    d = R.selfgate(d)
    d = R._c(x16 + d)
    b = R._c(R.blockdense(d, P[p + 'v4_body_bd.weight'], P[p + 'v4_body_bd.bias']))
    b = R._c(R.pw(b, P[p + 'v4_body_pw.weight'], P[p + 'v4_body_pw.bias']))
    b = R._c(R.selfgate(b))
    return b, d


def k1_enc0(E: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    t, b, _ = win_pad(E.shape[-1], 16, 0)
    return swin_block(E, P, 'enc_stages.0.swin', 2, 16, t, b)


def k3_enc2(S1: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    x = pm(S1, P, 'enc_stages.1.pool', 4)
    t, b, _ = win_pad(x.shape[-1], 16, 0)
    return swin_block(x, P, 'enc_stages.2.swin', 6, 16, t, b)


def k6_dec0(U0: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    t, b, _ = win_pad(U0.shape[-1], 32, 16)
    y = swin_block(U0, P, 'dec_stages.0.swin', 6, 32, t, b)
    return ps_linear(y, P, 'dec_stages.1.up', 4, 64)


def k10_dec2(U2: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    t, b, _ = win_pad(U2.shape[-1], 16, 8)
    return swin_block(U2, P, 'dec_stages.2.swin', 2, 16, t, b, ffn='geglu')


def k2_enc1(S0: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    x = pm(S0, P, 'enc_stages.0.pool', 4)
    return convgeglu_block(x, P, 'enc_stages.1.swin.blocks.0', dil=1)


def k4_bn(S2: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    x = pm(S2, P, 'enc_stages.2.pool', 2)
    y = convgeglu_block(x, P, 'bottleneck.swin.blocks.0')
    return ps_linear(y, P, 'dec_stages.0.up', 2, 128)


def k5_skip0(PS0: Tensor, S2: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    pfx = 'dec_stages.0.up'
    x = torch.cat([PS0, S2], dim=1)
    x = pn_sat(x, P, pfx + '.skip_norm')
    x = bdq(pfx + '.skip_geglu_dw.0', x, P, dil=2, pad=32)
    v = pwq(pfx + '.skip_geglu_v', x, P)
    g = pwq(pfx + '.skip_geglu_g', x, P)
    o = v * gelu_ap(g)
    o = softclamp(o, P[pfx + '.soft_clamp_beta'])
    return convq(pfx + '.skip_post_conv', o, P, groups=4, pad_mode='zeros')


def k7_skip1(PS1: Tensor, S1: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    pfx = 'dec_stages.1.up'
    x = torch.cat([PS1, S1], dim=1)
    x = pn_sat(x, P, pfx + '.skip_norm')
    x = _skip_s2d(x, P, pfx + '.skip_norm')
    r = _c(bdq(pfx + '.cg_reduce', x, P, dil=1, pad=16))
    h = _c(pwq(pfx + '.cg_geglu_pw', r, P))
    H = h.shape[1] // 2
    o = h[:, :H] * gelu_ap(h[:, H:])
    o = softclamp(o, P[pfx + '.cg_geglu_beta'])
    e = _c(bdq(pfx + '.cg_expand', o, P))
    return _c(d2s(e, 4))


def k8_dec1(U1: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    y = convgeglu_block(U1, P, 'dec_stages.1.swin.blocks.0')
    return ps_linear(y, P, 'dec_stages.2.up', 4, 32)


def k9_skip2(PS2: Tensor, S0: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    pfx = 'dec_stages.2.up'
    x = torch.cat([PS2, S0], dim=1)
    x = pn_sat(x, P, pfx + '.skip_norm')
    x = _skip_s2d(x, P, pfx + '.skip_norm')
    r = _c(bdq(pfx + '.cg_reduce', x, P, pad=7))
    r = _c(pwq(pfx + '.cg_pw', r, P))
    e = _c(bdq(pfx + '.cg_expand', r, P))
    return _c(d2s(e, 4))


# ----------------------------------------------------------------------------- parameter preparation
def quantize_params(P: Mapping[str, Tensor], adj: Mapping[str, Tensor] | None=None) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
    """P (fp32 state-dict tensors) -> (P_q, codes, sW). P_q has the dequantised weights in the Q-op `.weight`
    slots (and is otherwise identical).  adj: {name: [Cout] power-of-two headroom factors}."""
    Pq = dict(P)
    codes, sW = {}, {}
    for n in L.QNAMES:
        deq, s, c = L.quant_weight(P[n + '.weight'].float(), L.KIND[n], None if adj is None else adj.get(n))
        if n not in ST.fp16_ops:
            Pq[n + '.weight'] = deq
        codes[n], sW[n] = c, s
    return Pq, codes, sW


def set_weight_scales(sW: Mapping[str, Tensor]) -> None:
    """Register weight scales needed by the PS2 accumulator capture."""
    ST.sW = {n: s.float() for n, s in sW.items()}


def setup(P: Mapping[str, Tensor], state: tuple[Mapping[str, float], Mapping[str, Tensor], Mapping[str, Any]], fp16_ops: Sequence[str]=()) -> dict[str, Tensor]:
    """Prepare dequantized Q-op weights and scales from a calibrated FP8 state."""
    sA, adj, _ = state
    ST.fp16_ops = set(fp16_ops)
    Pq, _, sW = quantize_params(P, adj)
    set_weight_scales(sW)
    ST.sA = sA
    return Pq
