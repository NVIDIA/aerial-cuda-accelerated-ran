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

"""FP8 inter-kernel activation ABI for the QAT inference chain.

Boundaries use per-tensor (pt), per-channel (pc/pc2), or consumer-native
(qop) quantization. Scales and clamp parameters come from the deploy bundle.
PS2 hard qop can fold the linear and skip-normalization affines into one
FP32 FMA; p2_encode reproduces that producer epilogue when enabled.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from . import fp8_lib as L

BOUNDS = ['E', 'D', 'S0', 'S1', 'S2', 'PS0', 'U0', 'PS1', 'PS2', 'DS2']
QOP = {   # consumer-native ('qop') definitions
    'S0': dict(kind='raw', qop='enc_stages.0.pool.linear'),
    'S1': dict(kind='raw', qop='enc_stages.1.pool.linear'),
    'S2': dict(kind='raw', qop='enc_stages.2.pool.linear'),
    'PS0': dict(kind='pn_hard', qop='dec_stages.0.up.skip_geglu_dw.0', pn='dec_stages.0.up.skip_norm', ch=(0, 128)),
    'E': dict(kind='pn_plain', qop='enc_stages.0.swin.block.window_attention.to_qkv', pn='enc_stages.0.swin.block.window_norm'),
    'U0': dict(kind='pn_plain', qop='dec_stages.0.swin.block.window_attention.to_qkv', pn='dec_stages.0.swin.block.window_norm'),
}
# consumer-native codes that exist only when the consumer's skip_norm is HARD (all-hard numerics, e.g. allhard_e2e):
# PS1 / PS2 -> K78 / K910 cg_reduce Q-op input (skip_norm affine + hard clamp + 1/sA in the producer epilogue; the
# consumer's s2d(4) is a pure gather of codes and the +-64 guard is a no-op for bounds inside +-64) -> lossless.
# Usable with mode 'qop' when qop_available(); not part of the default ablation suite.
QOP_HARD = {
    'PS1': dict(kind='pn_hard', qop='dec_stages.1.up.cg_reduce', pn='dec_stages.1.up.skip_norm', ch=(0, 64), need_hard=True),
    'PS2': dict(kind='pn_hard', qop='dec_stages.2.up.cg_reduce', pn='dec_stages.2.up.skip_norm', ch=(0, 32), need_hard=True),
}
PN_EPS = 1e-3
P2_FOLD = True          # default for PS2 'qop' (K78V4_P2_FOLD=1 is the deployment build)
PS_LINEAR = 'dec_stages.2.up.linear'
PRESETS = {
    'body_cr': 'S0:qop,S1:qop,S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop',      # deployment (all-hard numerics)
    'body': 'S0:qop,S1:qop,S2:qop,PS0:qop,U0:pt,PS1:pt,PS2:pt',            # hybrid numerics (smooth skip_norm 1/2)
    'body_cheap': 'S0:qop,S2:qop,PS0:qop,U0:pt,PS1:pt',
    'all': 'E:pt,D:pt,DS2:pt,S0:qop,S1:qop,S2:qop,PS0:qop,U0:pt,PS1:pt,PS2:pt',
    'none': 'none',
}


def qop_available(name: str, P: Mapping[str, Tensor]) -> bool:
    """True if mode 'qop' is defined for boundary `name` under the current ref12_hc config / params P."""
    if name in QOP:
        return True
    if name not in QOP_HARD:
        return False
    from . import ref12_hc as H
    pn = QOP_HARD[name]['pn']
    mode = H.mode_of('pn', pn)
    if (pn + '.fold_lo') in P:
        return False
    return (mode in ('hard', 'poly') and (pn + '.hc_lo') in P) or mode == 'smooth'


def e4m3(x: Tensor) -> Tensor:
    return L.e4m3_rn(x)


def _cv(s: Tensor | float) -> Tensor:
    s = torch.as_tensor(s, dtype=torch.float32)
    return s if s.dim() == 0 else s.reshape(1, -1, 1)


def pn_affine_params(P: Mapping[str, Tensor], pn: str, ch: tuple[int, int] | None=None) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    a = torch.rsqrt(P[pn + '.running_sqmean'].float() + PN_EPS) * P[pn + '.weight'].float()
    b = P[pn + '.bias'].float()
    lo, hi = P.get(pn + '.hc_lo'), P.get(pn + '.hc_hi')
    if ch is not None:
        a, b = a[ch[0]:ch[1]], b[ch[0]:ch[1]]
        lo = lo[ch[0]:ch[1]] if lo is not None else None
        hi = hi[ch[0]:ch[1]] if hi is not None else None
    return a, b, lo, hi


def poly_k(P: Mapping[str, Tensor], pn: str, ch: tuple[int, int] | None=None) -> tuple[Tensor, Tensor]:
    """(klo, khi) [C] of a POLY pn_sat site exactly as ref12_hc.pn_sat uses them (calibrated hc_klo/hc_khi, else
    HC.poly_k * (softplus(clamp_ta/tb) + 1e-4))."""
    import torch.nn.functional as F

    from . import ref12_hc as H
    C = P[pn + '.weight'].shape[0]
    def get(k: str, t: str) -> Tensor:
        if pn + '.hc_' + k in P:
            v = P[pn + '.hc_' + k].float()
        else:
            v = H.HC.poly_k * (F.softplus(P[pn + '.clamp_' + t].float()) + 1e-4)
        v = v.reshape(-1).expand(C) if v.numel() == 1 else v.reshape(-1)
        return v[ch[0]:ch[1]] if ch is not None else v
    return get('klo', 'ta'), get('khi', 'tb')


def poly_clamp(v: Tensor, lo: Tensor, hi: Tensor, klo: Tensor, khi: Tensor) -> Tensor:
    """ref12_hc.clamp2(mode='poly') with per-channel [C] tensors on dim 1 of v (fused kernel form, ref12_hc.POLY_FORMULA)."""
    from . import ref12_hc as H
    c = lambda t: _cv(t).to(v.device)
    return H.smax_poly(H.smin_poly(v, c(hi), c(khi)), c(lo), c(klo))


def smooth_params(P: Mapping[str, Tensor], pn: str) -> dict[str, Tensor]:
    """fp32 scalars (lo, hi, tlo, thi) of a SMOOTH (sqrt) pn_sat site exactly as ref12_hc.pn_sat computes them."""
    import torch.nn.functional as F
    return dict(lo=P[pn + '.clamp_a'].float().reshape(()), hi=P[pn + '.clamp_b'].float().reshape(()),
                tlo=(F.softplus(P[pn + '.clamp_ta']) + 1e-4).float().reshape(()),
                thi=(F.softplus(P[pn + '.clamp_tb']) + 1e-4).float().reshape(()))


def smooth_clamp(v: Tensor, q: Mapping[str, Tensor]) -> Tensor:
    """ref12_hc.clamp2(mode='smooth') with the site scalars of q (bit-identical to the spec's pn_sat)."""
    from . import ref12_hc as H
    d = v.device
    return H.smax_sqrt(H.smin_sqrt(v, q['hi'].to(d), q['thi'].to(d)), q['lo'].to(d), q['tlo'].to(d))


def qop_spec(name: str, P: Mapping[str, Tensor], sA: Mapping[str, float]) -> dict[str, Any]:
    """-> dict describing the consumer-native code domain of boundary `name`."""
    if name in QOP:
        d = dict(QOP[name])
    else:
        assert qop_available(name, P), '%s qop needs a HARD or POLY, unfolded %s' % (name, QOP_HARD[name]['pn'])
        d = dict(QOP_HARD[name])
        from . import ref12_hc as H
        if H.mode_of('pn', d['pn']) == 'poly':          # hybrid_poly: consumer-ready codes of poly(skip_norm affine)
            d['kind'] = 'pn_poly'
        elif H.mode_of('pn', d['pn']) == 'smooth':      # hybrid (sqrt): consumer-ready codes of sqrt-clamp(skip_norm affine)
            d['kind'] = 'pn_smooth'
    d['sA'] = float(sA[L.act_key(d['qop'])])
    if d['kind'] in ('pn_plain', 'pn_hard', 'pn_poly', 'pn_smooth'):
        a, b, lo, hi = pn_affine_params(P, d['pn'], d.get('ch'))
        d.update(a=a, b=b)
        if d['kind'] == 'pn_smooth':
            sm = smooth_params(P, d['pn'])
            d.update(sm)
            # range of smax(smin(v, hi; thi), lo; tlo) is [lo, max(hi, lo) + tlo/2]: the consumer's +-64 guard must be a no-op
            assert max(sm['hi'].item(), sm['lo'].item()) + sm['tlo'].item() / 2 <= 64 and sm['lo'].item() >= -64,\
                '%s sqrt-clamp bounds outside +-64' % name
        elif d['kind'] == 'pn_poly':
            klo, khi = poly_k(P, d['pn'], d.get('ch'))
            d.update(lo=lo.float(), hi=hi.float(), klo=klo, khi=khi)
            # range of smax(smin(v, hi; khi), lo; klo) is [lo, hi + klo/4]: the consumer's +-64 guard must be a no-op
            assert (hi.float() + klo / 4).max().item() <= 64 and lo.min().item() >= -64, '%s poly bounds outside +-64' % name
        elif d['kind'] == 'pn_hard':
            assert lo is not None, 'PS0 qop needs a HARD skip_norm (hybrid recipe)'
            d.update(lo=lo.float(), hi=hi.float())
            if d.get('need_hard'):        # K78/K910: s2d then the +-64 guard -> must be a no-op on the clamped value
                assert hi.max().item() <= 64 and lo.min().item() >= -64, '%s skip_norm bounds outside +-64' % name
    return d


# ----------------------------------------------------------------------------- QDQ (spec side, [B,C,H] fp32)
def code_domain(name: str, T: Tensor, spec: Mapping[str, Any]) -> tuple[Tensor, Tensor | float]:
    """-> (v, s): v = value whose E4M3 codes are stored, s = scale (scalar or [C]) so that code = e4m3(v/s)."""
    mode = spec['mode']
    if mode in ('pt', 'pc', 'pc2'):
        return T, spec['scale']
    q = spec['qop']
    if q['kind'] == 'raw':
        return T, q['sA']
    a, b = _cv(q['a']).to(T.device), _cv(q['b']).to(T.device)
    if q['kind'] == 'pn_poly':        # poly sites: one fp32 fma for the affine, as the kernels (ref12_hc.POLY_FORMULA)
        from . import ref12_hc as H
        v = H.fma32_st(T.float(), a.float(), b.float())
    else:
        v = T * a + b
    if q['kind'] == 'pn_hard':
        v = torch.maximum(torch.minimum(v, _cv(q['hi']).to(T.device)), _cv(q['lo']).to(T.device))
    elif q['kind'] == 'pn_smooth':
        v = smooth_clamp(v, q)
    elif q['kind'] == 'pn_poly':
        v = poly_clamp(v, q['lo'], q['hi'], q['klo'], q['khi'])
    return v, q['sA']


def qdq(name: str, T: Tensor, spec: Mapping[str, Any] | None) -> Tensor:
    """fake-quant boundary T ([B,C,H]) -> the tensor the consumers continue with."""
    if spec is None or spec['mode'] == 'off':
        return T
    v, s = code_domain(name, T, spec)
    s = _cv(s).to(T.device) if torch.is_tensor(s) else s
    if spec['mode'] != 'qop':
        return e4m3(v / s) * s
    q = spec['qop']
    if q['kind'] == 'raw':
        return e4m3(v / s) * s
    if q['kind'] in ('pn_hard', 'pn_poly', 'pn_smooth'):   # the consumer quantises exactly clamp(affine(T))/sA -> identity
        return T
    mul, add = deq_affine(q)          # residual / other consumers: x^ = e4m3(code) * (sA/a[c]) + (-b[c]/a[c])  (1 FMA)
    return e4m3(v / s) * _cv(mul).to(T.device) + _cv(add).to(T.device)


def deq_affine(q: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
    """pn_plain qop: per-channel dequant constants of the residual value."""
    a, b = q['a'].float(), q['b'].float()
    return q['sA'] / a, -b / a


# ----------------------------------------------------------------------------- bundle configuration
def make_cfg(modes: str | Mapping[str, str], scales: Mapping[str, Mapping[str, Tensor | float]], P: Mapping[str, Tensor], sA: Mapping[str, float], p2_fold: bool | None=None) -> dict[str, dict[str, Any]]:
    """modes {name: 'pt'|'pc'|'pc2'|'qop'|'off'} (or a modes string / preset name) -> {name: spec}.
    p2_fold (None -> module default P2_FOLD): K78 P2_FOLD encode for PS2 'qop' (see module doc)."""
    if isinstance(modes, str):
        modes = parse_modes(modes)
    cfg = {}
    for n, m in modes.items():
        if m == 'off':
            continue
        spec = dict(mode=m)
        if m == 'qop':
            spec['qop'] = qop_spec(n, P, sA)
            if n == 'PS2' and spec['qop']['kind'] == 'pn_hard':
                spec['p2_fold'] = P2_FOLD if p2_fold is None else bool(p2_fold)
                spec['ps_bias'] = P[PS_LINEAR + '.bias'].float()
            elif n == 'PS2' and spec['qop']['kind'] in ('pn_poly', 'pn_smooth'):
                # P2_FOLD is modelled for the hard encode only (the spec hands K910 a value it re-clamps; a poly clamp is not
                # idempotent): poly PS2 codes = contract form e4m3(poly(skip_norm2 affine(PS2))/sA), identity in the spec.
                spec['p2_fold'] = False
        else:
            s = scales[n][m]
            spec['scale'] = torch.as_tensor(s, dtype=torch.float32).cuda() if torch.is_tensor(s) else float(s)
        cfg[n] = spec
    return cfg


def parse_modes(s: str | dict[str, str], default: str='pt') -> dict[str, str]:
    """'E:pc,S0:qop,PS1' or 'all:pt' or 'none' or a PRESETS name ('body_cr', ...) -> {name: mode}."""
    if isinstance(s, dict):
        return dict(s)
    s = PRESETS.get(s, s)
    out = {}
    for tok in filter(None, s.split(',')):
        if tok == 'none':
            continue
        n, m = (tok.split(':') + [default])[:2]
        if n == 'all':
            for b in BOUNDS:
                out[b] = m
        else:
            assert n in BOUNDS, n
            out[n] = m
    return out


# ----------------------------------------------------------------------------- K78 P2_FOLD (PS2 consumer-ready encode)
def _fma64(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """fp32 fma(a, b, c) emulated in fp64 (product exact; one fp64 rounding + one fp32 rounding)."""
    return (a.double() * b.double() + c.double()).float()


def p2_encode(spec: Mapping[str, Any], acc: Tensor, sc: Tensor) -> Tensor:
    """PS2 'qop' code-domain values z (/sA, clamped; code = e4m3(z)) in the PS layout [B,32,H*4] from the accumulator of
    dec_stages.2.up.linear (acc [B,128,H] in code units, sc [128] = sA*sW), folded (K78V4_P2_FOLD=1)."""
    q = spec['qop']
    s = q['sA']
    dev = acc.device
    o = torch.arange(acc.shape[1], device=dev)
    c = o // 4                                          # linear output o = 4c+j -> PS channel c (ref12 d2s)
    mul = (q['a'].float().to(dev) / s)[c]
    add = (q['b'].float().to(dev) / s)[c]
    lo = (q['lo'].float().to(dev) / s)[c]
    hi = (q['hi'].float().to(dev) / s)[c]
    bias = spec['ps_bias'].float().to(dev)
    sc = torch.as_tensor(sc, dtype=torch.float32, device=dev).reshape(-1)
    v = lambda t: t.view(1, -1, 1)
    sf = sc * mul                                       # fp32 product (pack: ps_s * p2sc)
    bf = _fma64(bias, mul, add)                         # std::fma(b2, p2sc, p2bi)
    d = _fma64(acc, v(sf), v(bf))
    z = torch.maximum(torch.minimum(d, v(hi)), v(lo))
    B, channels, H = z.shape
    return z.reshape(B, channels // 4, 4, H).permute(0, 1, 3, 2).reshape(B, channels // 4, H * 4)


def p2_consumer_value(spec: Mapping[str, Any], z: Tensor, T: Tensor) -> Tensor:
    """value handed to K910's spec (ref12 k9_skip2: hard skip_norm affine -> cg_reduce Q-op) that reproduces exactly the
    codes e4m3(z): T' = (e4m3(z)*sA - b)/a per channel (T where |a| ~ 0)."""
    q = spec['qop']
    a, b = _cv(q['a']).to(T.device).float(), _cv(q['b']).to(T.device).float()
    Tp = (e4m3(z) * q['sA'] - b) / a
    return torch.where(a.abs() > 1e-30, Tp, T.float())
