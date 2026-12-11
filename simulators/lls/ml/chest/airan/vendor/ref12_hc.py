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

"""ref12_hc: executable spec of the st0gelu 12-kernel model with the *hard-clamp* (HC) numerics family.

Same stage functions / boundaries / layouts as ref12.py (NCHW with W==1 dropped: [B,C,H]); only the clamp sites and the
PN affines change, selected by the global config `HC` and by which tensors are present in the parameter dict P:

clamp families (HC.<family> = 'smooth' | 'hard' | 'poly')
  pn    : _PN2d two-sided smooth sat after the PN affine (embed v4_dn, enc1/bn/dec1 norm, skip_norm x3, head direct_norm)
  guard : swin residual guard (a, b=a+softplus(gap), ta, tb), applied twice per swin block (after attn: '#attn', after FFN: '#ffn')
  gmc   : dec2 GeGLU smooth_upper_clamp(h, gmc_b, softplus(gmc_log_tau)+1e-4) (upper only, per channel)
  'smooth' = original sqrt form (V0).  'hard' = max(min(alpha*v+beta, hi), lo)  (V1 / V2).  'poly' = quadratic
  polynomial smooth min/max (V3): smin(v,b,k) = min(v,b) - k*h*h/4, h = max(k-|v-b|,0)/k ; smax(v,a,k) = max(v,a) + k*h*h/4,
  k = HC.poly_k * tau (default 2*tau: same corner deviation tau/2 as the sqrt form), FMAs only.
  Evaluated in the fused kernel form (bit-exact with the CUDA kernels): see POLY_FORMULA / smin_poly below.

per-site parameters (optional; absent -> original checkpoint bounds, alpha=1, beta=0):
  pn    : <pn>.hc_lo, <pn>.hc_hi                [C]   bounds on the PN output (alpha/beta of a fitted affine are folded into
                                                      <pn>.weight/.bias by the calibrator, so no extra tensors)
  guard : <blk>.hc_{attn,ffn}_{lo,hi,alpha,beta} [C]  (per channel, per application)
  gmc   : <ff>.hc_hi, <ff>.hc_alpha, <ff>.hc_beta [gated]
PN folding (hc_lib.fold_params): a folded PN has its affine/sat tensors removed from P and
  pn_sat   -> <pn>.fold_lo / <pn>.fold_hi [C]: y = max(min(x, fold_hi), fold_lo) on the RAW input (affine moved into the consumer GEMM)
  pn_plain -> <pn>.folded (scalar marker): identity (affine moved into to_qkv / FFN first layer weights+bias)
  the consumer weights/biases in P are already the folded ones (to_qkv gains a '.bias').
"""
from __future__ import annotations

import math
import types
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

PN_EPS = 1e-3
LIM = 64.0
HC = types.SimpleNamespace(pn='smooth', guard='smooth', gmc='smooth', tanh='tanh', poly_k=2.0, site={})   # site: {site: mode} overrides


def configure(variant: str | None=None, **fam: str | float | dict[str, str]) -> None:
    """variant: 'v0' (all smooth) | 'hard' (all hard) | 'poly' (all poly); fam overrides per family."""
    if variant is not None:
        m = {'v0': 'smooth', 'smooth': 'smooth', 'hard': 'hard', 'v1': 'hard', 'v2': 'hard', 'poly': 'poly', 'v3': 'poly'}[variant]
        HC.pn = HC.guard = HC.gmc = m
        if variant in ('v0', 'smooth'):
            HC.tanh = 'tanh'
            HC.site = {}
            HC.poly_k = 2.0
    for k, v in fam.items():
        setattr(HC, k, v)


def _c(x: Tensor, lo: Tensor | float=-LIM, hi: Tensor | float=LIM) -> Tensor:
    return x.clamp(lo, hi)


def softclamp(x: Tensor, beta: Tensor) -> Tensor:
    bf = beta.abs().float().view(1, -1, 1) + 1e-4
    xf = x.float().clamp(-LIM, LIM)
    if HC.tanh == 'hard':
        y = torch.minimum(torch.maximum(xf, -bf), bf)
    else:
        y = bf * torch.tanh(xf / bf)
    return y.to(x.dtype)


def gelu_ap(x: Tensor) -> Tensor:
    y = x.clamp(-2, 2)
    return x * (0.5 + y * (61.0 / 4.0 / 37.0 - 3.0 / 37.0 * y.abs()))


def selfgate(x: Tensor) -> Tensor:
    return x * torch.clamp((x + 3.0) / 6.0, 0.0, 1.0)


# ----------------------------------------------------------------------------- clamp primitives
def smin_sqrt(v: Tensor, b: Tensor | float, t: Tensor | float) -> Tensor:
    return 0.5 * (v + b - torch.sqrt((v - b) ** 2 + t * t))


def smax_sqrt(v: Tensor, a: Tensor | float, t: Tensor | float) -> Tensor:
    return 0.5 * (v + a + torch.sqrt((v - a) ** 2 + t * t))


# ----------------------------------------------------------------------------- poly (fused kernel form = spec, all kernels)
# POLY FORMULA (bit-exact contract with the CUDA kernels G1/G4/K78/G2 v6; fp32, round-to-nearest-even, ops in this order):
#   smin(v, b, k): d = v - b; t = k - |d|; t = max(t, 0); m = min(v, b); u = t * t; y = fma(-u, c, m)    (single rounding)
#   smax(v, a, k): d = v - a; t = k - |d|; t = max(t, 0); m = max(v, a); u = t * t; y = fma( u, c, m)
#   c = fp32_RN(0.25 / k) evaluated in float64 from the fp32 k;  clamp = smax(smin(v, hi, khi), lo, klo)
# (= min(v,b) - k*h*h/4, h = max(k-|v-b|,0)/k in exact arithmetic; the previous unfused/divided form differs by a few ulp.)
# Power-of-two scalings of (v, b, a, k) commute exactly with the formula (kernels fold 1/sA or the GeGLU range S into the constants).
POLY_FORMULA = ('fp32 RN: d=v-b; t=k-|d|; t=max(t,0); m=min(v,b) [smax: max(v,a)]; u=t*t; y=fma(-u,c,m) [smax: fma(u,c,m)], '
                'single-rounding fma; c=fp32_RN(0.25/k) from float64; clamp=smax(smin(v,hi,khi),lo,klo)')


def fma32(a: Tensor | float, b: Tensor | float, c: Tensor | float) -> Tensor:
    """fp32 fma(a, b, c) with ONE rounding (bit-exact to CUDA __fmaf_rn / std::fmaf) for finite fp32 inputs and a finite result:
    the fp64 product is exact (24 + 24 bits), the fp64 sum is made round-to-odd with its exact TwoSum residual (sticky bit), and
    round-to-odd to 53 bits followed by RN to 24 bits equals RN of the exact value (Boldo & Melquiond)."""
    device = next((t.device for t in (a, b, c) if torch.is_tensor(t)), None)
    a, b, c = torch.broadcast_tensors(*[t if torch.is_tensor(t) else torch.tensor(float(t), device=device) for t in (a, b, c)])
    p = a.double() * b.double()
    cc = c.double()
    s = p + cc
    bb = s - p
    e = (p - (s - bb)) + (cc - bb)                     # exact: s + e == p + cc
    s = s.contiguous()
    even = (s.view(torch.int64) & 1) == 0
    adj = (e != 0) & even
    if bool(adj.any()):
        s = torch.where(adj, torch.nextafter(s, torch.where(e > 0, torch.full_like(s, math.inf), torch.full_like(s, -math.inf))), s)
    return s.float()


def fma32_st(a: Tensor | float, b: Tensor | float, c: Tensor | float) -> Tensor:
    """Single-rounded fp32 FMA for the inference spec."""
    with torch.no_grad():
        return fma32(a, b, c)


def poly_c(k: Tensor | float) -> Tensor:
    """c = fp32_RN(0.25 / k), evaluated in float64 from the fp32 k; k <= 0 -> 0 (hard clamp, as the MXKN kernels)."""
    k = k if torch.is_tensor(k) else torch.tensor(float(k))
    kd = k.detach().float().double()
    return torch.where(kd > 0, 0.25 / torch.where(kd > 0, kd, torch.ones_like(kd)), torch.zeros_like(kd)).float()


def _poly(v: Tensor, b: Tensor | float, k: Tensor | float, upper: bool) -> Tensor:
    v = v.float()
    b = b.to(v.device).float() if torch.is_tensor(b) else torch.tensor(float(b), device=v.device)
    k = k.to(v.device).float() if torch.is_tensor(k) else torch.tensor(float(k), device=v.device)
    t = torch.clamp(k - (v - b).abs(), min=0.0)
    u = t * t
    m = torch.minimum(v, b) if upper else torch.maximum(v, b)
    with torch.no_grad():
        y = fma32(-u if upper else u, poly_c(k), m)    # the exact forward value
    return y


def smin_poly(v: Tensor, b: Tensor | float, k: Tensor | float) -> Tensor:
    return _poly(v, b, k, True)


def smax_poly(v: Tensor, a: Tensor | float, k: Tensor | float) -> Tensor:
    return _poly(v, a, k, False)


def clamp2(v: Tensor, mode: str, lo: Tensor, hi: Tensor, tlo: Tensor | float, thi: Tensor | float, alpha: Tensor | None=None, beta: Tensor | None=None, klo: Tensor | None=None, khi: Tensor | None=None) -> Tensor:
    """two-sided clamp, upper side first (as the model).  lo/hi/t*/k* broadcastable to v."""
    if mode == 'smooth':
        return smax_sqrt(smin_sqrt(v, hi, thi), lo, tlo)
    if mode == 'poly':
        khi = HC.poly_k * thi if khi is None else khi
        klo = HC.poly_k * tlo if klo is None else klo
        return smax_poly(smin_poly(v, hi, khi), lo, klo)
    if alpha is not None:
        v = v * alpha + beta
    return torch.maximum(torch.minimum(v, hi), lo)


def mode_of(fam: str, site: str) -> str:
    return HC.site.get(site, getattr(HC, fam))


def _hc(P: Mapping[str, Tensor], p: str, key: str, cdim: int, default: Tensor | None) -> Tensor | None:
    """per-site calibrated tensor p+key (used by 'hard' / calibrated 'poly' only)."""
    return _ch(P[p + key], cdim, 3) if p + key in P else default


def _ch(t: Tensor | float, cdim: int, nd: int) -> Tensor:
    t = t.float() if torch.is_tensor(t) else torch.tensor(float(t))
    if t.dim() == 0:
        return t
    shp = [1] * nd
    shp[cdim] = -1
    return t.reshape(shp)


# ----------------------------------------------------------------------------- norms
def pn_affine(x: Tensor, P: Mapping[str, Tensor], pfx: str) -> Tensor:
    sq = P[pfx + '.running_sqmean']
    w, b = P[pfx + '.weight'], P[pfx + '.bias']
    return x * (torch.rsqrt(sq + PN_EPS) * w).view(1, -1, 1) + b.view(1, -1, 1)


def pn_sat(x: Tensor, P: Mapping[str, Tensor], pfx: str, sat: bool=True) -> Tensor:
    """_PN2d eval: per-channel affine of running sqmean + 2-sided clamp (family 'pn'); folded form if <pfx>.fold_lo exists."""
    if pfx + '.fold_lo' in P:
        lo, hi = _ch(P[pfx + '.fold_lo'], 1, 3), _ch(P[pfx + '.fold_hi'], 1, 3)
        y = torch.maximum(torch.minimum(x, hi), lo)
        return y
    mode = mode_of('pn', pfx) if sat else None
    if mode == 'poly':                # poly sites: the affine is one fp32 fma, as in the kernels: fma(x, s, b), s = rsqrt(sq+eps)*w
        sq, w, bb = P[pfx + '.running_sqmean'], P[pfx + '.weight'], P[pfx + '.bias']
        v = fma32_st(x.float(), (torch.rsqrt(sq + PN_EPS) * w).view(1, -1, 1).float(), bb.view(1, -1, 1).float())
    else:
        v = pn_affine(x, P, pfx)
    if sat:
        tb = F.softplus(P[pfx + '.clamp_tb']) + 1e-4
        ta = F.softplus(P[pfx + '.clamp_ta']) + 1e-4
        lo, hi = P[pfx + '.clamp_a'], P[pfx + '.clamp_b']
        p = pfx + '.hc_'
        if mode != 'smooth':          # calibrated tensors (if any) replace the checkpoint bounds
            lo, hi = _hc(P, p, 'lo', 1, lo), _hc(P, p, 'hi', 1, hi)
        y = clamp2(v, mode, lo, hi, ta, tb, klo=_hc(P, p, 'klo', 1, None), khi=_hc(P, p, 'khi', 1, None))
        v = y
    return v


def pn_plain(x_blc: Tensor, P: Mapping[str, Tensor], pfx: str) -> Tensor:
    """tiny_swin.PowerNorm on [..., C] (swin window_norm / ff_norm); identity when folded."""
    if pfx + '.folded' in P:
        return x_blc
    sq = P[pfx + '.running_sqmean']
    return x_blc * torch.rsqrt(sq + PN_EPS) * P[pfx + '.weight'] + P[pfx + '.bias']


def guard(v: Tensor, P: Mapping[str, Tensor], blk: str, which: str) -> Tensor:
    """swin residual guard. which: 'attn' | 'ffn'.  v [B,H,C]."""
    a = P[blk + '.clamp_a']
    b = a + F.softplus(P[blk + '.clamp_gap'])
    ta = F.softplus(P[blk + '.clamp_ta']) + 1e-4
    tb = F.softplus(P[blk + '.clamp_tb']) + 1e-4
    site = blk + '#' + which
    mode = mode_of('guard', site)
    p = blk + '.hc_' + which + '_'
    al = be = klo = khi = None
    if mode != 'smooth':
        a, b = _hc(P, p, 'lo', -1, a), _hc(P, p, 'hi', -1, b)
        al, be = _hc(P, p, 'alpha', -1, None), _hc(P, p, 'beta', -1, None)
        klo, khi = _hc(P, p, 'klo', -1, None), _hc(P, p, 'khi', -1, None)
    vf = v.float()
    y = clamp2(vf, mode, a, b, ta, tb, al, be, klo, khi)
    return y.to(v.dtype)


def gmc(h: Tensor, P: Mapping[str, Tensor], ff: str) -> Tensor:
    """dec2 GeGLU upper clamp; h [B,H,gated]."""
    tau = F.softplus(P[ff + '.gmc_log_tau'].float()) + 1e-4
    bb = P[ff + '.gmc_b']
    mode = mode_of('gmc', ff)
    if mode != 'smooth':
        bb = P.get(ff + '.hc_hi', bb)
    if mode == 'smooth':
        y = smin_sqrt(h, bb, tau)
    elif mode == 'poly':
        y = smin_poly(h, bb, P.get(ff + '.hc_khi', HC.poly_k * tau))
    else:
        hv = h
        if ff + '.hc_alpha' in P:
            hv = h * P[ff + '.hc_alpha'] + P[ff + '.hc_beta']
        y = torch.minimum(hv, bb)
    return y


# ----------------------------------------------------------------------------- GEMM-ish ops (as ref12)
def blockdense(x: Tensor, W: Tensor, bias: Tensor, dil: int=1, pad: int | None=None) -> Tensor:
    B, C, H = x.shape
    k, g, blk, ob = W.shape
    p = (k // 2) * dil if pad is None else pad
    xp = F.pad(x.unsqueeze(-1), (0, 0, p, p), mode='replicate')
    q = F.unfold(xp, kernel_size=(k, 1), dilation=(dil, 1))
    M = q.shape[-1]
    q = q.reshape(B, C, k, M).reshape(B, g, blk, k, M).permute(0, 4, 3, 1, 2)
    y = torch.einsum('bmtgc,tgcn->bmgn', q.float(), W.float())
    y = y.reshape(B, M, g * ob) + bias.float()
    return y.to(x.dtype).permute(0, 2, 1)


def pw(x: Tensor, W: Tensor, b: Tensor) -> Tensor:
    W = W.reshape(W.shape[0], W.shape[1])
    return torch.einsum('oi,bih->boh', W, x) + b.view(1, -1, 1)


def conv_f(x: Tensor, W: Tensor, b: Tensor, groups: int=1, pad_mode: str='zeros') -> Tensor:
    k = W.shape[2]
    xx = x.unsqueeze(-1)
    if pad_mode == 'replicate':
        xx = F.pad(xx, (0, 0, k // 2, k // 2), mode='replicate')
        return F.conv2d(xx, W, b, groups=groups).squeeze(-1)
    return F.conv2d(xx, W, b, padding=(k // 2, 0), groups=groups).squeeze(-1)


def s2d(x: Tensor, f: int) -> Tensor:
    B, C, H = x.shape
    return x.reshape(B, C, H // f, f).permute(0, 1, 3, 2).reshape(B, C * f, H // f)


def d2s(x: Tensor, f: int) -> Tensor:
    B, CF, H = x.shape
    C = CF // f
    return x.reshape(B, C, f, H).permute(0, 1, 3, 2).reshape(B, C, H * f)


def exp_approx(s: Tensor) -> Tensor:
    s = s.half()
    t = s * 0.044921875 + 1.30078125
    t = t.clamp(1.03125, 1.5693359375)
    bits = t.view(torch.int16)
    return ((bits - 15360) << 5).view(torch.float16)


def _skip_s2d(x: Tensor, P: Mapping[str, Tensor], pn: str) -> Tensor:
    """s2d(4) then the +-64 guard; the guard is a no-op after a hard clamp with bounds inside +-64 (folded form drops it)."""
    x = s2d(x, 4)
    return x if pn + '.fold_lo' in P else _c(x)


def k11_head(DS2: Tensor, E: Tensor, D: Tensor, P: Mapping[str, Tensor]) -> Tensor:
    pfx = 'embed_skip_feat'
    x = DS2 + P[pfx + '.direct_scale'].view(1, -1, 1) * E
    x = pn_sat(x, P, pfx + '.direct_norm._pw')          # followed by exact GELU: not foldable, hard clamp only
    x = F.gelu(x)
    h2 = pw(x, P['split_ffr.head_2x.weight'], P['split_ffr.head_2x.bias'])
    cat = torch.cat([D, h2], dim=1)
    v = conv_f(cat, P['split_ffr.fuse_v.weight'], P['split_ffr.fuse_v.bias'], pad_mode='replicate')
    g = conv_f(cat, P['split_ffr.fuse_g.weight'], P['split_ffr.fuse_g.bias'], pad_mode='replicate')
    o = v * gelu_ap(g)
    y = pw(o, P['split_ffr.up.linear.weight'], P['split_ffr.up.linear.bias'])
    return d2s(y, 2)
