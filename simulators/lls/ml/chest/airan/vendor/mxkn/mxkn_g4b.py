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

"""Kernel-faithful mx2c final decoder stages and channel-estimation head."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

from . import mxkn_lib as L
from .mxkn_lib import EN, _valid

f32 = np.float32
TINY = 2.0 ** -126



# ----------------------------------------------------------------------------- elementwise (fp64 carriers)
def ftz(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x.abs() < TINY, torch.copysign(torch.zeros_like(x), x), x)

def fadd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(L.rn32(a + b))

def fsub(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(L.rn32(a - b))

def fmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(L.rn32(a * b))

def ffma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return ftz(L.fma32(a, b, c))

def hadd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return L.rn16(a + b)

def hmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return L.rn16(a * b)

def hfma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return L.rn16(a * b + c)

def c64(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-64.0, 64.0)

def smin_p(v: torch.Tensor, b: torch.Tensor, k: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """v6 smin_poly (fp32): t = max(k - |v - b|, 0); fma(-(t*t), c, min(v, b))"""
    t = torch.clamp_min(fsub(k, fsub(v, b).abs()), 0.0)
    return ffma(-fmul(t, t), c, torch.minimum(v, b))

def smax_p(v: torch.Tensor, a: torch.Tensor, k: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    t = torch.clamp_min(fsub(k, fsub(v, a).abs()), 0.0)
    return ffma(fmul(t, t), c, torch.maximum(v, a))

def clamp_p(v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, klo: torch.Tensor, khi: torch.Tensor, clo: torch.Tensor, chi: torch.Tensor) -> torch.Tensor:
    return smax_p(smin_p(v, hi, khi, chi), lo, klo, clo)

def hsub(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return L.rn16(a - b)

def smin_h2(v: torch.Tensor, b: torch.Tensor, k: torch.Tensor, nc: torch.Tensor) -> torch.Tensor:
    """mx_g4b smin_h2 (fp16 RN per op): t = max(k - |v - b|, 0); y = fma(t*t, -c, min(v, b))"""
    t = torch.clamp_min(hsub(k, hsub(v, b).abs()), 0.0)
    return hfma(hmul(t, t), nc, torch.minimum(v, b))

def smax_h2(v: torch.Tensor, a: torch.Tensor, k: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    t = torch.clamp_min(hsub(k, hsub(v, a).abs()), 0.0)
    return hfma(hmul(t, t), c, torch.maximum(v, a))

def clamp_h2(v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, klo: torch.Tensor, khi: torch.Tensor, clo: torch.Tensor, nchi: torch.Tensor) -> torch.Tensor:
    return smax_h2(smin_h2(v, hi, khi, nchi), lo, klo, clo)

def sqrt_ax(q: torch.Tensor) -> torch.Tensor:
    """sqrt.approx.ftz.f32 (kernel sqrt_ax), same instruction via mxkn_lib.prim"""
    return ftz(L.prim('sqrt_approx_ftz', ftz(q)))

def smin_sq(v: torch.Tensor, b: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    """mx_g4b smin_sq (fp32 RN, spec op order): d = v - b; r = sqrt(d*d + t2); y = 0.5 * ((v + b) - r)  [SQ6: fma form]"""
    d = fsub(v, b)
    r = sqrt_ax(fadd(fmul(d, d), t2))
    return ffma(torch.full_like(v, -0.5), r, ffma(torch.full_like(v, 0.5), v, 0.5 * b))

def smax_sq(v: torch.Tensor, a: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    d = fsub(v, a)
    r = sqrt_ax(fadd(fmul(d, d), t2))
    return ffma(torch.full_like(v, 0.5), r, ffma(torch.full_like(v, 0.5), v, 0.5 * a))

def clamp_sq(v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, tlo2: torch.Tensor, thi2: torch.Tensor) -> torch.Tensor:
    return smax_sq(smin_sq(v, hi, thi2), lo, tlo2)

def exp_trick(s: torch.Tensor) -> torch.Tensor:
    t = hadd(hmul(s, torch.full_like(s, 0.044921875)), torch.full_like(s, 1.30078125))
    t = t.clamp(1.03125, 1.5693359375)
    bits = t.half().view(torch.int16).int()
    return ((bits - 15360) << 5).short().view(torch.float16).double()

def gelu_poly(x: torch.Tensor) -> torch.Tensor:
    """k11o_detail::gelu_poly (fp32 FFMA chain)"""
    u = fmul(x, x)
    cs = [6.46018299e-11, -6.0249247e-9, 2.47944118e-7, -6.0093853e-6, 9.71599795e-5, -1.12938692e-3, 9.87781433e-3, -6.64276264e-2,
          0.398935329]
    p = torch.full_like(x, float(f32(cs[0])))
    for c in cs[1:]:
        p = ffma(p, u, torch.full_like(x, float(f32(c))))
    return ffma(u, p, fmul(torch.full_like(x, 0.5), x))

def mma(acc: torch.Tensor, A: torch.Tensor, Bm: torch.Tensor, kind: str, acc_type: str) -> torch.Tensor:
    return L.mma_step(acc, A, Bm, kind, acc_type)

def chain(A: torch.Tensor, Bm: torch.Tensor, steps: Sequence[Sequence[int] | torch.Tensor], kind: str, acc_type: str, acc0: torch.Tensor) -> torch.Tensor:
    """A [..., M, K], Bm [K, N]; steps = list of K index lists in chain order; acc0 [..., M, N]"""
    acc = acc0
    for s in steps:
        s = torch.as_tensor(s, device=A.device)
        acc = L.mma_step(acc, A[..., s], Bm[s, :], kind, acc_type)
    return acc



# ----------------------------------------------------------------------------- host pack (mirrors mx_g4b_pack / pack_attn / k11_hc_pack)
def _np(P: dict[str, torch.Tensor], k: str) -> np.ndarray:
    return P[k].detach().cpu().numpy()

def _val(P: dict[str, torch.Tensor], n: str, c: int) -> np.float32:
    a = _np(P, n).reshape(-1)
    return a[c] if a.size > 1 else a[0]

def _opt(P: dict[str, torch.Tensor], n: str, c: int, d: float | np.float32) -> np.float32:
    return f32(_val(P, n, c)) if n in P else f32(d)

def softplusf(x: float | np.float32) -> np.float32:
    x = f32(x)
    return x if x > 20 else f32(np.log1p(np.exp(x)))   # host std::log1p(std::exp(float)) in float

def sp(x: float | np.float32) -> np.float32:
    return f32(softplusf(x) + f32(1e-4))

def poly_c(k: float | np.float32) -> np.float32:
    k = f32(k)
    return f32(0.0) if k <= 0 else f32(0.25 / np.float64(k))

def pick_pow2(s: ArrayLike) -> np.float32:
    mn = f32(np.abs(np.asarray(s, f32)).min())
    P = f32(1.0)
    while f32(mn * P) < f32(6.103515625e-05):
        P = f32(P * f32(2.0))
    return P

def site_modes(config: Mapping[str, Any]) -> str:
    """Resolve the common G4 family from the model configuration."""
    up, blk = 'dec_stages.2.up', 'dec_stages.2.swin.block'
    sites = [(up + '.skip_norm', 'pn'), (blk + '#attn', 'guard'),
             (blk + '#ffn', 'guard'), (blk + '.feed_forward', 'gmc')]
    modes = set()
    for site, family in sites:
        mode = config.get('site', {}).get(site, config.get(family, 'smooth'))
        mode = 'sqrt' if mode == 'smooth' else mode
        if mode not in ('poly', 'sqrt'):
            raise ValueError('mx_g4b: clamp mode %s at %s (poly or smooth / sqrt only)' % (mode, site))
        modes.add(mode)
    if len(modes) != 1:
        raise ValueError('mx_g4b: mixed poly / sqrt G4 sites')
    return modes.pop()

def pack(P: dict[str, torch.Tensor], dev: torch.device | str='cuda', clamp: str='poly') -> dict[str, Any]:
    'Pack mx2c constants, with half2 polynomial clamps at skip_norm2 and GMC.'
    up, pfx = 'dec_stages.2.up', 'dec_stages.2.swin'
    blk = pfx + '.block'
    ff, pn, wa = blk + '.feed_forward', up + '.skip_norm', blk + '.window_attention'
    T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64)).to(dev)
    H16 = lambda a: L.rn16(torch.as_tensor(np.asarray(a, dtype=f32)).double()).to(dev)
    C = dict(sq=clamp == 'sqrt')

    def qop(name: str) -> dict[str, Any]:
        return dict(w=_np(P, name + '.weight_q'), sw=_np(P, name + '.weight_scale').astype(f32),
                    b=_np(P, name + '.bias').astype(f32) if (name + '.bias') in P else None,
                    sA=f32(_np(P, name + '.act_scale').reshape(-1)[0]))
    ffn_sa = f32(1.0)
    qkv, out = qop(wa + '.to_qkv'), qop(wa + '.to_out')
    sq1, w1, b1 = (_np(P, blk + '.window_norm.' + k).astype(f32) for k in ('running_sqmean', 'weight', 'bias'))
    sq2, w2, b2 = (_np(P, blk + '.ff_norm.' + k).astype(f32) for k in ('running_sqmean', 'weight', 'bias'))
    n1s = (f32(1.0) / np.sqrt(sq1 + f32(1e-3)) * w1) / qkv['sA']
    n1b = b1 / qkv['sA']
    n2s = (f32(1.0) / np.sqrt(sq2 + f32(1e-3)) * w2) / ffn_sa
    n2b = b2 / ffn_sa
    C['n1s'], C['n1b'], C['n2s'], C['n2b'] = H16(n1s), H16(n1b), H16(n2s), H16(n2b)
    pack_attn8(P, C, qkv, out, wa, dev, H16)
    ri = _np(P, wa + '.relative_indices').astype(np.int64)
    pe = _np(P, wa + '.pos_embedding').astype(f32).reshape(2, 31)
    ab = []
    for h in range(2):
        bias = pe[h][ri[..., 0]]
        mx = f32(max(f32(0.0), bias.max()))
        ab.append((bias - mx).astype(f32))
    C['abias'] = H16(np.stack(ab))                                        # [2][16][16]
    _pack_rest(P, C, H16, T, ff, pn, blk, up)
    return C

def pack_attn8(P: dict[str, torch.Tensor], C: dict[str, Any], qkv: dict[str, Any], out: dict[str, Any], wa: str, dev: torch.device | str, H16: Callable[[ArrayLike], torch.Tensor]) -> None:
    qs = _np(P, wa + '.query_scale').reshape(-1).astype(f32)
    sq = (qkv['sA'] * qkv['sw']).astype(f32)
    Pk, Pv = pick_pow2(sq[32:64]), pick_pow2(sq[64:96])
    sq = sq.copy()
    for o in range(32):
        sq[o] = f32(sq[o] * f32(qs[o // 16] / Pk))
    sq[32:64] = sq[32:64] * Pk
    sq[64:96] = sq[64:96] * Pv
    C['sqkv'] = H16(sq)                                                   # [96] fp16 epilogue scales (Q, K; V^T rows)
    C['wqkv'] = L.e4m3_from_codes(torch.as_tensor(qkv['w']).contiguous()).to(dev)    # [96][32] codes values
    C['out_inv_sa'] = float(f32(f32(1.0) / f32(out['sA'] * Pv)))
    C['wout'] = L.e4m3_from_codes(torch.as_tensor(out['w']).contiguous()).to(dev)    # [32 out][32 in]
    so = (out['sA'] * out['sw']).astype(f32)
    Po = pick_pow2(so)
    C['eo_s'], C['eo_b'], C['ipo'] = H16(so * Po), H16(out['b'] * Po), H16(f32(1.0) / Po)

def _pack_rest(P: dict[str, torch.Tensor], C: dict[str, Any], H16: Callable[[ArrayLike], torch.Tensor], T: Callable[[ArrayLike], torch.Tensor], ff: str, pn: str, blk: str, up: str) -> dict[str, Any]:
    # ---- FFN
    S = f32(1.0)
    C['wv'] = H16(_np(P, ff + '.value_proj.weight').astype(f32).T.copy())   # [32 in][64 out]
    C['wg'] = H16(_np(P, ff + '.gate_proj.weight').astype(f32).T.copy())
    C['bv'], C['bg'] = H16(_np(P, ff + '.value_proj.bias')), H16(_np(P, ff + '.gate_proj.bias'))
    C['w2'] = H16(_np(P, ff + '.fc2.weight').astype(f32).T.copy())          # [64 in][32 out]
    C['b2'] = H16(_np(P, ff + '.fc2.bias'))
    Pvf = Pg = f32(1.0)
    R = f32(1.0)
    C['gk0'] = H16(f32(f32(0.5) * R) / Pg)
    C['gk1'] = H16(f32(f32(f32(61.0) / f32(148.0)) * R) / f32(Pg * Pg))
    C['gk2'] = H16(f32(f32(-f32(3.0) / f32(37.0)) * R) / f32(f32(Pg * Pg) * Pg))
    C['limv'], C['limg64'], C['limg2'] = H16(f32(64.0) * Pvf), H16(f32(64.0) * Pg), H16(f32(2.0) * Pg)
    C['limh'], C['negS64'] = H16(f32(64.0) * S), H16(f32(-64.0) * S)
    g_hi = np.array([f32(S * _opt(P, ff + '.hc_hi', c, _val(P, ff + '.gmc_b', c))) for c in range(64)], f32)
    g_k = np.array([f32(S * _opt(P, ff + '.hc_khi', c, f32(2.0) * sp(_val(P, ff + '.gmc_log_tau', c)))) for c in range(64)], f32)
    g_c = np.array([poly_c(k) for k in g_k], f32)
    C['gmch'] = (H16(g_hi), H16(g_k), -H16(g_c))
    a = f32(_val(P, blk + '.clamp_a', 0))
    bnd = f32(a + softplusf(_val(P, blk + '.clamp_gap', 0)))
    ta, tb = sp(_val(P, blk + '.clamp_ta', 0)), sp(_val(P, blk + '.clamp_tb', 0))
    for (gi, wn) in ((0, 'attn'), (1, 'ffn')):
        pf = blk + '.hc_' + wn + '_'
        lo = np.array([_opt(P, pf + 'lo', c, a) for c in range(32)], f32)
        hi = np.array([_opt(P, pf + 'hi', c, bnd) for c in range(32)], f32)
        kl = np.array([_opt(P, pf + 'klo', c, f32(2.0) * ta) for c in range(32)], f32)
        kh = np.array([_opt(P, pf + 'khi', c, f32(2.0) * tb) for c in range(32)], f32)
        cl, chh = np.array([poly_c(k) for k in kl], f32), np.array([poly_c(k) for k in kh], f32)
        C['g%d' % gi] = (T(lo), T(hi), T(kl), T(kh), T(cl), T(chh))
    inv = 1.0
    s0 = dict(s=[], b=[], lo=[], hi=[], klo=[], khi=[])
    for c in range(32):
        cc = 32 + c
        s = f32(f32(f32(1.0) / np.sqrt(f32(_val(P, pn + '.running_sqmean', cc)) + f32(1e-3))) * f32(_val(P, pn + '.weight', cc)))
        s0['s'].append(f32(np.float64(s) * inv))
        s0['b'].append(f32(np.float64(f32(_val(P, pn + '.bias', cc))) * inv))
        lo = _opt(P, pn + '.hc_lo', cc, _val(P, pn + '.clamp_a', cc))
        hi = _opt(P, pn + '.hc_hi', cc, _val(P, pn + '.clamp_b', cc))
        klo = _opt(P, pn + '.hc_klo', cc, f32(2.0) * sp(_val(P, pn + '.clamp_ta', cc)))
        khi = _opt(P, pn + '.hc_khi', cc, f32(2.0) * sp(_val(P, pn + '.clamp_tb', cc)))
        for k_, v_ in (('lo', lo), ('hi', hi), ('klo', klo), ('khi', khi)):
            s0[k_].append(f32(np.float64(v_) * inv))
    C['s0h'] = {k: H16(np.array(v, f32)) for k, v in s0.items()}
    C['s0h']['clo'] = H16(np.array([poly_c(k) for k in s0['klo']], f32))
    C['s0h']['nchi'] = -H16(np.array([poly_c(k) for k in s0['khi']], f32))
    if C['sq']:
        sq_ = lambda n, c: f32(_val(P, n, c))
        a_ = [f32(f32(f32(1.0) / np.sqrt(f32(_val(P, pn + '.running_sqmean', 32 + c)) + f32(1e-3))) * f32(_val(P, pn + '.weight', 32 + c)))
              for c in range(32)]
        C['s0q'] = dict(a=T(np.array(a_, f32)), b=T(np.array([sq_(pn + '.bias', 32 + c) for c in range(32)], f32)), lo=T(np.array([sq_(pn + '.sm_lo', 32 + c) for c in range(32)], f32)), hi=T(np.array([sq_(pn + '.sm_hi', 32 + c) for c in range(32)], f32)), tlo2=T(np.array([f32(sq_(pn + '.sm_tlo', 32 + c) * sq_(pn + '.sm_tlo', 32 + c)) for c in range(32)], f32)), thi2=T(np.array([f32(sq_(pn + '.sm_thi', 32 + c) * sq_(pn + '.sm_thi', 32 + c)) for c in range(32)], f32)), inv=float(f32(1.0)))
        for gi, wn in ((0, 'attn'), (1, 'ffn')):
            pf = blk + '.sm_' + wn + '_'
            C['g%dq' % gi] = tuple(T(np.array([f32(sq_(pf + k_, c) * sq_(pf + k_, c)) if sqr else sq_(pf + k_, c) for c in range(32)], f32))
                                   for k_, sqr in (('lo', 0), ('hi', 0), ('tlo', 1), ('thi', 1)))
        ts = [f32(S * sq_(ff + '.sm_thi', c)) for c in range(64)]
        C['gmcq'] = (T(np.array([f32(S * sq_(ff + '.sm_hi', c)) for c in range(64)], f32)), T(np.array([f32(t * t) for t in ts], f32)))
    C['wr'] = H16(_np(P, up + '.cg_reduce.weight').astype(f32))      # [15][16 g][16 cch][2]
    C['br'] = T(_np(P, up + '.cg_reduce.bias').astype(f32))
    C['wp'] = H16(_np(P, up + '.cg_pw.weight').astype(f32).reshape(32, 32).T.copy())   # [in][out]
    C['bp'] = T(_np(P, up + '.cg_pw.bias').astype(f32))
    C['we'] = H16(_np(P, up + '.cg_expand.weight').astype(f32).reshape(3, 32, 128))   # [tap][in][out]
    C['be'] = T(_np(P, up + '.cg_expand.bias').astype(f32))
    # ---- K11 head (k11_hc_pack)
    hn = 'embed_skip_feat.direct_norm._pw.'
    sqh = _np(P, hn + 'running_sqmean').astype(np.float64)
    ps = (np.float64(1.0) / np.sqrt(sqh + 1e-3)).astype(f32) * _np(P, hn + 'weight').astype(f32)
    sps = _np(P, 'embed_skip_feat.direct_scale').reshape(-1).astype(f32) * ps
    C['hd'] = dict(ps=H16(ps), sps=H16(sps), pb=H16(_np(P, hn + 'bias')), lo=H16(_np(P, hn + 'hc_lo')), hi=H16(_np(P, hn + 'hc_hi')))
    C['hw'] = H16(_np(P, 'split_ffr.head_2x.weight').reshape(16, 32).T.copy())
    C['hb'] = H16(_np(P, 'split_ffr.head_2x.bias'))
    for nm in ('fuse_v', 'fuse_g'):
        fw = _np(P, 'split_ffr.%s.weight' % nm).reshape(16, 32, 5)
        C[nm] = H16(fw.transpose(2, 1, 0).reshape(160, 16).copy())
        C[nm + '_b'] = H16(_np(P, 'split_ffr.%s.bias' % nm))
    C['uw'] = H16(_np(P, 'split_ffr.up.linear.weight').reshape(16, 16).T.copy())
    C['ub'] = H16(_np(P, 'split_ffr.up.linear.bias'))
    C['v3_37'] = H16(f32(3.0) / f32(37.0))
    C['v61'] = H16(f32(61.0) / f32(148.0))
    return C

def s0_skipnorm(S0: torch.Tensor, C: dict[str, Any]) -> torch.Tensor:
    if C['sq']:   # v = x*a + b (mul, add), sqrt clamp (fp32); FP8 K9: * 1/sA (exact pow2) before e4m3
        s = C['s0q']
        y = clamp_sq(fadd(fmul(S0, s['a']), s['b']), s['lo'], s['hi'], s['tlo2'], s['thi2'])
        return y
    s = C['s0h']
    v = hfma(S0, s['s'], s['b'])
    return clamp_h2(v, s['lo'], s['hi'], s['klo'], s['khi'], s['clo'], s['nchi'])

def k9_r(PS2h: torch.Tensor, S0: torch.Tensor, C: dict[str, Any]) -> torch.Tensor:
    'K9 cg_reduce output R fp16 [b,L0/4,32], with channel index 2g+n.'
    b, L0, _ = S0.shape
    L1 = L0 // 4
    dev = S0.device
    X = torch.cat([PS2h, L.rn16(s0_skipnorm(S0, C))], -1)            # [b][L0][64]
    Xs = X.reshape(b, L1, 4, 64).permute(0, 1, 3, 2).reshape(b, L1, 16, 16)   # [b][r][g][cch = 4 c + f]
    W = torch.cat([C['wr'], torch.zeros_like(C['wr'][:1])], 0)       # [16 taps][16 g][16][2]
    r = torch.arange(L1, device=dev)
    acc = None
    for e in range(4):
        t = torch.zeros(16, b * L1, 2, dtype=torch.float64, device=dev)
        for u in range(4):
            rows = (r + 4 * e + u - 7).clamp(0, L1 - 1)
            A = Xs[:, rows].permute(2, 0, 1, 3).reshape(16, b * L1, 16)
            t = mma(t, A, W[4 * e + u], 'f16', 'f32')
        t = L.rn16(t)
        acc = fadd(torch.zeros_like(t), t) if acc is None else fadd(acc, t)
    acc = acc.permute(1, 0, 2).reshape(b, L1, 32)                     # o = 2g + n
    return L.rn16(c64(fadd(acc, C['br'])))

def k9_16(PS2h: torch.Tensor, S0: torch.Tensor, C: dict[str, Any]) -> torch.Tensor:
    'FP16 PS2h and S0 [B,L0,32] to FP16 U2 [B,L0,32].'
    b, L0, _ = PS2h.shape
    L1 = L0 // 4
    dev = PS2h.device
    Rr = k9_r(PS2h, S0, C)
    r = torch.arange(L1, device=dev)
    M = b * L1
    Pp = L.rn16(c64(chain(Rr.reshape(M, 32), C['wp'], [list(range(16)), list(range(16, 32))], 'f16', 'f32', C['bp'].expand(M, 32).clone())))
    Pp = Pp.reshape(b, L1, 32)
    acc = C['be'].expand(M, 128).clone()
    for t in range(3):
        rows = (r + t - 1).clamp(0, L1 - 1)
        A = Pp[:, rows].reshape(M, 32)
        for kc in range(2):
            acc = mma(acc, A[:, 16 * kc:16 * kc + 16], C['we'][t][16 * kc:16 * kc + 16], 'f16', 'f32')
    u = c64(L.rn16(acc)).reshape(b, L1, 32, 4)                        # s2d channel n = 4 c + fine
    return u.permute(0, 1, 3, 2).reshape(b, L0, 32)


# ----------------------------------------------------------------------------- K10
STEP_RES = [[c for c in range(32) if ((c >> 2) & 1) == kk] for kk in range(2)]   # residual k16 chunks (perm_ch)

def guard(v: torch.Tensor, g: str, C: dict[str, Any]) -> torch.Tensor:
    if C['sq']:
        return L.rn16(clamp_sq(v, *C[g + 'q']))
    lo, hi, kl, kh, cl, ch = C[g]
    return L.rn16(clamp_p(v, lo, hi, kl, kh, cl, ch))

def geglu(V: torch.Tensor, G: torch.Tensor, C: dict[str, Any]) -> torch.Tensor:
    vc = torch.minimum(torch.maximum(V, -C['limv']), C['limv'])
    xg = torch.minimum(G, C['limg64'])
    y = torch.minimum(torch.maximum(G, -C['limg2']), C['limg2'])
    t1 = hfma(C['gk2'], y.abs(), C['gk1'])
    t2 = hfma(y, t1, C['gk0'])
    Hh = hmul(vc, hmul(xg, t2))
    Hh = torch.minimum(torch.maximum(Hh, -C['limh']), C['limh'])
    if C['sq']:
        hi, t2 = C['gmcq']
        Hh = L.rn16(smin_sq(Hh, hi, t2))
    else:
        hi, k, nc = C['gmch']
        Hh = smin_h2(Hh, hi, k, nc)
    return torch.maximum(Hh, C['negS64'])

def k10(U2: torch.Tensor, C: dict[str, Any]) -> torch.Tensor:
    b, L0, _ = U2.shape
    dev = U2.device
    p = torch.arange(L0 + 16, device=dev) - 8
    src = p.clamp(0, L0 - 1)
    Xp = U2[:, src]                                                    # [b][Lp][32]
    nw = (L0 + 16) // 16
    M = b * (L0 + 16)
    z = lambda n: torch.zeros(M, n, dtype=torch.float64, device=dev)
    xq = L.e4m3_rn(hfma(Xp, C['n1s'], C['n1b'])).reshape(M, 32)
    QK = hmul(mma(z(64), xq, C['wqkv'][0:64].t(), 'e4m3', 'f16'), C['sqkv'][0:64])
    Vv = hmul(mma(z(32), xq, C['wqkv'][64:96].t(), 'e4m3', 'f16'), C['sqkv'][64:96])
    Q = QK[:, 0:32].reshape(b * nw, 16, 2, 16)
    K = QK[:, 32:64].reshape(b * nw, 16, 2, 16)
    V = Vv.reshape(b * nw, 16, 2, 16)
    isa = torch.full((1,), C['out_inv_sa'], dtype=torch.float64, device=dev)
    attention_output = []
    for h in range(2):
        S = mma(C['abias'][h].expand(b * nw, 16, 16), Q[:, :, h], K[:, :, h].transpose(1, 2), 'f16', 'f16')
        E = exp_trick(S)
        if EN["vlo"] is not None:
            E = E * _valid(torch.arange(L0 + 16, device=dev) - 8, L0, 1, EN["sl"]).view(b * nw, 1, 16)
        v = [fadd(fadd(fadd(E[..., 2 * t], E[..., 2 * t + 1]), E[..., 2 * t + 8]), E[..., 2 * t + 9]) for t in range(4)]
        tot = fadd(fadd(v[0], v[1]), fadd(v[2], v[3]))
        den = torch.maximum(tot, torch.full_like(tot, float(f32(6.2e-5))))
        inv = L.prim('div_fm', isa.expand_as(den).contiguous(), den)
        Pm = L.rn16(fmul(E, inv.unsqueeze(-1)))
        attention_output.append(mma(torch.zeros(b * nw, 16, 16, dtype=torch.float64, device=dev), Pm, V[:, :, h], 'f16', 'f16'))
    attention_output = torch.cat(attention_output, -1).reshape(b, L0 + 16, 32)[:, 8:8 + L0].reshape(b * L0, 32)
    Mo = b * L0
    x = U2.reshape(Mo, 32)
    oq = L.e4m3_rn(attention_output)
    y = hfma(mma(torch.zeros(Mo, 32, dtype=torch.float64, device=dev), oq, C['wout'].t(), 'e4m3', 'f16'), C['eo_s'], C['eo_b'])
    x1 = guard(hfma(y, C['ipo'], x), 'g0', C)
    n2 = hfma(x1, C['n2s'], C['n2b'])
    Vh = chain(n2, C['wv'], STEP_RES, 'f16', 'f16', C['bv'].expand(Mo, 64).clone())
    Gh = chain(n2, C['wg'], STEP_RES, 'f16', 'f16', C['bg'].expand(Mo, 64).clone())
    Hh = geglu(Vh, Gh, C)
    y2 = chain(Hh, C['w2'], [list(range(16 * j, 16 * j + 16)) for j in range(4)], 'f16', 'f16', C['b2'].expand(Mo, 32).clone())
    xo = hadd(y2, x1)
    return guard(xo, 'g1', C).reshape(b, L0, 32)



# ----------------------------------------------------------------------------- K11
def hmma(A: torch.Tensor, Bm: torch.Tensor, steps: Sequence[Sequence[int] | torch.Tensor], acc0: torch.Tensor) -> torch.Tensor:
    return chain(A, Bm, steps, 'f16', 'f16', acc0)

def k11(DS2: torch.Tensor, E: torch.Tensor, D: torch.Tensor, C: dict[str, Any]) -> torch.Tensor:
    b, L0, _ = DS2.shape
    dev = DS2.device
    hd = C['hd']
    x = hfma(E, hd['sps'], hfma(DS2, hd['ps'], hd['pb']))
    x = torch.maximum(torch.minimum(x, hd['hi']), hd['lo'])
    gx = L.rn16(gelu_poly(x))
    M = b * L0
    head = hmma(gx.reshape(M, 32), C['hw'], [list(range(16)), list(range(16, 32))], C['hb'].expand(M, 16).clone()).reshape(b, L0, 16)
    cat = torch.cat([D, head], -1)
    idx = (torch.arange(L0 + 4, device=dev) - 2).clamp(0, L0 - 1)
    cp = cat[:, idx]
    A = torch.cat([cp[:, kk:kk + L0] for kk in range(5)], -1).reshape(M, 160)
    steps = [list(range(32 * kk + 16 * kc, 32 * kk + 16 * kc + 16)) for kk in range(5) for kc in range(2)]
    v = hmma(A, C['fuse_v'], steps, C['fuse_v_b'].expand(M, 16).clone())
    g = hmma(A, C['fuse_g'], steps, C['fuse_g_b'].expand(M, 16).clone())
    y = g.clamp(-2.0, 2.0)
    t = hfma(-C['v3_37'], y.abs(), C['v61'])
    gl = hmul(g, hfma(y, t, torch.full_like(y, 0.5)))
    o = hmul(v, gl)
    yu = mma(C['ub'].expand(M, 16), o, C['uw'], 'f16', 'f16').reshape(b, L0, 8, 2)
    return yu.permute(0, 1, 3, 2).reshape(b, 2 * L0, 8)
def run(PS2h: torch.Tensor, S0: torch.Tensor, E: torch.Tensor, D: torch.Tensor, C: dict[str, Any], B: int, H: int, chunk: int=8, dev: torch.device | str='cuda') -> dict[str, torch.Tensor]:
    'Bit-exact mx2c output using the owning model’s packed parameters.'
    assert H % 64 == 0 and 64 <= H <= 1664
    L0 = H // 2
    Y = []
    with torch.no_grad():
        for b0 in range(0, B, chunk):
            EN["sl"] = (b0, min(B, b0 + chunk))
            sl = slice(b0, min(B, b0 + chunk))
            s0, e, d = (t[sl, :L0].to(dev).double() for t in (S0, E, D))
            u2 = k9_16(PS2h[sl, :L0].to(dev).double(), s0, C)
            ds2 = k10(u2, C)
            Y.append(k11(ds2, e, d, C).half().cpu())
    return {'Y': torch.cat(Y)}
