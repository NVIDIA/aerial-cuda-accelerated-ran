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

"""Kernel-faithful mx2c K7/K8 decoder with FP16 skip and projection paths."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

from . import mxkn_k78 as M
from . import mxkn_lib as X
from .mxkn_k78 import (
    F32,
    add,
    c64,
    clamp_poly,
    clamp_poly_fma,
    f,
    fma,
    gelu_ap,
    hard_tanh_consts,
    mul,
    npf,
    poly_c,
    rn16f,
    sub,
)


def smin_sq(v: torch.Tensor, b: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    d = sub(v, b)
    q = add(mul(d, d), t2)
    r = X.prim('sqrt_approx_ftz', q).float()
    return mul(torch.full_like(v, 0.5), sub(add(v, b), r))

def smax_sq(v: torch.Tensor, a: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    d = sub(v, a)
    q = add(mul(d, d), t2)
    r = X.prim('sqrt_approx_ftz', q).float()
    return mul(torch.full_like(v, 0.5), add(add(v, a), r))

def clamp_sq(v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, tlo2: torch.Tensor, thi2: torch.Tensor) -> torch.Tensor:
    lo, hi, tlo2, thi2 = [t.expand_as(v) for t in (lo, hi, tlo2, thi2)]
    return smax_sq(smin_sq(v, hi, thi2), lo, tlo2)

def h16(a: ArrayLike, dev: torch.device | str) -> torch.Tensor:
    return X.rn16(torch.as_tensor(np.asarray(a, np.float32), device=dev).double())

def qop(P: dict[str, torch.Tensor], name: str) -> dict[str, Any]:
    return dict(w=P[name + '.weight_q'], sw=npf(P, name + '.weight_scale'), b=npf(P, name + '.bias'), sA=F32(P[name + '.act_scale'].item()))

def pack(P: dict[str, torch.Tensor]) -> dict[str, Any]:
    K = dict()
    pfx = 'dec_stages.1.up'
    pn = pfx + '.skip_norm'
    assert pn + '.fold_lo' not in P
    K['sqrt7'] = pn + '.hc_lo' not in P
    poly7 = not K['sqrt7'] and ((pn + '.hc_khi') in P or (pn + '.hc_klo') in P)
    sq, w, b = npf(P, pn + '.running_sqmean'), npf(P, pn + '.weight'), npf(P, pn + '.bias')
    s = (F32(1.0) / np.sqrt(sq + F32(1e-3))) * w
    inv = F32(1.0)
    sl = slice(64, 128)
    K['pn_sc'], K['pn_bi'] = (s * inv)[sl], (b * inv)[sl]
    K['poly7'] = poly7
    if K['sqrt7']:
        sp = lambda k: F32(math.log1p(math.exp(float(P[pn + k].item()))) + 1e-4)   # (fallback; sm_* are exported)
        smv = lambda n, d: F32(P[pn + n].reshape(-1)[0].item()) if pn + n in P else d
        lo, hi = smv('.sm_lo', F32(P[pn + '.clamp_a'].item())), smv('.sm_hi', F32(P[pn + '.clamp_b'].item()))
        tlo = F32((F32(P[pn + '.sm_tlo'].reshape(-1)[0].item()) if pn + '.sm_tlo' in P else sp('.clamp_ta')) * inv)
        thi = F32((F32(P[pn + '.sm_thi'].reshape(-1)[0].item()) if pn + '.sm_thi' in P else sp('.clamp_tb')) * inv)
        K['pn_lo'], K['pn_hi'] = np.full(64, lo * inv, np.float32), np.full(64, hi * inv, np.float32)
        K['pn_tlo2'], K['pn_thi2'] = np.full(64, tlo * tlo, np.float32), np.full(64, thi * thi, np.float32)
    else:
        K['pn_lo'], K['pn_hi'] = (npf(P, pn + '.hc_lo') * inv)[sl], (npf(P, pn + '.hc_hi') * inv)[sl]
    if poly7:
        def kk(key: str, tkey: str) -> np.ndarray:
            if pn + key in P:
                v = npf(P, pn + key).reshape(-1)
                return np.broadcast_to(v, (128,)).astype(np.float32) if v.size == 1 else v
            sp = math.log1p(math.exp(float(P[pn + tkey].item())))
            return np.full(128, F32(2.0) * F32(sp + 1e-4), np.float32)
        K['pn_klo'], K['pn_khi'] = (kk('.hc_klo', '.clamp_ta') * inv)[sl], (kk('.hc_khi', '.clamp_tb') * inv)[sl]
        K['pn_clo'], K['pn_chi'] = poly_c(K['pn_klo']), poly_c(K['pn_khi'])
    K['hard7'] = (pfx + '.hc_tanh_hi') in P
    K['wr'], K['br'] = P[pfx + '.cg_reduce.weight'].float(), npf(P, pfx + '.cg_reduce.bias')       # [33][32][16][2]
    K['wp'], K['bp'] = P[pfx + '.cg_geglu_pw.weight'].float().reshape(128, 64), npf(P, pfx + '.cg_geglu_pw.bias')
    K['we'], K['be'] = P[pfx + '.cg_expand.weight'].float(), npf(P, pfx + '.cg_expand.bias')        # [3][4][16][64]
    if K['hard7']:
        K['t7'] = hard_tanh_consts(P, pfx + '.hc_tanh_', F32(1.0))
    else:
        K['beta7'] = np.abs(npf(P, pfx + '.cg_geglu_beta')) + F32(1e-4)
    # K8 FP8 (k78v6 pack_b)
    p = 'dec_stages.1.swin.blocks.0.'
    BD, PW, OUT = qop(P, p + 'dense'), qop(P, p + 'pw'), qop(P, p + 'out_pw')
    ib, ip, i3 = F32(1.0) / BD['sA'], F32(1.0) / PW['sA'], F32(1.0) / OUT['sA']
    K['bd_w'], K['pw8_w'], K['out8_w'] = BD['w'], PW['w'].reshape(128, 64), OUT['w'].reshape(64, 64)
    K['bd_s'], K['bd_b'] = (BD['sA'] * BD['sw']) * ip, BD['b'] * ip
    K['lim8'] = F32(64.0) * ip
    sq, w, b = npf(P, p + 'norm.running_sqmean'), npf(P, p + 'norm.weight'), npf(P, p + 'norm.bias')
    sn = (F32(1.0) / np.sqrt(sq + F32(1e-3))) * w
    K['n_sc'], K['n_sh'], K['n_lo'], K['n_hi'] = sn * ib, b * ib, npf(P, p + 'norm.hc_lo') * ib, npf(P, p + 'norm.hc_hi') * ib
    K['pw_s8'], K['pw_b8'] = PW['sA'] * PW['sw'], PW['b']
    K['out_s'], K['out_b'] = OUT['sA'] * OUT['sw'], OUT['b']
    K['hard8'] = (p + 'hc_tanh_hi') in P
    if K['hard8']:
        K['t8'] = hard_tanh_consts(P, p + 'hc_tanh_', i3)
    else:
        be = npf(P, p + 'beta')
        K['beta8'] = np.abs(be) + F32(1e-4)
        K['ibeta8'] = (1.0 / (np.abs(be).astype(np.float64) + 1e-4)).astype(np.float32)
        K['bo8'] = K['beta8'] * i3
    q = 'dec_stages.2.up.linear'
    K['ps_w'], K['ps_b'] = P[q + '.weight'].float().reshape(128, 64), npf(P, q + '.bias')
    K['ps2_sc'] = F32(P['PS2.abi_scale'].item())
    e = lambda n: npf(P, 'PS2.abi_enc_' + n)
    K['p2'] = dict(mul=e('mul'), add=e('add'), lo=e('lo'), hi=e('hi'))
    K['sqrtp2'] = 'PS2.abi_enc_thi' in P
    K['polyp2'] = not K['sqrtp2'] and 'PS2.abi_enc_khi' in P
    if K['sqrtp2']:
        K['p2']['tlo2'], K['p2']['thi2'] = e('tlo') * e('tlo'), e('thi') * e('thi')
    if K['polyp2']:
        K['p2']['klo'] = e('klo') if 'PS2.abi_enc_klo' in P else e('khi')
        K['p2']['khi'] = e('khi')
        K['p2']['clo'], K['p2']['chi'] = poly_c(K['p2']['klo']), poly_c(K['p2']['khi'])
    return K

def s1_half(S1: torch.Tensor, K: dict[str, Any], dev: torch.device | str) -> torch.Tensor:
    lo, hi = f(K['pn_lo'], dev), f(K['pn_hi'], dev)
    if K['sqrt7']:
        v = add(mul(S1.float(), f(K['pn_sc'], dev).expand(S1.shape)), f(K['pn_bi'], dev))
        return clamp_sq(v, lo, hi, f(K['pn_tlo2'], dev), f(K['pn_thi2'], dev))
    v = fma(S1.float(), f(K['pn_sc'], dev), f(K['pn_bi'], dev))
    if K['poly7']:
        return clamp_poly(v, lo, hi, f(K['pn_klo'], dev), f(K['pn_khi'], dev), f(K['pn_clo'], dev), f(K['pn_chi'], dev))
    return torch.maximum(torch.minimum(v, hi), lo)

def softclamp7(hh: torch.Tensor, K: dict[str, Any], dev: torch.device | str) -> torch.Tensor:
    if K['hard7']:
        t = K['t7']
        return torch.maximum(torch.minimum(fma(f(t['a'], dev).expand_as(hh), hh, f(t['b'], dev).expand_as(hh)), f(t['hi'], dev)), f(t['lo'], dev))
    sc = X.prim('skf8_softclamp', hh, f(K['beta7'], dev).expand_as(hh)).float()
    return sc

def phase_a16(PS1: torch.Tensor, S1: torch.Tensor, K: dict[str, Any], B: int, H: int, dev: torch.device | str) -> torch.Tensor:
    L1, L2 = H // 8, H // 32
    xps = PS1.to(dev).float()
    xs1 = rn16f(s1_half(S1.to(dev), K, dev))
    Xv = torch.cat([xps, xs1], -1).reshape(B, L2, 4, 128).permute(0, 1, 3, 2).reshape(B, L2, 32, 16).double()   # [b][r][g][c]
    Wr = rn16f(K['wr'].to(dev)).double()                                          # [33][32][16][2]
    r = torch.arange(L2, device=dev)
    acc = torch.zeros(32, B * L2, 2, dtype=torch.float32, device=dev)
    for e in range(11):
        t = torch.zeros(32, B * L2, 2, dtype=torch.float64, device=dev)
        for u in range(3):
            rows = (r + 3 * e - 16 + u).clamp(0, L2 - 1)
            A = Xv[:, rows].permute(2, 0, 1, 3).reshape(32, B * L2, 16)
            t = X.mma_step(t, A, Wr[3 * e + u], 'f16', 'f32')
        acc = add(acc, rn16f(t))
    y = add(acc.permute(1, 0, 2).reshape(B * L2, 64), f(K['br'], dev))
    R7 = c64(y)
    R = rn16f(R7)
    ap = M.gemm16(R, K['wp'], K['bp'], dev)
    hh = mul(c64(ap[:, :64]), gelu_ap(c64(ap[:, 64:])))
    output = rn16f(softclamp7(hh, K, dev))
    Ov = output.reshape(B, L2, 4, 16).double()
    We = rn16f(K['we'].to(dev)).double()                                          # [3][4][16][64]
    a = f(K['be'], dev).reshape(4, 1, 64).double().expand(4, B * L2, 64).contiguous()
    for u in range(3):
        rows = (r + u - 1).clamp(0, L2 - 1)
        a = X.mma_step(a, Ov[:, rows].permute(2, 0, 1, 3).reshape(4, B * L2, 16), We[u], 'f16', 'f32')
    ex = a.float().permute(1, 0, 2).reshape(B * L2, 256)
    u1 = torch.clamp(rn16f(ex), -64.0, 64.0)
    U1 = u1.reshape(B, L2, 64, 4).permute(0, 1, 3, 2).reshape(B, L1, 64)
    return U1

def gemm8(Acodes: torch.Tensor, Wcodes: torch.Tensor, steps: Sequence[torch.Tensor | slice], dev: torch.device | str) -> torch.Tensor:
    """FP8 e4m3 chain with f16 accumulator from 0 (k78v6 FragC): A codes [M][K], W codes [O][K] -> fp16 values (fp32) [M][O]."""
    return X.mma_chain(X.e4m3_from_codes(Acodes), X.e4m3_from_codes(Wcodes.to(dev)).t(), 'e4m3', 'f16', steps).float()

def phase_b8(U1: torch.Tensor, K: dict[str, Any], B: int, H: int, dev: torch.device | str) -> dict[str, torch.Tensor]:
    L1 = H // 8
    x = U1
    Nc = X.e4m3_codes(torch.maximum(torch.minimum(fma(x, f(K['n_sc'], dev), f(K['n_sh'], dev)), f(K['n_hi'], dev)), f(K['n_lo'], dev)))
    Nv = X.e4m3_from_codes(Nc).reshape(B, L1, 4, 16)
    Wb = X.e4m3_from_codes(K['bd_w'].to(dev))                                   # [25][4][16][16]
    Wb = torch.cat([Wb, torch.zeros_like(Wb[:1])], 0)                            # tap 25 = 0
    m = torch.arange(L1, device=dev)
    acc = torch.zeros(4, B * L1, 16, dtype=torch.float64, device=dev)
    for pp in range(13):
        ra, rb = (m + 2 * pp - 12).clamp(0, L1 - 1), (m + 2 * pp - 11).clamp(0, L1 - 1)
        A = torch.cat([Nv[:, ra], Nv[:, rb]], -1).permute(2, 0, 1, 3).reshape(4, B * L1, 32)
        acc = X.mma_step(acc, A, torch.cat([Wb[2 * pp], Wb[2 * pp + 1]], 1), 'e4m3', 'f16')
    bd = acc.float().permute(1, 0, 2).reshape(B * L1, 64)
    lim = float(K['lim8'])
    Dc = X.e4m3_codes(torch.clamp(fma(bd, f(K['bd_s'], dev), f(K['bd_b'], dev)), -lim, lim))
    ap = gemm8(Dc, K['pw8_w'], X.k_steps(64, 32), dev)
    yv = fma(ap[:, :64], f(K['pw_s8'][:64], dev), f(K['pw_b8'][:64], dev))
    yg = fma(ap[:, 64:], f(K['pw_s8'][64:], dev), f(K['pw_b8'][64:], dev))
    v = X.rn16(yv.double()).clamp(-64, 64)
    g = X.rn16(yg.double()).clamp(-64, 64)
    yy = g.clamp(-2, 2)
    t = X.hfma(yy.abs(), h16(F32(-3.0) / F32(37.0), dev).expand_as(yy), h16(F32(61.0) / F32(148.0), dev).expand_as(yy))
    pr = X.hmul(v, X.hmul(g, X.hfma(yy, t, torch.full_like(yy, 0.5)))).clamp(-64, 64)
    if K['hard8']:
        t8 = K['t8']
        o = torch.maximum(torch.minimum(X.hfma(h16(t8['a'], dev).expand_as(pr), pr, h16(t8['b'], dev).expand_as(pr)), h16(t8['hi'], dev)), h16(t8['lo'], dev))
    else:
        o = X.hmul(X.prim('tanh_approx_f16', X.hmul(pr, h16(K['ibeta8'], dev).expand_as(pr))), h16(K['bo8'], dev).expand_as(pr))
    Oc = X.e4m3_codes(o)
    ao = gemm8(Oc, K['out8_w'], X.k_steps(64, 32), dev)
    yc = X.rn16(fma(ao, f(K['out_s'], dev), f(K['out_b'], dev)).double()).clamp(-64, 64)
    rr = X.hadd(x.reshape(B * L1, 64).double(), yc).clamp(-64, 64)
    c = torch.arange(128, device=dev) // 4
    p2 = K['p2']
    gq = lambda n: f(p2[n], dev)[c]
    Y = rr.float()
    xs = M.gemm16(Y, K['ps_w'], K['ps_b'], dev)
    d = fma(xs, gq('mul').expand_as(xs), gq('add').expand_as(xs))
    z = clamp_sq(add(mul(xs, gq('mul').expand_as(xs)), gq('add')), gq('lo'), gq('hi'), gq('tlo2'), gq('thi2')) if K['sqrtp2'] else\
        clamp_poly_fma(d, gq('lo'), gq('hi'), gq('klo'), gq('khi'), gq('clo'), gq('chi')) if K['polyp2'] else torch.maximum(torch.minimum(d, gq('hi')), gq('lo'))
    zo = rn16f(mul(z, torch.full_like(z, float(K['ps2_sc'])))).half()
    PS2 = zo.reshape(B, L1, 32, 4).permute(0, 1, 3, 2).reshape(B, 4 * L1, 32)
    return {'PS2': PS2}

def run(PS1_in: torch.Tensor, S1_f16: torch.Tensor, P: dict[str, torch.Tensor], B: int, H: int) -> dict[str, torch.Tensor]:
    dev = PS1_in.device if PS1_in.is_cuda else torch.device('cuda')
    K = pack(P)
    with torch.no_grad():
        PS1, S1 = PS1_in.reshape(B, H // 8, 64), S1_f16.reshape(B, H // 8, 64)
        U1 = phase_a16(PS1, S1, K, B, H, dev)
        out = phase_b8(U1, K, B, H, dev)
    return {'PS2': out['PS2'].contiguous()}
