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

"""Kernel-faithful FP8 second encoder stage with FP16 boundaries."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from . import mxkn_lib as L

BLK = 'enc_stages.1.swin.blocks.0.'
PM = 'enc_stages.0.pool.linear'
TINY = 2.0 ** -126
f32 = np.float32

def ftz(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x.abs() < TINY, torch.zeros_like(x), x)

def fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return ftz(L.fma32(a, b, c))

def c64(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-64.0, 64.0)



# ----------------------------------------------------------------------------- host pack (mxk2f8::pack)
def pack(P: dict[str, torch.Tensor], dev: torch.device | str='cuda') -> dict[str, Any]:
    g = lambda n: P[n].detach().cpu().numpy().astype(f32).reshape(-1)

    def lin(q: str) -> tuple[np.float32, np.ndarray, np.ndarray, np.float32]:
        sA = f32(g(q + '.act_scale')[0])
        return sA, (sA * g(q + '.weight_scale')).astype(f32), g(q + '.bias'), f32(1.0) / sA

    _, pm_s, pm_b, inv_pm = lin(PM)
    _, bd_s, bd_b, inv_bd = lin(BLK + 'dense')
    _, pw_s, pw_b, inv_pw = lin(BLK + 'pw')
    _, out_s, out_b, inv_out = lin(BLK + 'out_pw')
    sq, nw, nb = g(BLK + 'norm.running_sqmean'), g(BLK + 'norm.weight'), g(BLK + 'norm.bias')
    sc0 = np.array([f32(1.0 / math.sqrt(float(sq[c]) + 1e-3) * float(nw[c])) for c in range(64)], f32)
    ib, ip = float(inv_bd), float(inv_pw)
    sc = np.array([f32(float(pm_s[c]) * float(sc0[c]) * ib) for c in range(64)], f32)
    sh = np.array([f32((float(pm_b[c]) * float(sc0[c]) + float(nb[c])) * ib) for c in range(64)], f32)
    lo = np.array([f32(float(v) * ib) for v in g(BLK + 'norm.hc_lo')], f32)
    hi = np.array([f32(float(v) * ib) for v in g(BLK + 'norm.hc_hi')], f32)
    bd_s = np.array([f32(float(v) * ip) for v in bd_s], f32)
    bd_b = np.array([f32(float(v) * ip) for v in bd_b], f32)
    lim = f32(64.0 * ip)
    th = BLK + 'hc_tanh_'
    hard = (th + 'lo') in P and (th + 'hi') in P
    if hard:
        beta, ibeta = g(th + 'hi'), g(th + 'lo')
        ta = g(th + 'alpha') if (th + 'alpha') in P else np.ones(64, f32)
        tb = g(th + 'beta') if (th + 'beta') in P else np.zeros(64, f32)
    else:
        be = g(BLK + 'beta')
        beta = (np.abs(be) + f32(1e-4)).astype(f32)
        ibeta = np.array([f32(1.0 / (abs(float(v)) + 1e-4)) for v in be], f32)
        ta = tb = np.zeros(64, f32)
    h16 = lambda a: L.rn16(torch.from_numpy(np.asarray(a, np.float64)).to(dev))          # f32 value -> fp16 (one RN)
    t = lambda a: torch.from_numpy(np.asarray(a, np.float64)).to(dev)
    C = dict(hard=hard, isc=h16(inv_pm), pm_s=t(pm_s), pm_b=t(pm_b), sc=t(sc), sh=t(sh), lo=t(lo), hi=t(hi),
             bd_s=t(bd_s), bd_b=t(bd_b), lim=float(lim), pw_s=t(pw_s), pw_b=t(pw_b), out_s=t(out_s), out_b=t(out_b),
             ib16=h16((ibeta * (inv_out if hard else f32(1.0))).astype(f32)), bo16=h16((beta * inv_out).astype(f32)),
             ta16=h16((ta * inv_out).astype(f32)), tb16=h16((tb * inv_out).astype(f32)),
             k1=float(L.rn16(torch.tensor(float(f32(-3.0) / f32(37.0)), dtype=torch.float64))),
             k2=float(L.rn16(torch.tensor(float(f32(61.0) / f32(148.0)), dtype=torch.float64))))
    # e4m3 weight matrices B [K][N] in the kernel's K order
    w8 = lambda q: L.e4m3_from_codes(P[q + '.weight_q'].contiguous()).to(dev)
    Wpm = w8(PM).reshape(64, 128)                                     # [o][c*4 + i]
    kk = torch.arange(128, device=dev)
    C['Bpm'] = Wpm[:, (kk % 32) * 4 + kk // 32].t().contiguous()    # [K' = i*32 + c][o]
    Wbd = w8(BLK + 'dense')                                           # [25][4][16][16] = [t][g][c][n]
    Wb = torch.zeros(26, 4, 16, 16, dtype=torch.float64, device=dev)
    Wb[:25] = Wbd
    C['Bbd'] = Wb.permute(1, 0, 2, 3).reshape(4, 26 * 16, 16).contiguous()   # [g][t*16 + c][n]
    C['Bpw'] = w8(BLK + 'pw').reshape(128, 64).t().contiguous()      # [64][128]
    C['Bout'] = w8(BLK + 'out_pw').reshape(64, 64).t().contiguous()  # [64][64]
    return C

def run(S0: torch.Tensor, P: dict[str, torch.Tensor], B: int, H: int, C: dict[str, Any] | None=None) -> dict[str, torch.Tensor]:
    dev = S0.device if S0.is_cuda else torch.device('cuda')
    assert H % 64 == 0 and 64 <= H <= 1664
    L0, L1 = H // 2, H // 8
    assert S0.shape == (B, L0, 32) and S0.dtype == torch.float16
    if C is None:
        C = pack(P, dev)
    M = B * L1
    ks32 = lambda K: L.k_steps(K, 32)
    # ---- input quantisation + PM (pool linear)
    A = L.e4m3_rn(L.hmul(S0.to(dev).double(), C['isc'])).reshape(M, 128)
    acc = L.mma_chain(A, C['Bpm'], 'e4m3', 'f16', ks32(128))
    Xr = L.rn16(fma(acc, C['pm_s'], C['pm_b']))
    N = L.e4m3_rn(torch.maximum(torch.minimum(fma(acc, C['sc'], C['sh']), C['hi']), C['lo'])).reshape(B, L1, 64)
    # ---- BlockDense k25 (replicate pad 12 per sample), tap 25 zero weight
    rows = (torch.arange(L1, device=dev).view(L1, 1) + torch.arange(26, device=dev).view(1, 26) - 12).clamp(0, L1 - 1)
    Ab = N[:, rows].reshape(B, L1, 26, 4, 16).permute(3, 0, 1, 2, 4).reshape(4, M, 26 * 16)   # [g][M][t*16 + c]
    ks = ks32(26 * 16)
    ce = L.mma_chain(Ab, C['Bbd'], 'e4m3', 'f16', ks[0::2], m_chunk=2048)
    co = L.mma_chain(Ab, C['Bbd'], 'e4m3', 'f16', ks[1::2], m_chunk=2048)
    acc = L.hadd(ce, co).permute(1, 0, 2).reshape(M, 64)
    lim = C['lim']
    D = L.e4m3_rn(torch.minimum(torch.maximum(fma(acc, C['bd_s'], C['bd_b']), torch.full_like(acc, -lim)), torch.full_like(acc, lim)))
    # ---- pw + GeGLU + softclamp (fp16x2)
    acc = L.mma_chain(D, C['Bpw'], 'e4m3', 'f16', ks32(64))
    y = fma(acc, C['pw_s'], C['pw_b'])
    v = c64(L.rn16(y[:, :64]))
    gg = c64(L.rn16(y[:, 64:]))
    yy = gg.clamp(-2.0, 2.0)
    t = L.hfma(yy.abs(), torch.full_like(yy, C['k1']), torch.full_like(yy, C['k2']))
    ge = L.hmul(gg, L.hfma(yy, t, torch.full_like(yy, 0.5)))
    pr = c64(L.hmul(v, ge))
    if C['hard']:
        o = torch.maximum(torch.minimum(L.hfma(pr, C['ta16'].expand_as(pr), C['tb16'].expand_as(pr)), C['bo16']), C['ib16'])
    else:
        o = L.hmul(L.prim('tanh_approx_f16', L.hmul(pr, C['ib16'].expand_as(pr))), C['bo16'].expand_as(pr))
    output_codes = L.e4m3_rn(o)
    # ---- out_pw + clamp + residual + clamp -> fp16 S1
    acc = L.mma_chain(output_codes, C['Bout'], 'e4m3', 'f16', ks32(64))
    yc = c64(L.rn16(fma(acc, C['out_s'], C['out_b'])))
    S1 = c64(L.hadd(Xr, yc)).reshape(B, L1, 64)
    out = {'S1': S1.half()}
    return out
