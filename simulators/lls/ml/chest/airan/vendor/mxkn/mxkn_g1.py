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

"""Kernel-faithful FP16 embedding and first encoder Swin block."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

from . import mxkn_lib as L
from .mxkn_lib import EN, _valid

F32 = np.float32
F64 = np.float64

def _t(a: ArrayLike, dev: torch.device | str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=F64), device=dev)

def _np(P: dict[str, torch.Tensor], name: str) -> np.ndarray:
    return P[name].detach().cpu().numpy()

def _h(a: ArrayLike, dev: torch.device | str) -> torch.Tensor:
    """fp32 numpy values -> fp64 torch carrier of the RN fp16 values (__floats2half2_rn from fp32: one rounding)."""
    return L.rn16(_t(np.asarray(a, dtype=F32), dev))

def _ftz(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x.abs() < 2.0 ** -126, torch.zeros_like(x) * torch.sign(x), x)

def _hmin(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.minimum(a, b)

def _hmax(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.maximum(a, b)

def _sg_sat(x: torch.Tensor, c6: torch.Tensor) -> torch.Tensor:
    """sg_sat: hmul_rn(x, sat01(hfma(x, fp16(1/6), 0.5)))"""
    return L.hmul(x, L.hfma(x, c6, torch.full_like(x, 0.5)).clamp(0.0, 1.0))

def _mma(acc: torch.Tensor, A: torch.Tensor, Bm: torch.Tensor) -> torch.Tensor:
    """mxkn_lib.mma_step (f16 inputs, f16 accumulate) with the hardware's sign of zero: a result that rounds to zero is +0 (observed on
    sm_120: exact sum = tiny negative (< 2^-25) -> HMMA returns +0, the RN16 of the model -0; the fit compared values, -0 == +0)."""
    return L.mma_step(acc, A, Bm, 'f16', 'f16') + 0.0

def _mm(acc: torch.Tensor, A: torch.Tensor, Bm: torch.Tensor, chunk: int=8192) -> torch.Tensor:
    """one mma step per output element over the flattened leading rows of A [..., M, 16] (shared B [16, N])."""
    sh = A.shape
    A2 = A.reshape(-1, sh[-1])
    acc2 = acc.expand(sh[:-1] + (Bm.shape[-1],)).reshape(-1, Bm.shape[-1])
    out = []
    for i in range(0, A2.shape[0], chunk):
        out.append(_mma(acc2[i:i + chunk], A2[i:i + chunk], Bm))
    return torch.cat(out, 0).reshape(sh[:-1] + (Bm.shape[-1],))

def _chain(A: torch.Tensor, Bm: torch.Tensor, acc0: torch.Tensor | None, chunk: int=8192) -> torch.Tensor:
    """f16 chain over consecutive k16 steps of K (A [..., K], B [K, N]), acc0 broadcastable [N] or None (zeros)."""
    K, N = Bm.shape
    acc = torch.zeros(A.shape[:-1] + (N,), dtype=torch.float64, device=A.device) if acc0 is None else\
        acc0.expand(A.shape[:-1] + (N,)).clone()
    for k0 in range(0, K, 16):
        acc = _mm(acc, A[..., k0:k0 + 16], Bm[k0:k0 + 16], chunk)
    return acc

def pack(P: dict[str, torch.Tensor], dev: torch.device | str) -> dict[str, Any]:
    """host pack of mx_g1_pack (k00_opt_pack / k00_hc_pack + mx K1 pack), reproduced in numpy float32/float64."""
    C = {}
    p = 'embed.proj.'
    sq, w, b = _np(P, p + 'v4_dn.running_sqmean'), _np(P, p + 'v4_dn.weight'), _np(P, p + 'v4_dn.bias')
    pn_s = F32(1.0 / np.sqrt(sq.astype(F64) + 1e-3)).astype(F32) * w.astype(F32)
    C['ps'], C['pb'] = _h(pn_s, dev), _h(b, dev)
    C['plo'], C['phi'] = _h(_np(P, p + 'v4_dn.hc_lo'), dev), _h(_np(P, p + 'v4_dn.hc_hi'), dev)
    cw = _np(P, p + 'v4_dconv1.weight').reshape(16, 16, 3)                       # [o][i][t]
    C['Bconv'] = [_h(cw[:, :, t].T, dev) for t in range(3)]                       # B[k=i][n=o]
    C['bconv'] = _h(_np(P, p + 'v4_dconv1.bias'), dev)
    C['Bdpw'] = _h(_np(P, p + 'v4_dpw.weight').reshape(16, 16).T, dev)
    C['bdpw'] = _h(_np(P, p + 'v4_dpw.bias'), dev)
    bw = _np(P, p + 'v4_body_bd.weight').reshape(3, 16, 32)                      # [t][i][o]
    C['Bbd'] = [_h(bw[t], dev) for t in range(3)]
    C['bbd'] = _h(_np(P, p + 'v4_body_bd.bias'), dev)
    C['Bpw2'] = _h(_np(P, p + 'v4_body_pw.weight').reshape(32, 32).T, dev)
    C['bpw2'] = _h(_np(P, p + 'v4_body_pw.bias'), dev)
    C['c6'] = L.rn16(torch.tensor(float(F32(1.0) / F32(6.0)), dtype=torch.float64, device=dev))
    blk = 'enc_stages.0.swin.block'
    wa, ff = blk + '.window_attention', blk + '.feed_forward'

    def pn(pfx: str) -> tuple[torch.Tensor, torch.Tensor]:
        sq, w, b = _np(P, pfx + '.running_sqmean'), _np(P, pfx + '.weight'), _np(P, pfx + '.bias')
        s = F32(1.0 / np.sqrt(sq.astype(F64) + 1e-3)).astype(F32) * w.astype(F32)
        return _h(s, dev), _h(b, dev)
    C['s1'], C['b1'] = pn(blk + '.window_norm')
    C['s2'], C['b2'] = pn(blk + '.ff_norm')
    Wqkv = _np(P, wa + '.to_qkv.weight').astype(F32)                               # [96][32]
    assert (wa + '.to_qkv.bias') not in P
    qs = _np(P, wa + '.query_scale').astype(F32).reshape(-1)
    Wq = Wqkv.copy()
    for o in range(32):
        Wq[o] = Wqkv[o] * qs[o // 16]                                             # fp32 product
    C['Wqkv'] = _h(Wq, dev).t().contiguous()                                      # [32 in][96 out]
    ri = P[wa + '.relative_indices'].cpu().numpy().astype(np.int64)
    pe = _np(P, wa + '.pos_embedding').astype(F32).reshape(2, 31)
    assert (ri[..., 1] == 0).all()
    ab = []
    for hd in range(2):
        m = pe[hd][ri[..., 0]]                                                     # [16][16]
        mx = max(F32(0.0), m.max())
        ab.append(_h((m - mx).astype(F32), dev))
    C['abias'] = torch.stack(ab)                                                  # [2][16][16]
    C['Wout'] = _h(_np(P, wa + '.to_out.weight'), dev).t().contiguous()           # [32 inner][32 out]
    C['bout'] = _h(_np(P, wa + '.to_out.bias'), dev)
    C['W1'] = _h(_np(P, ff + '.net.0.weight'), dev).t().contiguous()             # [32][64]
    C['bh1'] = _h(_np(P, ff + '.net.0.bias'), dev)
    C['W2'] = _h(_np(P, ff + '.net.2.weight'), dev).t().contiguous()             # [64][32]
    C['bh2'] = _h(_np(P, ff + '.net.2.bias'), dev)
    C['gelu'] = [_h(np.array([v], dtype=F32), dev) for v in (F32(2.0), F32(0.5), F32(61.0) / F32(148.0), F32(-3.0) / F32(37.0))]

    def side(bound: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bound, k = bound.astype(F32), k.astype(F32)
        pos = k > 0
        kd = np.where(pos, k.astype(F64), 1.0)
        s = np.where(pos, (1.0 / (2.0 * np.sqrt(kd))).astype(F32), F32(0.0)).astype(F32)
        kk = np.where(pos, (0.5 * np.sqrt(kd)).astype(F32), F32(0.0)).astype(F32)
        nb = np.where(pos, (-(bound.astype(F64) * s.astype(F64))).astype(F32), F32(0.0)).astype(F32)
        return s, kk, nb
    C['smooth'] = (blk + '.sm_attn_lo') in P or (blk + '.sm_ffn_lo') in P
    if C['smooth']:   # hybrid-sqrt guards (HYBRID_SQRT.md): <blk>.sm_{attn,ffn}_{lo,hi,tlo,thi}, t2 = f32(t*t) on the host
        for wname in ('attn', 'ffn'):
            q = blk + '.sm_' + wname + '_'
            v = {k: np.broadcast_to(_np(P, q + k).astype(F32).reshape(-1), (32,)).copy() for k in ('lo', 'hi', 'tlo', 'thi')}
            C['g_' + wname] = [_t(a, dev) for a in (v['hi'], v['lo'], (v['thi'] * v['thi']).astype(F32), (v['tlo'] * v['tlo']).astype(F32))]
        C['sat'] = False
        return C
    kmax = 0.0
    for wname in ('attn', 'ffn'):
        q = blk + '.hc_' + wname + '_'
        assert (q + 'alpha') not in P and (q + 'beta') not in P
        lo, hi = _np(P, q + 'lo').astype(F32), _np(P, q + 'hi').astype(F32)
        kl = _np(P, q + 'klo').astype(F32) if (q + 'klo') in P else np.zeros(32, F32)
        kh = _np(P, q + 'khi').astype(F32) if (q + 'khi') in P else np.zeros(32, F32)
        sh, kkh, nh = side(hi, kh)
        sl, kkl, nl = side(lo, kl)
        kmax = max(kmax, float(kkh.max()), float(kkl.max()))
        C['g_' + wname] = [_t(a, dev) for a in (hi, lo, sh, nh, kkh, sl, nl, kkl)]
    C['sat'] = kmax <= 1.0
    return C

def _exp_bits(s: torch.Tensor) -> torch.Tensor:
    """ref12 exp_approx on fp16 values (fp64 carriers): t = fp16(fp16(s*0.044921875) + 1.30078125), clamp, bits (t-0x3C00)<<5."""
    t = L.hadd(L.hmul(s, torch.full_like(s, 0.044921875)), torch.full_like(s, 1.30078125))
    t = t.clamp(1.03125, 1.5693359375)
    bits = t.to(torch.float16).view(torch.int16).to(torch.int32)
    return ((bits - 0x3C00) * 32).to(torch.int16).view(torch.float16).double()

def _guard(v: torch.Tensor, g: Sequence[torch.Tensor], sat: bool) -> torch.Tensor:
    """mx_g1 guard_tile (r04): upper side fp32 (explicit RN fma / sub.sat, ftz), lower side half2.
    upper: th = sat(kk_hi - |fma(v, s_hi, nb_hi)|); y1 = fp16(fma(-th, th, min(v, hi)))
    lower: d = fp16(y1 - lo16); tl = sat(fp16(kk_lo16 - |d| s_lo16)) (one HFMA2.SAT); y = fp16(tl*tl + max(y1, lo16))"""
    hi, lo, sh, nh, kh, sl, nl, kl = g

    def tpos(kk: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        d = _ftz(L.add32(kk, -u.abs()))
        return d.clamp(0.0, 1.0) if sat else d.clamp_min(0.0)
    th = tpos(kh, _ftz(L.fma32(v, sh, nh)))
    y1 = L.rn16(_ftz(L.fma32(-th, th, torch.minimum(v, hi))))
    lo16, sl16, kl16 = L.rn16(lo), L.rn16(sl), L.rn16(kl)
    d = L.hadd(y1, -lo16)
    tl = L.hfma(-d.abs(), sl16.expand_as(d), kl16.expand_as(d))
    tl = tl.clamp(0.0, 1.0) if sat else tl.clamp_min(0.0)
    return L.hfma(tl, tl, torch.maximum(y1, lo16))

def embed(X0: torch.Tensor, C: dict[str, Any], B: int, H: int) -> tuple[torch.Tensor, torch.Tensor]:
    """K0 embed part -> (E, D) fp64 carriers of fp16 values [B][L0][32], [B][L0][16]"""
    dev = C['ps'].device
    L0 = H // 2
    x = X0.to(dev).reshape(B, L0, 2, 8).permute(0, 1, 3, 2).reshape(B, L0, 16).double()   # s2d: channel 2c + j
    # ---- K0 stage 1: PN affine (hfma2) + hard clamp
    pn = _hmax(_hmin(L.hfma(x, C['ps'], C['pb']), C['phi']), C['plo'])
    # ---- stage 2: dconv (zero pad) -> clamp64 -> dpw -> d = c64(x16 + sg_sat(min(y, 64)))
    pz = torch.nn.functional.pad(pn, (0, 0, 1, 1))
    acc = C['bconv']
    for t in range(3):
        acc = _mm(acc, pz[:, t:t + L0], C['Bconv'][t])
    ac = acc.clamp(-64.0, 64.0)
    y2 = _mm(C['bdpw'], ac, C['Bdpw'])
    yc = torch.clamp_max(y2, 64.0)                                            # one HFMA2: d = c64(fp16(yc * sat(yc/6 + .5) + x16))
    d = L.hfma(yc, L.hfma(yc, C['c6'], torch.full_like(yc, 0.5)).clamp(0.0, 1.0), x).clamp(-64.0, 64.0)
    # ---- stage 3: blockdense (replicate) -> clamp64 -> body_pw -> E = min(sg_sat(y), 64)
    idx = torch.arange(L0, device=dev)
    acc = C['bbd']
    for t in range(3):
        acc = _mm(acc, d[:, (idx - 1 + t).clamp(0, L0 - 1)], C['Bbd'][t])
    ak = acc.clamp(-64.0, 64.0)
    y3 = _chain(ak, C['Bpw2'], C['bpw2'])
    E = torch.clamp_max(_sg_sat(y3, C['c6']), 64.0)
    return E, d

def _guard_sqrt(v: torch.Tensor, g: Sequence[torch.Tensor]) -> torch.Tensor:
    """mx_g1 guard_tile<2>: smax(smin(v, hi, thi), lo, tlo), fp32 RN in the spec op order, sqrt.approx.ftz, out fp16 RN.
    smin: d=v-b; q=d*d; q=q+t2; r=sqrt(q); s=v+b; y=s-r; y=0.5*y   (smax: s+r)"""
    hi, lo, th2, tl2 = g

    def side(x: torch.Tensor, b: torch.Tensor, t2: torch.Tensor, sgn: float) -> torch.Tensor:
        d = _ftz(L.add32(x, -b))
        r = L.prim('sqrt_approx_ftz', _ftz(L.add32(_ftz(L.mul32(d, d)), t2)))
        s_ = _ftz(L.add32(x, b))
        return _ftz(L.mul32(torch.full_like(x, 0.5), _ftz(L.add32(s_, sgn * r))))
    return L.rn16(side(side(v, hi, th2, -1.0), lo, tl2, 1.0))

def run(X0: torch.Tensor, P: dict[str, torch.Tensor], B: int, H: int, C: dict[str, Any] | None=None) -> dict[str, torch.Tensor]:
    dev = X0.device if X0.is_cuda else torch.device('cuda')
    if C is None:
        C = pack(P, dev)
    L0 = H // 2
    E, d = embed(X0, C, B, H)
    Ein = E
    N1 = L.hfma(Ein, C['s1'], C['b1'])
    qkv = _chain(N1, C['Wqkv'], None)                                         # [B][L0][96]
    nw = L0 // 16
    win = qkv.reshape(B * nw, 16, 96)
    head_outputs = []
    for hd in range(2):
        q = win[..., 16 * hd:16 * hd + 16]
        k = win[..., 32 + 16 * hd:32 + 16 * hd + 16]
        v = win[..., 64 + 16 * hd:64 + 16 * hd + 16]
        S = _mma(C['abias'][hd].expand(B * nw, 16, 16), q, k.transpose(-1, -2))
        e = _exp_bits(S)
        if EN["vlo"] is not None:
            e = e * _valid(torch.arange(L0, device=dev), L0, 1, (0, B)).view(B * nw, 1, 16)
        lo2 = [L.hadd(e[..., 2 * t], e[..., 2 * t + 8]) for t in range(4)]       # fp16 row sums (kernel softmax_p, r05)
        hi2 = [L.hadd(e[..., 2 * t + 1], e[..., 2 * t + 9]) for t in range(4)]
        st = [L.hadd(lo2[t], hi2[t]) for t in range(4)]
        r = L.hadd(L.hadd(st[0], st[1]), L.hadd(st[2], st[3]))                     # [Wn][16 rows]
        inv = L.rn16(L.prim('rcp_approx_ftz', torch.clamp_min(r, float(F32(6.2e-5)))))
        Pm = L.hmul(e, inv.unsqueeze(-1))
        head_outputs.append(_mma(torch.zeros_like(Pm), Pm, v))
    Oc = torch.cat(head_outputs, -1).reshape(B, L0, 32)
    y = _chain(Oc, C['Wout'], C['bout'])
    guard = _guard_sqrt if C['smooth'] else lambda v, g: _guard(v, g, C['sat'])
    X1 = guard(L.hadd(y, Ein), C['g_attn'])
    N2 = L.hfma(X1, C['s2'], C['b2'])
    h = _chain(N2, C['W1'], C['bh1'])
    lim, k0, k1, k2 = C['gelu']
    yy = torch.minimum(torch.maximum(h, -lim), lim)
    t1 = L.hfma(k2.expand_as(yy), yy.abs(), k1.expand_as(yy))
    t2 = L.hfma(yy, t1, k0.expand_as(yy))
    h = L.hmul(h, t2)
    y = _chain(h, C['W2'], C['bh2'])
    S0 = guard(L.hadd(y, X1), C['g_ffn'])
    f16 = lambda a: a.to(torch.float16)  # noqa: E731  (exact: fp16-valued carriers)
    return {'E': f16(E), 'D': f16(d), 'S0': f16(S0)}
