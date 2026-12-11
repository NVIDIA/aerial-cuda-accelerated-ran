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

"""Kernel-faithful FP8 encoder, bottleneck, and first decoder stages."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

from . import mxkn_lib as L
from .mxkn_lib import EN, _valid

f32 = np.float32
TINY = 2.0 ** -126



# ----------------------------------------------------------------------------- fp32 / fp16 elementwise (fp64 carriers, FTZ)
def ftz(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x.abs() < TINY, torch.copysign(torch.zeros_like(x), x), x)

def fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return ftz(L.fma32(a, b, c))

def mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(L.rn32(a.double() * b.double()))

def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(L.rn32(a.double() + b.double()))

def sub(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(L.rn32(a.double() - b.double()))

def fmin(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.minimum(a, b)

def fmax(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.maximum(a, b)

def c64(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-64.0, 64.0)

def e4(x: torch.Tensor) -> torch.Tensor:
    """cvt.rn.satfinite e4m3 of fp32 values -> e4m3 values (fp64)."""
    return L.e4m3_rn(x)

def h16(x: torch.Tensor) -> torch.Tensor:
    return L.rn16(x)

def hmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return L.hmul(a, b)

def hadd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return L.hadd(a, b)

def T(x: torch.Tensor | ArrayLike, dev: torch.device | str) -> torch.Tensor:
    """numpy float32 / torch -> fp64 tensor on dev"""
    if isinstance(x, np.ndarray) or np.isscalar(x):
        return torch.from_numpy(np.asarray(x, dtype=np.float64)).to(dev)
    return x.double().to(dev)

def gelu1(x: torch.Tensor) -> torch.Tensor:
    """f8c::gelu1 / skipf::gelu_ap as compiled (SASS): y = clamp(x,-2,2); t = fma(|y|, -3/37, 61/148); t = fma(y, t, 0.5); x*t"""
    y = x.clamp(-2.0, 2.0)
    t = fma(y.abs(), torch.full_like(y, -float(f32(3.0) / f32(37.0))), torch.full_like(y, float(f32(61.0) / f32(148.0))))
    t = fma(y, t, torch.full_like(y, 0.5))
    return mul(x, t)
_TB = [float(f32(-1382.0) / f32(155925.0)), float(f32(62.0) / f32(2835.0)), float(f32(-17.0) / f32(315.0)),
       float(f32(2.0) / f32(15.0)), float(f32(-1.0) / f32(3.0))]

def tanh_bf(x: torch.Tensor) -> torch.Tensor:
    """k04hc::tanh_bf as compiled (SASS): poly for |x| < 0.3, else 1 - 2*rcp(ex2(|x|*2.885..) + 1) as ONE FFMA."""
    ax = x.abs()
    x2 = mul(x, x)
    p = fma(x2, torch.full_like(x, _TB[0]), torch.full_like(x, _TB[1]))
    p = fma(x2, p, torch.full_like(x, _TB[2]))
    p = fma(x2, p, torch.full_like(x, _TB[3]))
    p = fma(x2, p, torch.full_like(x, _TB[4]))
    small = torch.copysign(fma(mul(ax, x2), p, ax), x)
    e = L.prim('exp2f_fm', mul(ax, torch.full_like(x, float(f32(2.8853900817779268)))))
    r = L.prim('rcp_approx_ftz', add(e, torch.ones_like(e)))
    big = torch.copysign(fma(r, torch.full_like(r, -2.0), torch.ones_like(r)), x)
    return torch.where(ax < float(f32(0.3)), small, big)

def softclamp_acc(x: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """k56u5::softclamp_acc under --use_fast_math (SASS): beta * MUFU.TANH(c64(x) * MUFU.RCP(beta))"""
    x = c64(x)
    return mul(beta, L.prim('tanh_approx_f32', mul(x, L.prim('rcp_approx_ftz', beta.expand_as(x)))))

def hguard(v: torch.Tensor, g: Sequence[torch.Tensor]) -> torch.Tensor:
    """max(min(fma(alpha, v, beta), hi), lo), g = (alpha, beta, lo, hi) broadcast tensors"""
    return fmax(fmin(fma(g[0], v, g[1]), g[3]), g[2])

def smin_f(v: torch.Tensor, b: torch.Tensor, k: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """fused poly smin (k78v6 / spec r19 form): t = max(k - |v-b|, 0); fma(-(t*t), c, min(v, b)), c = RN32(0.25/k) host double"""
    t = fmax(sub(k, sub(v, b).abs()), torch.zeros_like(v))
    return fma(-mul(t, t), c, fmin(v, b))

def smax_f(v: torch.Tensor, a: torch.Tensor, k: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    t = fmax(sub(k, sub(v, a).abs()), torch.zeros_like(v))
    return fma(mul(t, t), c, fmax(v, a))

def exp_trick(s: torch.Tensor) -> torch.Tensor:
    """spec exp_approx on fp16 s: t = clamp(RN16(RN16(s*0.044921875) + 1.30078125), 1.03125, 1.5693359375);
    e = half bits((bits(t) - 0x3C00) << 5)"""
    t = hadd(hmul(s, torch.full_like(s, 0.044921875)), torch.full_like(s, 1.30078125))
    t = t.clamp(1.03125, 1.5693359375)
    b = t.half().view(torch.int16).to(torch.int32)
    e = ((b - 0x3C00) << 5).to(torch.int16).view(torch.float16)
    return e.double()



# ----------------------------------------------------------------------------- MMA helpers
def gemm8(A: torch.Tensor, W: torch.Tensor, order: Sequence[int] | None=None) -> torch.Tensor:
    """A [..., M, K] e4m3 values, W [K, N] (or batched) e4m3 values; one f16 chain over the K32 steps (consecutive 32 K indices
    each) in chain order `order` (default 0..K/32-1)"""
    K = A.shape[-1]
    ks = L.k_steps(K, 32)
    if order is not None:
        ks = [ks[i] for i in order]
    return L.mma_chain(A, W, 'e4m3', 'f16', ks)

def hmma(A: torch.Tensor, Bm: torch.Tensor, acc: torch.Tensor | None=None) -> torch.Tensor:
    """one m16n8k16 f16 x f16 -> f16 instruction per output element over all 16 K indices (A [..., M, 16], B [..., 16, N])"""
    if acc is None:
        acc = torch.zeros(A.shape[:-1] + (Bm.shape[-1],), dtype=torch.float64, device=A.device)
    return L.mma_step(acc, A.double(), Bm.double(), 'f16', 'f16')

def swin_src_row(p: ArrayLike, Lr: int) -> np.ndarray:
    return np.clip(np.asarray(p), 0, Lr - 1)



# ----------------------------------------------------------------------------- host pack (numpy float32, packers' op order)
def _np(P: dict[str, torch.Tensor], k: str) -> np.ndarray:
    return P[k].detach().cpu().numpy()

def _w8(P: dict[str, torch.Tensor], k: str, dev: torch.device | str) -> torch.Tensor:
    return L.e4m3_from_codes(P[k + '.weight_q'].contiguous()).to(dev)

def _norm(P: dict[str, torch.Tensor], nm: str, sa: np.ndarray | np.float32) -> tuple[np.ndarray, np.ndarray]:
    sq, w, b = _np(P, nm + '.running_sqmean'), _np(P, nm + '.weight'), _np(P, nm + '.bias')
    s = (f32(1.0) / np.sqrt(sq + f32(1e-3))) * w / sa
    return s.astype(f32), (b / sa).astype(f32)

def _guard(P: dict[str, torch.Tensor], blk: str, which: str, C: int=128) -> list[np.ndarray]:
    p = blk + 'hc_' + which + '_'
    lo, hi = _np(P, p + 'lo'), _np(P, p + 'hi')
    al = _np(P, p + 'alpha') if (p + 'alpha') in P else np.ones(C, f32)
    be = _np(P, p + 'beta') if (p + 'beta') in P else np.zeros(C, f32)
    return [al, be, lo, hi]

def _tanh_hard(P: dict[str, torch.Tensor], mod: str, C: int=128) -> list[np.ndarray] | None:
    t = mod + '.hc_tanh_'
    if (t + 'hi') not in P:
        return None
    hi = _np(P, t + 'hi')
    lo = _np(P, t + 'lo') if (t + 'lo') in P else -hi
    al = _np(P, t + 'alpha') if (t + 'alpha') in P else np.ones(C, f32)
    be = _np(P, t + 'beta') if (t + 'beta') in P else np.zeros(C, f32)
    return [al, be, lo, hi]

def _btab(P: dict[str, torch.Tensor], blk: str, W: int) -> torch.Tensor:
    """relative-position bias table val[m] - max(0, max val) -> fp16, m = j - i + W - 1 (Toeplitz check as the packers)"""
    pe = _np(P, blk + 'window_attention.pos_embedding').reshape(-1, 2 * W - 1)
    ri = _np(P, blk + 'window_attention.relative_indices').reshape(W, W, 2)
    tabs = []
    for hd in range(pe.shape[0]):
        val = np.zeros(2 * W, f32)
        seen = -np.ones(2 * W, np.int64)
        mx = f32(0.0)
        for i in range(W):
            for j in range(W):
                pidx = int(ri[i, j, 0]) + int(ri[i, j, 1])
                m = j - i + W - 1
                assert seen[m] < 0 or seen[m] == pidx, 'relative index not Toeplitz'
                seen[m] = pidx
                val[m] = pe[hd, pidx]
                mx = max(mx, val[m])
        tabs.append(torch.from_numpy((val[:2 * W - 1] - mx).astype(f32)).half().double())
    return torch.stack(tabs)          # [heads][2W-1] fp16 values

def _swin_pack(P: dict[str, torch.Tensor], blk: str, dev: torch.device | str, W: int) -> dict[str, Any]:
    q = blk + 'window_attention.to_qkv'
    o = blk + 'window_attention.to_out'
    n0 = blk + 'feed_forward.net.0'
    n2 = blk + 'feed_forward.net.2'
    sa_q, sa_o, sa_1, sa_2 = (_np(P, x + '.act_scale').astype(f32).reshape(()) for x in (q, o, n0, n2))
    qs = _np(P, blk + 'window_attention.query_scale')
    qkv = (sa_q * _np(P, q + '.weight_scale')).astype(f32)
    qkv = (qkv * np.concatenate([np.repeat(qs, 16), np.ones(192, f32)]).astype(f32)).astype(f32)
    d = dict(
        n1=_norm(P, blk + 'window_norm', sa_q), n2=_norm(P, blk + 'ff_norm', sa_1),
        qk=(qkv[:96] * qkv[96:192]).astype(f32), vo=(qkv[192:] / sa_o).astype(f32),
        out=((sa_o * _np(P, o + '.weight_scale')).astype(f32), _np(P, o + '.bias')),
        f1=((sa_1 * _np(P, n0 + '.weight_scale')).astype(f32), _np(P, n0 + '.bias')),
        f2=((sa_2 * _np(P, n2 + '.weight_scale')).astype(f32), _np(P, n2 + '.bias')),
        inv_sa_f2=f32(1.0) / sa_2,
        ga=_guard(P, blk, 'attn'), gf=_guard(P, blk, 'ffn'),
        Wqkv=_w8(P, q, dev).reshape(288, 128).t().contiguous(), Wout=_w8(P, o, dev).reshape(128, 96).t().contiguous(),
        Wf1=_w8(P, n0, dev).reshape(256, 128).t().contiguous(), Wf2=_w8(P, n2, dev).reshape(128, 256).t().contiguous(),
        btab=_btab(P, blk, W).to(dev))
    return d

def _ps1_enc(P: dict[str, torch.Tensor]) -> tuple[int, list[np.ndarray], list[np.ndarray] | None]:
    """PS1 consumer-ready encode mode / constants as the kernels' pack_ps1_enc (mx_g2.cuh = g2_mid_v6s.cuh):
    0 hard / pt, 1 poly {klo, khi, clo, chi} (c = RN32(0.25/k) from double, k <= 0 -> 0), 2 smooth sqrt {tlo^2, thi^2} (fp32 t*t)."""
    pn = 'dec_stages.1.up.skip_norm'
    if 'PS1.abi_enc_mul' not in P:
        inv = f32(1.0) / _np(P, 'PS1.abi_scale').astype(f32).reshape(())
        return 0, [np.full(64, inv, f32), np.zeros(64, f32), np.full(64, -np.inf, f32), np.full(64, np.inf, f32)], None
    enc = [_np(P, 'PS1.abi_enc_' + x).astype(f32) for x in ('mul', 'add', 'lo', 'hi')]
    if 'PS1.abi_enc_klo' in P and 'PS1.abi_enc_khi' in P:
        kl, kh = _np(P, 'PS1.abi_enc_klo'), _np(P, 'PS1.abi_enc_khi')
        cq = lambda k: np.where(k > 0, (0.25 / np.where(k > 0, k, 1).astype(np.float64)), 0.0).astype(f32)
        return 1, enc, [kl, kh, cq(kl), cq(kh)]
    encs = 'PS1.abi_enc_thi' in P and 'PS1.abi_enc_tlo' in P
    if encs or (all((pn + x) not in P for x in ('.hc_lo', '.hc_hi', '.hc_klo', '.hc_khi')) and (pn + '.clamp_ta') in P):
        if encs:
            lo, hi = enc[2], enc[3]
            tl, th = _np(P, 'PS1.abi_enc_tlo').astype(f32), _np(P, 'PS1.abi_enc_thi').astype(f32)
        else:
            sp = lambda x: x if x > 20.0 else math.log1p(math.exp(x))
            sA = f32(_np(P, 'dec_stages.1.up.cg_reduce.act_scale').reshape(()))
            smv = lambda n, d: f32(_np(P, pn + n).reshape(-1)[0]) if (pn + n) in P else f32(d)
            g = lambda n: float(_np(P, pn + n).reshape(-1)[0])
            lo = np.full(64, smv('.sm_lo', g('.clamp_a')) / sA, f32)
            hi = np.full(64, smv('.sm_hi', g('.clamp_b')) / sA, f32)
            tl = np.full(64, smv('.sm_tlo', np.float32(sp(g('.clamp_ta')) + float(f32(1e-4)))) / sA, f32)
            th = np.full(64, smv('.sm_thi', np.float32(sp(g('.clamp_tb')) + float(f32(1e-4)))) / sA, f32)
        enc = [enc[0], enc[1], lo, hi]
        return 2, enc, [(tl * tl).astype(f32), (th * th).astype(f32)]
    return 0, enc, None

def sqrt_ap(x: torch.Tensor) -> torch.Tensor:
    """sqrt.approx.ftz.f32 (MUFU) on fp32 values"""
    return L.prim('sqrt_approx_ftz', x)

def smooth_enc(v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, tl2: torch.Tensor, th2: torch.Tensor) -> torch.Tensor:
    """kernel smooth_enc (spec ref12_hc smin_sqrt / smax_sqrt op order, fp32 RN, sqrt.approx.ftz): smax(smin(v, hi, thi), lo, tlo)"""
    d = sub(v, hi)
    r = sqrt_ap(add(mul(d, d), th2))
    y = mul(torch.full_like(v, 0.5), sub(add(v, hi), r))
    d = sub(y, lo)
    r = sqrt_ap(add(mul(d, d), tl2))
    return mul(torch.full_like(v, 0.5), add(add(y, lo), r))

def pack(P: dict[str, torch.Tensor], dev: torch.device | str='cuda') -> dict[str, Any]:
    'Pack the supported mx2c G2 constants and FP8 weights without changing rounding order.'
    C = {}
    t = lambda x: T(x, dev)
    # ---- K3
    pm = 'enc_stages.1.pool.linear'
    sa = _np(P, pm + '.act_scale').astype(f32).reshape(())
    w = _w8(P, pm, dev).reshape(128, 64, 4)                        # [o][c][i], weight column c*4+i
    k3 = _swin_pack(P, 'enc_stages.2.swin.block.', dev, 16)
    k3['Wpm'] = w.permute(2, 1, 0).reshape(256, 128).contiguous()   # K index k' = i*64 + c
    k3['pm'] = ((sa * _np(P, pm + '.weight_scale')).astype(f32), _np(P, pm + '.bias'))
    k3['inv_sa_pm'] = f32(1.0) / sa                                    # fp16-S1 input: A = e4m3(hmul2(S1, fp16(1/sA)))
    C['k3'] = k3
    # ---- K4
    blk = 'bottleneck.swin.blocks.0.'
    names = dict(pm='enc_stages.2.pool.linear', bd=blk + 'dense', pw=blk + 'pw', op=blk + 'out_pw', ps='dec_stages.0.up.linear')
    a = {k: _np(P, v + '.act_scale').astype(f32).reshape(()) for k, v in names.items()}
    s = {k: _np(P, v + '.weight_scale') for k, v in names.items()}
    b = {k: _np(P, v + '.bias') for k, v in names.items()}
    sq, nw, nb = _np(P, blk + 'norm.running_sqmean'), _np(P, blk + 'norm.weight'), _np(P, blk + 'norm.bias')
    assert (blk + 'norm.fold_lo') not in P, 'folded params not supported'
    hc = (blk + 'norm.hc_lo') in P and (blk + 'norm.hc_hi') in P
    hlo = _np(P, blk + 'norm.hc_lo') if hc else np.full(128, _np(P, blk + 'norm.clamp_a'), f32)
    hhi = _np(P, blk + 'norm.hc_hi') if hc else np.full(128, _np(P, blk + 'norm.clamp_b'), f32)
    iBD = f32(1.0) / a['bd']
    k4 = dict(
        pm=((a['pm'] * s['pm']).astype(f32), b['pm']),
        sc=((1.0 / np.sqrt(sq.astype(np.float64) + 1e-3) * nw.astype(np.float64)).astype(f32) * iBD).astype(f32),
        sh=(nb * iBD).astype(f32), lo=(hlo * iBD).astype(f32), hi=(hhi * iBD).astype(f32),
        bd=((a['bd'] * s['bd']).astype(f32), b['bd']),
        beta=(np.abs(_np(P, blk + 'beta')) + f32(1e-4)).astype(f32),
        out=((a['op'] * s['op']).astype(f32), b['op']),
        pw=((a['pw'] * s['pw']).astype(f32), b['pw']),
        ps=((a['ps'] * s['ps']).astype(f32), b['ps']),                 # PyTorch out channel c*2+f
        inv_pm=f32(1.0) / a['pm'], inv_pw=f32(1.0) / a['pw'], inv_op=f32(1.0) / a['op'], inv_ps=f32(1.0) / a['ps'],
        th=_tanh_hard(P, 'bottleneck.swin.blocks.0'))
    assert float(np.log2(a['pm'])) == round(float(np.log2(a['pm']))), 'S2Q needs a power-of-two enc_stages.2.pool sA'
    k4['sa_pm'] = a['pm']
    wpm = _w8(P, names['pm'], dev).reshape(128, 128, 2)                # [o][c][i], in channel c*2+i
    k4['Wpm'] = wpm.permute(2, 1, 0).reshape(256, 128).contiguous()  # k' = i*128 + c
    wbd = _w8(P, names['bd'], dev)                                     # [19][8][16][16] = [t][g][c][n]
    wb = torch.zeros(20, 8, 16, 16, dtype=torch.float64, device=dev)
    wb[:19] = wbd
    k4['Wbd'] = wb.permute(1, 0, 2, 3).reshape(8, 320, 16).contiguous()   # [g][t*16+c][n]
    k4['Wpw'] = _w8(P, names['pw'], dev).reshape(256, 128).t().contiguous()
    k4['Wop'] = _w8(P, names['op'], dev).reshape(128, 128).t().contiguous()
    k4['Wps'] = _w8(P, names['ps'], dev).reshape(256, 128).t().contiguous()
    C['k4'] = k4
    # ---- K5
    pfx = 'dec_stages.0.up'
    bdn, vn, gn, pn = pfx + '.skip_geglu_dw.0', pfx + '.skip_geglu_v', pfx + '.skip_geglu_g', pfx + '.skip_post_conv'
    sa_bd, sa_vg, sa_g, sa_p = (_np(P, x + '.act_scale').astype(f32).reshape(()) for x in (bdn, vn, gn, pn))
    assert sa_vg == sa_g
    sn = pfx + '.skip_norm'
    sq, w5, b5 = _np(P, sn + '.running_sqmean'), _np(P, sn + '.weight'), _np(P, sn + '.bias')
    k5 = dict(
        pn_s=((f32(1.0) / np.sqrt(sq + f32(1e-3))) * w5 / sa_bd).astype(f32), pn_b=(b5 / sa_bd).astype(f32),
        pn_lo=(_np(P, sn + '.hc_lo') / sa_bd).astype(f32), pn_hi=(_np(P, sn + '.hc_hi') / sa_bd).astype(f32),
        bd_s=((sa_bd * _np(P, bdn + '.weight_scale')) / sa_vg).astype(f32), bd_b=(_np(P, bdn + '.bias') / sa_vg).astype(f32),
        v=((sa_vg * _np(P, vn + '.weight_scale')).astype(f32), _np(P, vn + '.bias')),
        g=((sa_vg * _np(P, gn + '.weight_scale')).astype(f32), _np(P, gn + '.bias')),
        beta=(np.abs(_np(P, pfx + '.soft_clamp_beta')) + f32(1e-4)).astype(f32),
        p=((sa_p * _np(P, pn + '.weight_scale')).astype(f32), _np(P, pn + '.bias')),
        inv_sa_post=f32(1.0) / sa_p, th=_tanh_hard(P, pfx))
    wbd5 = _w8(P, bdn, dev)                                            # [33][16][16][16] = [t][g][c][n]
    wb5 = torch.zeros(34, 16, 16, 16, dtype=torch.float64, device=dev)
    wb5[:33] = wbd5
    k5['Wbd'] = wb5.permute(1, 0, 2, 3).reshape(16, 34 * 16, 16).contiguous()   # [g][t*16+c][n]
    Wv = _w8(P, vn, dev).reshape(128, 256)
    Wg = _w8(P, gn, dev).reshape(128, 256)
    perms, Ws = [], []
    for G in range(4):
        hf = G >> 1
        sl = lambda i: [hf, 2 + hf, 1 - hf, 3 - hf][i >> 1]
        perm = torch.cat([torch.arange(32) + 32 * (2 * sl(i) + (i & 1)) for i in range(8)])
        perms.append(perm)
        Ws.append(torch.cat([Wv[32 * G:32 * G + 32], Wg[32 * G:32 * G + 32]], 0)[:, perm.to(dev)].t())   # [256 k][64 n]
    k5['vg_perm'] = torch.stack(perms).to(dev)
    k5['Wvg'] = torch.stack(Ws).contiguous()                 # [4][256][64]: n 0..31 v ch 32G+n, 32..63 g
    Wc = _w8(P, pn, dev).reshape(128, 32, 3)                            # [o][c][t]
    k5['Wpost'] = Wc.reshape(4, 32, 32, 3).permute(0, 3, 2, 1).contiguous()   # [G][t][c][o32]
    k5['u0_scale'] = _np(P, 'U0.abi_scale').astype(f32).reshape(())
    k5['inv_u0'] = f32(1.0) / k5['u0_scale']
    C['k5'] = k5
    # ---- K6
    k6 = _swin_pack(P, 'dec_stages.0.swin.block.', dev, 32)
    psn = 'dec_stages.1.up.linear'
    sa_ps = _np(P, psn + '.act_scale').astype(f32).reshape(())
    k6['ps'] = ((sa_ps * _np(P, psn + '.weight_scale')).astype(f32), _np(P, psn + '.bias'))   # out channel c*4+i
    k6['inv_sa_ps'] = f32(1.0) / sa_ps
    k6['Wps'] = _w8(P, psn, dev).reshape(256, 128).t().contiguous()
    k6['ps1_scale'] = _np(P, 'PS1.abi_scale').astype(f32).reshape(())
    k6['enc_mode'], k6['enc'], k6['enc_k'] = _ps1_enc(P)
    C['k6'] = k6

    # numpy -> device fp64 (recursively)
    def conv(x: dict[str, Any] | list[torch.Tensor | np.ndarray] | tuple[torch.Tensor | np.ndarray, ...] | torch.Tensor | np.ndarray | np.floating | float | int | None) -> dict[str, Any] | list[torch.Tensor | np.ndarray] | tuple[torch.Tensor | np.ndarray, ...] | torch.Tensor | np.ndarray | np.floating | float | int | None:
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(conv(v) for v in x)
        if isinstance(x, np.ndarray) or isinstance(x, (np.floating, float)):
            return t(x)
        return x
    return conv(C)

def _swin_attn(N: torch.Tensor, Wqkv: torch.Tensor, W: int, hp: dict[str, Any], order: Sequence[int] | None=None) -> torch.Tensor:
    """windowed attention.  N [B, P, 128] e4m3 values of the padded positions (P = nw*W).  Returns ATT codes values
    [B, P, 96] (all padded positions; callers keep their real rows).  hp: qk, vo, btab."""
    Bc, Pn, _ = N.shape
    nw = Pn // W
    q = gemm8(N, Wqkv[:, :96], order)
    k = gemm8(N, Wqkv[:, 96:192], order)
    v = gemm8(N, Wqkv[:, 192:], order)
    qs = h16(mul(q, hp['qk']))                                         # q' = RN16(acc_q * sq*sk)

    def hw(x: torch.Tensor) -> torch.Tensor:                                                         # [B, P, 96] -> [B, nw, 6, W, 16]
        return x.view(Bc, nw, W, 6, 16).permute(0, 1, 3, 2, 4)
    qh, kh, vh = hw(qs), hw(k), hw(v)
    ii = torch.arange(W, device=N.device)
    m = (ii.view(1, W) - ii.view(W, 1)) + W - 1                        # [i][j] -> j - i + W - 1
    bias = hp['btab'][:, m]                                            # [6, W, W]
    S = hmma(qh, kh.transpose(-1, -2))                                 # [B, nw, 6, W(i), W(j)]: K = 16 head dims, one instr
    S = hadd(S, bias.view(1, 1, 6, W, W).expand_as(S))
    E = exp_trick(S)
    if EN["vlo"] is not None:
        pp = torch.arange(Pn, device=N.device) - (16 if W == 32 else 0)
        E = E * _valid(pp, EN["Lr"], 5, EN["sl"]).view(Bc, nw, 1, 1, W)
    # fp32 row sums in the kernel's lane order: per 16-key tile, lane t: ((e[2t] + e[2t+1]) + e[2t+8]) + e[2t+9]; tiles summed
    # tile 0 then tile 1 per lane; then (P0 + P1) + (P2 + P3) over the lane quad
    Et = E.view(E.shape[:-1] + (W // 16, 2, 4, 2))                     # key j = 16*tile + 8*hi + 2*t + u
    part = add(add(add(Et[..., 0, :, 0], Et[..., 0, :, 1]), Et[..., 1, :, 0]), Et[..., 1, :, 1])   # [..., tile, t]
    lane = part[..., 0, :]
    for tl in range(1, W // 16):
        lane = add(lane, part[..., tl, :])
    tot = add(add(lane[..., 0], lane[..., 1]), add(lane[..., 2], lane[..., 3]))
    inv = L.rn32(1.0 / fmax(tot, torch.full_like(tot, float(f32(6.2e-5)))))   # __frcp_rn
    Pm = h16(mul(E, inv.unsqueeze(-1)))
    att = None                                                         # P.V: one f16 chain over 16-key steps
    for tl in range(W // 16):
        att = hmma(Pm[..., 16 * tl:16 * tl + 16], vh[..., 16 * tl:16 * tl + 16, :], att)
    att = att.permute(0, 1, 3, 2, 4).reshape(Bc, Pn, 96)
    return e4(mul(att, hp['vo']))

def _ffn_tail(N2: torch.Tensor, hp: dict[str, Any]) -> torch.Tensor:
    """FFN net.0 + GELU -> HID codes -> net.2 (+ bias): returns y = fma(acc, s, b) (fp32) for the residual epilogue"""
    h = fma(gemm8(N2, hp['Wf1']), hp['f1'][0], hp['f1'][1])
    hid = e4(mul(gelu1(h), hp['inv_sa_f2']))
    return fma(gemm8(hid, hp['Wf2']), hp['f2'][0], hp['f2'][1])

def k3(s1v: torch.Tensor, C: dict[str, Any], Lr: int) -> torch.Tensor:
    """S1 e4m3 values [B, 4*Lr, 64] -> S2 fp16 [B, Lr, 128]"""
    hp = C['k3']
    Bc = s1v.shape[0]
    A = s1v.reshape(Bc, Lr, 256)                                      # PM A row r = S1 rows 4r..4r+3 (k' = i*64 + c)
    x0 = fma(gemm8(A, hp['Wpm']), hp['pm'][0], hp['pm'][1])
    xres = h16(x0)
    n1 = e4(fma(x0, hp['n1'][0], hp['n1'][1]))
    nw = (Lr // 2 + 7) // 8
    src = torch.from_numpy(swin_src_row(np.arange(16 * nw), Lr)).to(s1v.device)
    att = _swin_attn(n1[:, src], hp['Wqkv'], 16, hp)[:, :Lr]
    o = fma(gemm8(att, hp['Wout']), hp['out'][0], hp['out'][1])
    v1 = hguard(add(o, xres), hp['ga'])
    x1 = h16(v1)
    n2 = e4(fma(v1, hp['n2'][0], hp['n2'][1]))
    y = _ffn_tail(n2, hp)
    return h16(hguard(add(y, x1), hp['gf']))

def k4(S2: torch.Tensor, C: dict[str, Any], Lb: int) -> torch.Tensor:
    """S2 fp16 [B, 2Lb, 128] -> PS0 fp16 [B, 2Lb, 128]"""
    hp = C['k4']
    Bc = S2.shape[0]
    dev = S2.device
    q8 = e4(hmul(S2, h16(hp['inv_pm'])))                               # e4m3(hmul2(S2, fp16(1/sA)))
    A = q8.reshape(Bc, Lb, 256)                                        # PM row r = [S2 2r | S2 2r+1] (k' = i*128 + c)
    zero = torch.zeros((), dtype=torch.float64, device=dev)
    y = fma(add(zero, gemm8(A, hp['Wpm'])), hp['pm'][0], hp['pm'][1])  # acc_flush: f = 0 + f32(c)
    xres = y
    bdi = e4(fmax(fmin(fma(y, hp['sc'], hp['sh']), hp['hi']), hp['lo']))
    # BlockDense k19 (replicate clamp), K32 step s = taps (2s, 2s+1) x 16 ch of the group; tap 19 has zero weights
    t = torch.arange(20, device=dev)
    rows = (torch.arange(Lb, device=dev).view(Lb, 1) + t.view(1, 20) - 9).clamp(0, Lb - 1)    # [Lb][20]
    X = bdi.view(Bc, Lb, 8, 16)[:, rows]                               # [B, Lb, 20, 8, 16]
    X = torch.where((t == 19).view(1, 1, 20, 1, 1), torch.zeros_like(X), X)
    A = X.permute(0, 3, 1, 2, 4).reshape(Bc, 8, Lb, 320)               # [B][g][row][t*16+c]
    acc = gemm8(A, hp['Wbd'])                                          # [B, 8, Lb, 16]
    acc = acc.permute(0, 2, 1, 3).reshape(Bc, Lb, 128)
    yb = fma(add(zero, acc), hp['bd'][0], hp['bd'][1])
    xd = e4(mul(c64(yb), hp['inv_pw']))
    # pw + GeGLU + softclamp
    avg = add(zero, gemm8(xd, hp['Wpw']))
    v = c64(fma(avg[..., :128], hp['pw'][0][:128], hp['pw'][1][:128]))
    g = c64(fma(avg[..., 128:], hp['pw'][0][128:], hp['pw'][1][128:]))
    yy = g.clamp(-2.0, 2.0)
    k1, k2 = float(f32(61.0 / 4.0 / 37.0)), float(f32(3.0 / 37.0))
    ge = mul(g, add(torch.full_like(g, 0.5), mul(yy, sub(torch.full_like(g, k1), mul(torch.full_like(g, k2), yy.abs())))))
    pr = c64(mul(v, ge))
    if hp['th'] is not None:
        th = hp['th']
        sc = fmax(fmin(add(mul(th[0].expand_as(pr), pr), th[1]), th[3]), th[2])
    else:
        bet = hp['beta']
        ibt = L.rn32(1.0 / bet)                                        # __frcp_rn
        a = mul(pr, ibt)
        sc = mul(bet.expand_as(pr), tanh_bf(a))
    xo = e4(mul(sc, hp['inv_op']))
    # out_pw + clamp + residual + clamp
    yo = fma(add(zero, gemm8(xo, hp['Wop'])), hp['out'][0], hp['out'][1])
    xy = e4(mul(c64(add(xres, c64(yo))), hp['inv_ps']))
    # PS (128 -> 256, out channel c*2+f) + depth-to-space: PS0 row 2r+f
    yp = fma(add(zero, gemm8(xy, hp['Wps'])), hp['ps'][0], hp['ps'][1])
    return h16(yp).view(Bc, Lb, 128, 2).permute(0, 1, 3, 2).reshape(Bc, 2 * Lb, 128)

def s2q(S2: torch.Tensor, C: dict[str, Any]) -> torch.Tensor:
    """S2:qop value K5 sees: the K4 PM codes e4m3(hmul2(S2, fp16(1/sA))) times sA (exact: sA = 2^k)"""
    hp = C['k4']
    return mul(e4(hmul(S2, h16(hp['inv_pm']))), hp['sa_pm'])

def k5(PS0: torch.Tensor, S2: torch.Tensor, C: dict[str, Any], Lr: int) -> torch.Tensor:
    """concat(PS0, S2) fp16 -> U0 codes values (e4m3 of u/U0.abi_scale) [B, Lr, 128]"""
    hp = C['k5']
    Bc = PS0.shape[0]
    dev = PS0.device
    zero = torch.zeros((), dtype=torch.float64, device=dev)
    X = torch.cat([PS0, S2], -1)
    x8 = e4(fmax(fmin(fma(X, hp['pn_s'], hp['pn_b']), hp['pn_hi']), hp['pn_lo']))
    # BlockDense k33 d2 (replicate clamp): tap t row R + 2t - 32; K32 step s = taps (2s, 2s+1); fp16 chains steps 0..8, 9..16
    t = torch.arange(34, device=dev)
    rows = (torch.arange(Lr, device=dev).view(Lr, 1) + 2 * t.clamp(max=32).view(1, 34) - 32).clamp(0, Lr - 1)
    Xg = x8.view(Bc, Lr, 16, 16)[:, rows]                              # [B, Lr, 34, 16 g, 16 c]
    Xg = torch.where((t == 33).view(1, 1, 34, 1, 1), torch.zeros_like(Xg), Xg)
    A = Xg.permute(0, 3, 1, 2, 4).reshape(Bc, 16, Lr, 34 * 16)
    ks = L.k_steps(34 * 16, 32)
    c1 = L.mma_chain(A, hp['Wbd'], 'e4m3', 'f16', ks[:9])
    c2 = L.mma_chain(A, hp['Wbd'], 'e4m3', 'f16', ks[9:])
    acc = add(add(zero, c1), c2).permute(0, 2, 1, 3).reshape(Bc, Lr, 256)
    y8 = e4(fma(acc, hp['bd_s'], hp['bd_b']))
    A = torch.stack([y8[..., hp['vg_perm'][G]] for G in range(4)], 1)   # [B, 4, Lr, 256]
    avg = add(zero, gemm8(A, hp['Wvg']))                         # [B, 4, Lr, 64]
    av = avg[..., :32].permute(0, 2, 1, 3).reshape(Bc, Lr, 128)
    ag = avg[..., 32:].permute(0, 2, 1, 3).reshape(Bc, Lr, 128)
    v = fma(av, hp['v'][0], hp['v'][1])
    g = fma(ag, hp['g'][0], hp['g'][1])
    x = mul(v, gelu1(g))
    if hp['th'] is not None:
        th = hp['th']
        z = mul(fmax(fmin(add(mul(th[0].expand_as(x), c64(x)), th[1]), th[3]), th[2]), hp['inv_sa_post'])
        z8 = e4(z)
    else:
        z8 = e4(mul(softclamp_acc(x, hp['beta']), hp['inv_sa_post']))
    # post conv (grouped 4 x 32 -> 32, k3, zero pad): chain over taps t = 0, 1, 2 (row R + t - 1)
    zp = torch.nn.functional.pad(z8, (0, 0, 1, 1))                     # [B, Lr+2, 128]
    A = torch.stack([zp[:, tt:tt + Lr] for tt in range(3)], 2).view(Bc, Lr, 3, 4, 32)   # [B, R, t, G, c]
    A = A.permute(0, 3, 1, 2, 4).reshape(Bc, 4, Lr, 96)                # k = t*32 + c
    Wp = hp['Wpost'].reshape(4, 96, 32)
    f = add(zero, gemm8(A, Wp)).permute(0, 2, 1, 3).reshape(Bc, Lr, 128)
    y = fma(f, hp['p'][0], hp['p'][1])
    return e4(mul(y, hp['inv_u0']))

def k6(u0v: torch.Tensor, C: dict[str, Any], Lr: int) -> torch.Tensor:
    """U0 code values [B, Lr, 128] -> PS1 codes u8 [B, 4Lr, 64]"""
    hp = C['k6']
    Bc = u0v.shape[0]
    dev = u0v.device
    u = hmul(u0v, h16(C['k5']['u0_scale']))                            # fp16 x = code * U0.abi_scale
    n1 = e4(fma(u, hp['n1'][0], hp['n1'][1]))
    k = Lr // 2
    nw = (k + 8 + 15) // 16                                            # dec0 windows of 32 at shift 16
    src = torch.from_numpy(swin_src_row(np.arange(32 * nw) - 16, Lr)).to(dev)
    att = _swin_attn(n1[:, src], hp['Wqkv'], 32, hp)[:, 16:16 + Lr]
    if True and Lr > 32:
        att[:, 32:] = _swin_attn(n1[:, src], hp['Wqkv'], 32, hp, order=[2, 3, 0, 1])[:, 16 + 32:16 + Lr]
    o = fma(gemm8(att, hp['Wout']), hp['out'][0], hp['out'][1])
    v1 = hguard(add(o, u), hp['ga'])
    x1 = h16(v1)
    n2 = e4(fma(v1, hp['n2'][0], hp['n2'][1]))
    y = _ffn_tail(n2, hp)
    x2 = e4(mul(hguard(add(y, x1), hp['gf']), hp['inv_sa_ps']))
    yp = fma(gemm8(x2, hp['Wps']), hp['ps'][0], hp['ps'][1])          # [B, Lr, 256], out channel o = c*4 + i
    yp = yp.view(Bc, Lr, 64, 4).permute(0, 1, 3, 2).reshape(Bc, 4 * Lr, 64)   # PS1 row 4R + i, channel c
    e = hp['enc']
    if hp['enc_mode'] == 2:
        vv = add(mul(yp, e[0]), e[1])
        ex = lambda t: t.expand_as(vv)
        vv = smooth_enc(vv, ex(e[2]), ex(e[3]), ex(hp['enc_k'][0]), ex(hp['enc_k'][1]))
    elif hp['enc_k'] is not None:
        vv = fma(yp, e[0], e[1])
        kk = [x.expand_as(vv) for x in hp['enc_k']]
        vv = smax_f(smin_f(vv, e[3].expand_as(vv), kk[1], kk[3]), e[2].expand_as(vv), kk[0], kk[2])
    else:
        vv = fmax(fmin(fma(yp, e[0], e[1]), e[3]), e[2])
    return h16(mul(vv, hp['ps1_scale'])).half()

def run(S1: torch.Tensor, P: dict[str, torch.Tensor], B: int, H: int, chunk: int=20, dev: torch.device | str='cuda', C: dict[str, Any] | None=None) -> dict[str, torch.Tensor]:
    'FP16 S1 [B,H/8,64] to consumer-ready FP16 PS1 using the mx2c K-step orders.'
    assert H % 64 == 0 and 64 <= H <= 1664
    Lr, Lb = H // 32, H // 64
    if C is None:
        C = pack(P, dev)
    S1 = S1.to(dev)[:B, :H // 8].contiguous()
    out = []
    EN["Lr"] = Lr
    for b0 in range(0, B, chunk):
        EN["sl"] = (b0, min(B, b0 + chunk))
        s1v = e4(hmul(L.rn16(S1[b0:b0 + chunk].double()), h16(C['k3']['inv_sa_pm'])))
        s2 = k3(s1v, C, Lr)
        ps0 = k4(s2, C, Lb)
        u0v = k5(ps0, s2q(s2, C), C, Lr)
        ps1 = k6(u0v, C, Lr)
        out.append(ps1)
    return {'PS1': torch.cat(out, 0)}
