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

"""Masked MXKN inference and in-memory QAT bundle conversion to CUDA parameters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from . import mxkn_chain, mxkn_g4b
from .mxkn_lib import _RUN_LOCK, EN


def set_mask(vlo: torch.Tensor | None=None, vhi: torch.Tensor | None=None, H: int | None=None) -> None:
    EN.update(vlo=None if vlo is None else vlo.long().cuda(), vhi=None if vhi is None else vhi.long().cuda(), H=H)

CHUNK = 64      # samples per golden call (MLsim deploy.load_chain)

def make_run(params: dict[str, torch.Tensor], clamp: str, chunk: int=CHUNK) -> Callable[[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int], torch.Tensor]:
    """CUDA parameter set -> run(X0 [S,8,rows] (fp16 values), vlo [S], vhi [S] (or None), rows) -> Y [S,8,rows] fp32
    (fp16 values).  Every sample is independent (MXKN is batch invariant)."""
    params = {k: v.cuda() for k, v in params.items()}
    device = next(iter(params.values())).device
    packed: dict[str, Any] | None = None

    def run(X0: torch.Tensor, vlo: torch.Tensor | None, vhi: torch.Tensor | None, rows: int) -> torch.Tensor:
        nonlocal packed
        outs = []
        with _RUN_LOCK, torch.cuda.device(device), torch.inference_mode():
            if packed is None:
                packed = mxkn_g4b.pack(params, device, clamp)
            for b0 in range(0, X0.shape[0], chunk):
                b1 = min(X0.shape[0], b0 + chunk)
                if vlo is not None:
                    set_mask(vlo[b0:b1], vhi[b0:b1], int(rows))
                try:
                    tok = X0[b0:b1].permute(0, 2, 1).contiguous().half().cuda()
                    y = mxkn_chain.run_chain(tok, params, b1 - b0, int(rows), packed)
                finally:
                    set_mask()
                outs.append(y.float().cuda().permute(0, 2, 1).contiguous())
        return torch.cat(outs)
    return run


# ------------------------------------------------------------------------------------------------ .pt -> CUDA params
HC_HI_CLIP_KEY = 'embed_skip_feat.direct_norm._pw.hc_hi'

def cuda_params(Pu: dict[str, torch.Tensor], state: tuple[dict[str, float], dict[str, torch.Tensor], dict[str, Any]], fp16_ops: Sequence[str], abi8: str, abi8_scales: dict[str, Any] | None=None, p2_fold: bool=True, cfg: dict[str, Any] | None=None) -> dict[str, torch.Tensor]:
    """Pu: trained HC params (QAT convert hc_params_qat.pt 'P', fp32 on cuda); state: (sA, adj, meta) of the fp8 state;
    abi8: modes string; abi8_scales: {name: scale} (abi8_scales_init.pt 'scales'); cfg: hc numerics cfg (meta.cfg).
    -> ordered {name: tensor} (f32 / i32 / u8 on cuda) = what export_e2e12_hc.main + export_e2e12_abi8.dump write to
    params.bin, in the same order (the exporter's code, minus its fixture / report part)."""
    from .. import abi8_lib as A8
    from .. import fp8_lib as L
    from .. import ref12_abi8 as RA
    from .. import ref12_hc as H
    from .. import ref12_hc_fp8 as RH8
    if cfg is not None:
        H.configure('v0')
        H.configure(None, **cfg)
    sA, adj, _ = state
    Pq = RH8.setup(Pu, state, fp16_ops=fp16_ops)                       # export_e2e12_hc.main
    _, codes, sW = RH8.quantize_params(Pu, adj)                        # on the GPU (CPU differs by 1 ulp in sW)
    params = {}
    qw = {n + '.weight' for n in L.QNAMES}
    for k, v in Pu.items():
        if k not in qw or any(k == f + '.weight' for f in fp16_ops):
            params[k] = v
    params.update(smooth_tensors(Pu))
    for n in L.QNAMES:
        params[n + '.weight_q'] = codes[n]
        params[n + '.weight_scale'] = sW[n].float()
        params[n + '.act_scale'] = torch.tensor(float(sA[L.act_key(n)]), dtype=torch.float32)
    # export_e2e12_abi8: CFG built on the first run_chain call, i.e. from the dequantised Pq
    acfg = A8.make_cfg(A8.parse_modes(abi8), abi8_scales or {}, Pq, RH8.ST.sA, p2_fold=p2_fold)
    RA.CFG = acfg
    for n, spec in acfg.items():
        if spec['mode'] == 'qop':
            q = spec['qop']
            params[n + '.abi_scale'] = torch.tensor(q['sA'], dtype=torch.float32)
            if q['kind'] == 'pn_plain':
                mul, add = A8.deq_affine(q)
                params[n + '.abi_deq_mul'] = mul.float()
                params[n + '.abi_deq_add'] = add.float()
            elif q['kind'] == 'pn_smooth':
                s = q['sA']
                C_ = q['a'].numel()
                params[n + '.abi_enc_mul'] = (q['a'] / s).float()
                params[n + '.abi_enc_add'] = (q['b'] / s).float()
                for kk in ('lo', 'hi', 'tlo', 'thi'):
                    params[n + '.abi_enc_' + kk] = (q[kk].float().cpu() / s).expand(C_).contiguous()
            elif q['kind'] in ('pn_hard', 'pn_poly'):
                s = q['sA']
                params[n + '.abi_enc_mul'] = (q['a'] / s).float()
                params[n + '.abi_enc_add'] = (q['b'] / s).float()
                params[n + '.abi_enc_lo'] = (q['lo'] / s).float()
                params[n + '.abi_enc_hi'] = (q['hi'] / s).float()
                if q['kind'] == 'pn_poly':
                    params[n + '.abi_enc_klo'] = (q['klo'] / s).float()
                    params[n + '.abi_enc_khi'] = (q['khi'] / s).float()
        else:
            s = spec['scale']
            params[n + '.abi_scale'] = s.float().cpu() if torch.is_tensor(s) else torch.tensor(float(s), dtype=torch.float32)
    out = {}
    for k, t in params.items():                                        # params.bin storage types: u8, i32, f32
        t = t.detach().contiguous()
        t = t if t.dtype == torch.uint8 else t.to(torch.int32) if t.dtype in (torch.int64, torch.int32) else t.to(torch.float32)
        out[k] = t.cuda()
    return out

def smooth_tensors(P: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """= export_e2e12_hc.smooth_tensors (copied: that module imports load_model, i.e. needs the folded torch model):
    explicit fp32 constants of every SMOOTH (sqrt) clamp site."""
    import torch.nn.functional as F

    from .. import ref12_hc as H
    from . import hc_lib as HL
    sp = lambda t: F.softplus(t) + 1e-4
    out = {}
    for site in HL.all_sites():
        fam = HL.site_family(site)
        if fam == 'pn':
            if H.mode_of('pn', site) != 'smooth' or site + '.fold_lo' in P:
                continue
            out.update({site + '.sm_lo': P[site + '.clamp_a'], site + '.sm_hi': P[site + '.clamp_b'],
                        site + '.sm_tlo': sp(P[site + '.clamp_ta']), site + '.sm_thi': sp(P[site + '.clamp_tb'])})
        elif fam == 'guard':
            if H.mode_of('guard', site) != 'smooth':
                continue
            blk, w = site.split('#')
            a = P[blk + '.clamp_a']
            out.update({'%s.sm_%s_lo' % (blk, w): a, '%s.sm_%s_hi' % (blk, w): a + F.softplus(P[blk + '.clamp_gap']),
                        '%s.sm_%s_tlo' % (blk, w): sp(P[blk + '.clamp_ta']), '%s.sm_%s_thi' % (blk, w): sp(P[blk + '.clamp_tb'])})
        else:
            if H.mode_of('gmc', site) != 'smooth':
                continue
            out.update({site + '.sm_hi': P[site + '.gmc_b'], site + '.sm_thi': sp(P[site + '.gmc_log_tau'].float())})
    return {k: v.detach().float() for k, v in out.items()}
