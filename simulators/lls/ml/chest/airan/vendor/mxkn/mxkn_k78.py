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

"""Shared exact arithmetic and FP16 GEMM used by the mx2c decoder."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import ArrayLike

from . import mxkn_lib as X

F32 = np.float32
TINY = 2.0 ** -126



# ----------------------------------------------------------------------------- fp32 helpers (fp32 torch tensors, FTZ results)
def ftz(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t.abs() < TINY, torch.zeros_like(t) * torch.sign(t), t) if t.dtype == torch.float32 else t

def f(x: ArrayLike, dev: torch.device | str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)

def fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return ftz(X.fma32(a.double(), b.double(), c.double()).float())

def mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(a * b)

def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(a + b)

def sub(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ftz(a - b)

def c64(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, -64.0, 64.0)

def gelu_ap(x: torch.Tensor) -> torch.Tensor:                                   # skf8::gelu_ap (explicit rn ops)
    c1, c2 = float(F32(61.0) / F32(148.0)), float(F32(3.0) / F32(37.0))
    y = torch.clamp(x, -2.0, 2.0)
    return mul(x, add(torch.full_like(x, 0.5), mul(y, sub(torch.full_like(x, c1), mul(torch.full_like(x, c2), y.abs())))))

def clamp_poly(v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, klo: torch.Tensor, khi: torch.Tensor, clo: torch.Tensor, chi: torch.Tensor) -> torch.Tensor:   # k78v6 / mx_k78 smin_poly / smax_poly (device form)
    t = torch.clamp(sub(khi, sub(v, hi).abs()), min=0.0)
    s = sub(torch.minimum(v, hi), mul(mul(t, t), chi))
    t = torch.clamp(sub(klo, sub(s, lo).abs()), min=0.0)
    return add(torch.maximum(s, lo), mul(mul(t, t), clo))

def clamp_poly_fma(v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, klo: torch.Tensor, khi: torch.Tensor, clo: torch.Tensor, chi: torch.Tensor) -> torch.Tensor:   # mx_k78 enc1 (MXK78_ENC_FMA): s = fma(-(t*c), t, min(v, hi)) ...
    t = torch.clamp(sub(khi, sub(v, hi).abs()), min=0.0)
    s = fma(-mul(t, chi), t, torch.minimum(v, hi))
    t = torch.clamp(sub(klo, sub(s, lo).abs()), min=0.0)
    return fma(mul(t, clo), t, torch.maximum(s, lo))

def rn16f(x: torch.Tensor) -> torch.Tensor:                                     # fp32/fp64 -> fp16 value (single RN) as fp32 tensor
    return X.rn16(x.double()).float()

def poly_c(k: ArrayLike) -> np.ndarray:                                    # host: float(0.25 / double(k))
    k = np.asarray(k, dtype=np.float32).astype(np.float64)
    return np.divide(0.25, k, out=np.zeros_like(k), where=k > 0).astype(np.float32)

def npf(P: dict[str, torch.Tensor], name: str) -> np.ndarray:
    return P[name].detach().cpu().numpy().astype(np.float32)

def hard_tanh_consts(P: dict[str, torch.Tensor], pre: str, inv: np.float32) -> dict[str, np.ndarray]:                 # k78v6 hard_tanh_consts (std::fma on floats, exact in fp64)
    hh = npf(P, pre + 'hi')
    C = hh.size
    lo = npf(P, pre + 'lo') if pre + 'lo' in P else -hh
    al = npf(P, pre + 'alpha') if pre + 'alpha' in P else np.ones(C, np.float32)
    be = npf(P, pre + 'beta') if pre + 'beta' in P else np.zeros(C, np.float32)
    e1 = (al.astype(np.float64) * 64.0 + be).astype(np.float32)
    e0 = (al.astype(np.float64) * -64.0 + be).astype(np.float32)
    top, bot = np.maximum(e0, e1), np.minimum(e0, e1)
    return dict(a=al * inv, b=be * inv, hi=np.minimum(hh, top) * inv, lo=np.maximum(lo, bot) * inv)



# ----------------------------------------------------------------------------- phase B (K8 FP16 + PS linear FP16)
def gemm16(A: torch.Tensor, W: torch.Tensor, bias: ArrayLike, dev: torch.device | str) -> torch.Tensor:
    """A [M][64] fp16 values (fp32), W [O][64] fp32 weights (rn16 here), bias [O] -> f32 acc [M][O]: 4 instructions, kc ascending."""
    Wt = rn16f(W.to(dev)).double().t()
    acc0 = f(bias, dev).double().expand(A.shape[0], -1)
    return X.mma_chain(A.double(), Wt, 'f16', 'f32', X.k_steps(64, 16), acc0=acc0).float()
