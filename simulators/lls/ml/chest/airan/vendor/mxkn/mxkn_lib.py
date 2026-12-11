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

"""Exact MXKN numerical primitives.

Tensor-core model (sm_120):
  one mma.sync instruction (m16n8k16 f16 or m16n8k32 e4m3) computes, per output element,
      e   = max( expo(C), max_k expo(a_k) + expo(b_k) )      expo(x) = floor(log2|x|) clamped to the format's emin
                                                             (f16 inputs -14, e4m3 -6); zero operands/products ignored
      t_k = trunc_toward_zero(a_k*b_k / 2^(e-25)) * 2^(e-25)  (products exact), same for C
      s   = sum_k t_k + t_C                                  (exact)
      f32 accumulator: D = RZ_f32(s)        f16 accumulator: D = RN_f16(s)   (one rounding)
Hence a GEMM result depends on (i) which K indices share one instruction, (ii) the order of the instruction chain per
accumulator, (iii) the accumulator type, and (iv) how separate chains are combined -- the golden reproduces all four.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Sequence

import torch

_RUN_LOCK = threading.RLock()

E4M3_MAX = 448.0



# ----------------------------------------------------------------------------- exact roundings of fp64 carriers
def rn32(x: torch.Tensor) -> torch.Tensor:
    """fp64 -> nearest fp32 (single rounding, ties to even), returned as fp64."""
    return x.float().double()

def rz32(x: torch.Tensor) -> torch.Tensor:
    """fp64 -> fp32 toward zero, returned as fp64."""
    f = x.float()
    over = f.double().abs() > x.abs()
    f = torch.where(over, torch.nextafter(f, torch.zeros_like(f)), f)
    return f.double()

def rn16(x: torch.Tensor) -> torch.Tensor:
    """fp64 -> nearest fp16 with ONE rounding (torch's double->half cast rounds twice via float), ties to even;
    overflow -> +-inf (as __float2half_rn), subnormals exact."""
    x = x.double()
    ax = x.abs()
    _, e = torch.frexp(ax)                 # ax = m * 2^e, m in [0.5, 1)
    e = (e - 1).clamp_min(-14)             # exponent of the leading bit, subnormal floor
    q = torch.ldexp(torch.ones_like(ax), (e - 10).to(torch.int32))
    r = torch.round(ax / q) * q            # torch.round: half to even (exact: ax/q is exact)
    r = torch.where(r >= 65520.0, torch.full_like(r, float('inf')), r)
    r = torch.where(ax == 0, ax, r)
    return torch.copysign(r, x)

def fma32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """correctly rounded fp32 fma(a, b, c) on fp32-valued fp64 carriers (exact: product exact in fp64, the sum is
    computed with an error-free TwoSum and the sticky residual decides fp32 midpoint cases)."""
    a, b, c = a.double(), b.double(), c.double()
    p = a * b                               # exact (24+24 bits)
    s = p + c
    bp = s - c
    err = (p - bp) + (c - (s - bp))         # TwoSum: p + c == s + err exactly
    r32 = s.float()
    r = r32.double()
    # double rounding can only bite when s is exactly an fp32 midpoint: then the residual decides the side
    d = torch.sign(s - r)
    other = torch.nextafter(r32, r32 + d.float() * float('inf')).double()
    mid = (r + other) / 2
    fix = (d != 0) & (s == mid) & (torch.sign(err) == d)
    return torch.where(fix, other, r)

def mul32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.double() * b.double()).float().double()

def add32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.double() + b.double()).float().double()

def hfma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """fp16 fma (HFMA2): RN16(a*b + c) exactly (fp16 operands: product exact, the fp64 sum is exact)."""
    return rn16(a.double() * b.double() + c.double())

def hmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return rn16(a.double() * b.double())

def hadd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return rn16(a.double() + b.double())



# ----------------------------------------------------------------------------- E4M3
def e4m3_rn(x: torch.Tensor) -> torch.Tensor:
    """saturating RN-even E4M3 value of fp64/fp32 x (as cvt.rn.satfinite.e4m3x2.f32)."""
    x = x.float().clamp(-E4M3_MAX, E4M3_MAX)
    return x.to(torch.float8_e4m3fn).float().double()

def e4m3_codes(x: torch.Tensor) -> torch.Tensor:
    x = x.float().clamp(-E4M3_MAX, E4M3_MAX)
    return x.to(torch.float8_e4m3fn).view(torch.uint8)

def e4m3_from_codes(c: torch.Tensor) -> torch.Tensor:
    return c.view(torch.float8_e4m3fn).float().double()



# ----------------------------------------------------------------------------- tensor-core instruction model
def _expo(x: torch.Tensor, emin: int) -> torch.Tensor:
    """floor(log2|x|) clamped at emin; -inf (as a large negative) for zeros."""
    _, e = torch.frexp(x.abs())
    e = (e - 1).clamp_min(emin).double()
    return torch.where(x == 0, torch.full_like(e, -1e9), e)

def mma_step(acc: torch.Tensor, A: torch.Tensor, B: torch.Tensor, kind: str, acc_type: str) -> torch.Tensor:
    """one mma.sync per output element.  acc [..., M, N] (fp64 carrier of fp32 or fp16 values), A [..., M, k],
    B [..., k, N] (fp64 carriers of f16 or e4m3 values), k = 16 (f16) or 32 (e4m3; zero-pad short steps).
    kind 'f16'|'e4m3', acc_type 'f32'|'f16'.  Returns the new accumulator (fp64 carrier)."""
    emin_in = -14 if kind == 'f16' else -6
    ea = _expo(A, emin_in)                                 # [..., M, k]
    eb = _expo(B, emin_in)                                 # [..., k, N]
    ep = ea.unsqueeze(-1) + eb.unsqueeze(-3)               # [..., M, k, N]
    ec = _expo(acc, -126 if acc_type == 'f32' else -14)
    e = torch.maximum(ep.amax(-2), ec)                     # [..., M, N]
    zero = e < -1e8
    q = torch.ldexp(torch.ones_like(e), torch.where(zero, torch.zeros_like(e), e - 25).to(torch.int32))
    P = A.unsqueeze(-1) * B.unsqueeze(-3)                  # exact products [..., M, k, N]
    qs = q.unsqueeze(-2)
    s = (torch.trunc(P / qs) * qs).sum(-2) + torch.trunc(acc / q) * q
    s = torch.where(zero, torch.zeros_like(s), s)
    r = rz32(s) if acc_type == 'f32' else rn16(s)
    return r + 0.0          # hardware returns +0 when the result rounds to zero (observed by mx_g1); -0 + 0 = +0

def mma_chain(A: torch.Tensor, B: torch.Tensor, kind: str, acc_type: str, k_steps: Sequence[torch.Tensor | slice], acc0: torch.Tensor | None=None, m_chunk: int=2048) -> torch.Tensor:
    """sequential chain of mma steps over the K axis (A [..., M, K], B [..., K, N], K split in `k_steps` = list of
    index tensors / slices in chain order; each step must hold <= 16 (f16) / 32 (e4m3) indices, short steps are
    zero-padded which is exact).  acc0: initial accumulator [..., M, N] or None (zeros)."""
    M, N = A.shape[-2], B.shape[-1]
    outs = []
    for m0 in range(0, M, m_chunk):
        Am = A[..., m0:m0 + m_chunk, :].double()
        acc = torch.zeros(Am.shape[:-1] + (N,), dtype=torch.float64, device=A.device) if acc0 is None else\
            acc0[..., m0:m0 + m_chunk, :].double()
        for ks in k_steps:
            acc = mma_step(acc, Am[..., ks], B[..., ks, :].double(), kind, acc_type)
        outs.append(acc)
    return torch.cat(outs, -2)

def k_steps(K: int, step: int, order: Sequence[int] | torch.Tensor | None=None) -> list[torch.Tensor]:
    """consecutive K steps of `step` (16 or 32) over the (optionally permuted) K index order."""
    idx = torch.arange(K) if order is None else torch.as_tensor(order)
    return [idx[i:i + step] for i in range(0, K, step)]


# ----------------------------------------------------------------------------- hardware primitives (MUFU / libdevice)
_PRIMS = None
UNARY = dict(tanh_approx_f32=0, tanh_approx_f16=1, ex2_approx_ftz=2, rcp_approx_ftz=5, sqrt_approx_ftz=8, exp2f_fm=17)
BINARY = dict(div_fm=0, skf8_softclamp=4)
PRIMS_PATH = None   # libmxkn_prims.so, set by the lls entry point

def _prims() -> ctypes.CDLL:
    """ctypes handle of libmxkn_prims.so (mxkn_prims.cu built with the kernel nvcc flags)."""
    global _PRIMS
    if _PRIMS is None:
        if PRIMS_PATH is None:
            raise RuntimeError('libmxkn_prims.so is not loaded; build MXKN through its lls entry point')
        _PRIMS = ctypes.CDLL(PRIMS_PATH)
        for f in (_PRIMS.mxkn_unary, _PRIMS.mxkn_binary):
            f.restype = ctypes.c_int
    return _PRIMS

def prim(op: str, x: torch.Tensor, y: torch.Tensor | None=None) -> torch.Tensor:
    """elementwise hardware primitive on fp32 values (any float tensor; computed on CUDA), returns fp64 carrier."""
    dev = x.device if x.is_cuda else torch.device('cuda')
    xf = x.float().contiguous().to(dev)
    out = torch.empty_like(xf)
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    if y is None:
        rc = _prims().mxkn_unary(UNARY[op], ctypes.c_void_p(xf.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                                 ctypes.c_long(xf.numel()), st)
    else:
        yf = y.float().expand_as(x).contiguous().to(dev)
        rc = _prims().mxkn_binary(BINARY[op], ctypes.c_void_p(xf.data_ptr()), ctypes.c_void_p(yf.data_ptr()),
                                  ctypes.c_void_p(out.data_ptr()), ctypes.c_long(xf.numel()), st)
    if rc:
        raise RuntimeError('mxkn prim %s: cuda error %d' % (op, rc))
    return out.double().to(x.device)
EN = dict(vlo=None, vhi=None, H=None, sl=None, Lr=None)

def _valid(p: torch.Tensor, L: int, sh: int, sl: tuple[int, int]) -> torch.Tensor:
    """p: padded rows (any shape, long) -> [b, *p.shape] float valid (1/0) for samples sl."""
    lo = (EN['vlo'][sl[0]:sl[1]] >> sh).view(-1, *([1] * p.dim()))
    hi = (EN['vhi'][sl[0]:sl[1]] >> sh).view(-1, *([1] * p.dim()))
    r = p.clamp(0, L - 1).unsqueeze(0)
    return ((r >= lo) & (r <= hi)).double()
