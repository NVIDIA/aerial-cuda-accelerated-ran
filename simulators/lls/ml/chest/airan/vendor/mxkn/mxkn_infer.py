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

"""CUDA-order normalization with F10 padding and MXKN interpolation."""

from __future__ import annotations

import numpy as np
import torch

from ...padding import source_rows

K_INV_SQRT2 = np.float32(0.70710678)    # W:43 (0x3F3504F3)
EPS = np.float32(1e-9)                  # W:182
THREADS_IN = 256                        # W:36: wrapper-in block size (RMS reduction tree)



# ------------------------------------------------------------------------------------------------ exact fp32 wrapper
def fma32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """correctly rounded fp32 fma(a, b, c) of fp32 tensors (product exact in fp64, TwoSum + midpoint fix)."""
    a64, b64, c64 = a.double(), b.double(), c.double()
    p = a64 * b64
    r = p + c64
    bb = r - p
    err = (p - (r - bb)) + (c64 - bb)
    f = r.float()
    fd = f.double()
    up = torch.nextafter(f, torch.full_like(f, float('inf'))).double()
    dn = torch.nextafter(f, torch.full_like(f, float('-inf'))).double()
    lo = torch.where(fd <= r, fd, dn)
    hi = torch.where(fd >= r, fd, up)
    half = ((r - lo) == (hi - r)) & (lo != hi)
    return torch.where(half & (err > 0), hi, torch.where(half & (err < 0), lo, fd)).float()

def _rms_sum(z: torch.Tensor, rows: int, start: int, edge: torch.Tensor) -> torch.Tensor:
    """Per-sample CUDA-order sum of the selected padded-window power."""
    count, nsc, rx = z.shape
    k = torch.tensor(K_INV_SQRT2, device=z.device)
    re, im = z.real.float() * k, z.imag.float() * k                 # W:145 FMUL
    power = fma32(re, re, im * im)                                   # W:146 FMUL + FFMA
    replicate = torch.ones(count, nsc, device=z.device)
    replicate[:, 0] += float(start)
    replicate[:, -1] += float(rows - start - nsc)
    paired = torch.ones_like(replicate)
    paired[:, :2] += start // 2
    paired[:, -2:] += (rows - start - nsc) // 2
    weight = torch.where(edge[:, None], paired, replicate)
    power = power * weight.view(count, nsc, 1)
    steps = -(-nsc // THREADS_IN)
    lanes = torch.zeros(count, steps * THREADS_IN, rx, device=z.device)
    lanes[:, :nsc] = power
    lanes = lanes.view(count, steps, THREADS_IN, rx)
    local = torch.zeros(count, THREADS_IN, device=z.device)
    for step in range(steps):                                        # W:139 pilots t, t+256, ...
        for r in range(rx):                                          # W:143 Rx 0..3, sequential FADD
            local = local + lanes[:, step, :, r]
    warp = local.view(count, THREADS_IN // 32, 32).clone()
    for offset in (16, 8, 4, 2, 1):                                  # W:159-161 __shfl_down tree
        warp[..., :offset] = warp[..., :offset] + warp[..., offset:2 * offset]
    block = warp[..., 0].clone()
    for offset in (4, 2, 1):                                         # W:169-173 8-warp tree
        block[:, :offset] = block[:, :offset] + block[:, offset:2 * offset]
    return block[:, 0]

def wrapper_in(
    z: torch.Tensor, rows: int, *, padding: str = "replicate", cdm: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
    count, nsc, _ = z.shape
    start = (rows - nsc) // 12 * 6                                   # W:121
    if cdm is None:
        cdm = torch.zeros(count, dtype=torch.bool, device=z.device)
    else:
        cdm = torch.as_tensor(cdm, dtype=torch.bool, device=z.device)
        if cdm.shape != (count,):
            raise ValueError(f"CDM flags must have shape [{count}]")
    source = source_rows(nsc, start, rows, cdm, padding)
    edge = cdm if padding == "type_aware" else torch.zeros_like(cdm)
    total = _rms_sum(z, rows, start, edge).cpu().numpy().astype(np.float32)
    nf = np.sqrt(total / np.float32(4 * rows)).astype(np.float32)   # W:181 IEEE div + sqrt
    inv = (np.float32(1) / (nf + EPS)).astype(np.float32)            # W:182 IEEE rcp
    scale = torch.from_numpy((K_INV_SQRT2 * inv).astype(np.float32)).to(z.device).view(count, 1, 1)   # W:205
    value = z[torch.arange(count, device=z.device)[:, None], source, :]
    sig = torch.cat(((value.real * scale).half(), (value.imag * scale).half()), dim=2)              # W:230-233
    sig = sig.float().permute(0, 2, 1).contiguous()                  # [S, 8, rows]: Re0..3, Im0..3
    lo, hi = (rows, -1) if nsc <= 6 else (start + 1, start + nsc - 2)  # W:186-189
    vlo = torch.full((count,), lo, dtype=torch.long, device=z.device)
    vhi = torch.full((count,), hi, dtype=torch.long, device=z.device)
    return sig, torch.from_numpy(nf).to(z.device), start, vlo, vhi

def wrapper_out(Y: torch.Tensor, nf: torch.Tensor, nsc: int, start: int, odd: torch.Tensor) -> torch.Tensor:
    """W:303-340: fp16-valued Y [S, 8, rows] -> H complex64 [S, 4, 2 nsc] (crop, Catmull-Rom x2 with port parity, * nf)."""
    count = Y.shape[0]
    dev = Y.device
    pilot = torch.arange(nsc, device=dev).view(1, -1)
    m = (start + pilot - odd.long().view(-1, 1)).clamp(min=start)   # W:320-321
    tap = lambda r: torch.gather(Y, 2, r.clamp(start, start + nsc - 1).unsqueeze(1).expand(count, 8, nsc)).float()
    p0, p1, p2, p3 = tap(m - 1), tap(m), tap(m + 1), tap(m + 2)
    mid = fma32(p1 + p2, torch.full_like(p1, 9.0), -(p0 + p3)) * (nf.float() * 0.0625).view(count, 1, 1)
    orig = Y[:, :, start:start + nsc] * nf.float().view(count, 1, 1)
    mid = torch.complex(mid[:, :4], mid[:, 4:])
    orig = torch.complex(orig[:, :4], orig[:, 4:])
    full = torch.empty(count, 4, 2 * nsc, dtype=torch.complex64, device=dev)
    o = odd.bool().view(count, 1, 1)
    full[..., 0::2] = torch.where(o, mid, orig)
    full[..., 1::2] = torch.where(o, orig, mid)
    return full
