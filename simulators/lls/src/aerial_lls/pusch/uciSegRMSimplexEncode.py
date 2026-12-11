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

"""Line-by-line translation seed for ``nr_matlab/pxsch/uciSegRMSimplexEncode.m``."""

from __future__ import annotations

from aerial_lls.fec.simplex import FecRmObj
from aerial_lls.fec.simplex_reference.simplexEncode import simplexEncode


def uciSegRMSimplexEncode(K, Euci, payload, Qm):
    if _is_tensor(payload):
        return uciSegRMSimplexEncode_torch(K=K, Euci=Euci, payload=payload, Qm=Qm)
    if int(K) <= 2:
        return simplexEncode(payload=payload, K=K, E=Euci, Qm=Qm)
    fecEnc = FecRmObj(1, Euci, K)
    return fecEnc(payload)


def uciSegRMSimplexEncode_torch(K, Euci, payload, Qm):
    import torch

    from aerial_lls.fec.simplex import G

    K, Euci, Qm = int(K), int(Euci), int(Qm)
    bits = torch.as_tensor(payload, dtype=torch.int16, device=payload.device).reshape(
        -1
    )
    if K <= 2:
        period = Qm if K == 1 else 3 * Qm
        codeword = torch.full((period,), -1, dtype=torch.int16, device=bits.device)
        if K == 1:
            codeword[0] = bits[0]
            if Qm > 1:
                codeword[1] = -2
        else:
            c2 = torch.remainder(bits[0] + bits[1], 2)
            codeword[0], codeword[1] = bits[0], bits[1]
            if Qm == 1:
                codeword[2] = c2
            else:
                codeword[Qm] = c2
                codeword[2 * Qm + 1] = c2
                codeword[Qm + 1] = bits[0]
                codeword[2 * Qm] = bits[1]
        return codeword[torch.arange(Euci, device=bits.device) % period].reshape(-1, 1)

    # CUDA does not implement integer GEMM for int16/int32 in this PyTorch
    # build.  The RM generator is only 32-by-K, so express the exact binary
    # product as an elementwise multiply and reduction instead.
    generator = torch.as_tensor(G, dtype=torch.int32, device=bits.device)[:, :K]
    base = torch.remainder(
        (generator * bits.to(torch.int32).reshape(1, -1)).sum(dim=1), 2
    ).to(torch.int16)
    return base[torch.arange(Euci, device=bits.device) % 32].reshape(-1, 1)


def _is_tensor(value):
    try:
        import torch
    except ModuleNotFoundError:
        return False
    return isinstance(value, torch.Tensor)
