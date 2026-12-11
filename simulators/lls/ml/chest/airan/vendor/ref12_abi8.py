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

"""FP8 QAT inference chain with the configured inter-kernel activation ABI.

Boundary values are quantized through abi8_lib.qdq. For PS2 qop with
p2_fold enabled, the codes come from the captured dec_stages.2.up.linear
accumulator through the producer epilogue's prescribed roundings.
"""
from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor

from . import abi8_lib as A8
from . import ref12_hc_fp8 as R8

CFG = {}


def _b(name: str, T: Tensor) -> Tensor:
    return A8.qdq(name, T, CFG.get(name))


def run_chain(X0: Tensor, P: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Execute the quantized chain with its configured inter-kernel ABI."""
    E, D = R8.k0_embed(X0, P)
    E, D = _b('E', E), _b('D', D)
    S0 = _b('S0', R8.k1_enc0(E, P))
    S1 = _b('S1', R8.k2_enc1(S0, P))
    S2 = _b('S2', R8.k3_enc2(S1, P))
    PS0 = _b('PS0', R8.k4_bn(S2, P))
    U0 = _b('U0', R8.k5_skip0(PS0, S2, P))
    PS1 = _b('PS1', R8.k6_dec0(U0, P))
    U1 = R8.k7_skip1(PS1, S1, P)
    sp2 = CFG.get('PS2')
    fold = sp2 is not None and bool(sp2.get('p2_fold')) and A8.PS_LINEAR not in R8.ST.fp16_ops
    if fold:
        R8.ST.cap_names = R8.ST.cap_names | {A8.PS_LINEAR}
    PS2r = R8.k8_dec1(U1, P)
    if fold:
        acc, sc = R8.ST.cap.pop(A8.PS_LINEAR)
        z = A8.p2_encode(sp2, acc, sc)
        PS2 = A8.p2_consumer_value(sp2, z, PS2r)
    else:
        PS2 = _b('PS2', PS2r)
    U2 = R8.k9_skip2(PS2, S0, P)
    DS2 = _b('DS2', R8.k10_dec2(U2, P))
    Y = R8.k11_head(DS2, E, D, P)
    return dict(E=E, D=D, S0=S0, S1=S1, S2=S2, PS0=PS0, U0=U0, PS1=PS1, U1=U1, PS2=PS2, U2=U2, DS2=DS2, Y=Y)
