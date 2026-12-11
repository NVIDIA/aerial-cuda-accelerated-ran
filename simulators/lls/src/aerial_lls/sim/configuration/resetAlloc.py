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

"""Complete translation of ``config/resetAlloc.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def resetAlloc(SysPar, N_UE: int):
    if not isinstance(SysPar, dict):
        SysPar = struct()
    SysPar.testAlloc = struct(
        dl=0,
        ul=0,
        ssb=0,
        pdcch=0,
        pdsch=0,
        csirs=0,
        prach=0,
        pucch=0,
        pusch=0,
        srs=0,
        bfw=0,
    )
    if "SimCtrl" not in SysPar:
        SysPar.SimCtrl = struct()
    if "gNB" not in SysPar.SimCtrl:
        SysPar.SimCtrl.gNB = struct(tx=struct(alloc=[]), rx=struct(alloc=[]))
    SysPar.SimCtrl.gNB.tx.alloc = []
    SysPar.SimCtrl.gNB.rx.alloc = []
    if "UE" not in SysPar.SimCtrl:
        SysPar.SimCtrl.UE = []
    while len(SysPar.SimCtrl.UE) < int(N_UE):
        SysPar.SimCtrl.UE.append(struct(tx=struct(alloc=[]), rx=struct(alloc=[])))
    for idxUE in range(int(N_UE)):
        SysPar.SimCtrl.UE[idxUE].tx.alloc = []
        SysPar.SimCtrl.UE[idxUE].rx.alloc = []
    return SysPar
