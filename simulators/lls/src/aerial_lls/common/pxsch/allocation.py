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

"""Line-by-line translation seed for ``nr_matlab/pxsch/derive_alloc_main.m``."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.interop.matlab.structure import struct


def _count_reserved_allocation_resources(
    pdu: Any,
    Xtf_remap: Any,
    rbBitmap_perbit: list[int],
    symIdx_data: list[int],
    nPrb: int,
) -> int:
    """Count reserved allocation REs with the existing backend-specific rule."""
    np = _import_numpy()
    if pdu.resourceAlloc == 0:
        reBitmap_perbit = np.repeat(
            np.asarray(rbBitmap_perbit[: Xtf_remap.shape[0] // 12], dtype=bool), 12
        )
        if isinstance(Xtf_remap, torch.Tensor):
            re_mask = torch.as_tensor(
                reBitmap_perbit[: Xtf_remap.shape[0]],
                dtype=torch.bool,
                device=Xtf_remap.device,
            )
            sym_indices = torch.as_tensor(
                [idx - 1 for idx in symIdx_data],
                dtype=torch.long,
                device=Xtf_remap.device,
            )
            thisPdsch_remap = Xtf_remap[re_mask, :].index_select(1, sym_indices)
        else:
            thisPdsch_remap = Xtf_remap[reBitmap_perbit[: Xtf_remap.shape[0]], :][
                :, [idx - 1 for idx in symIdx_data]
            ]
    else:
        rbStart = pdu.rbStart
        thisPdsch_remap = Xtf_remap[rbStart * 12 : (rbStart + nPrb) * 12, :]
        if isinstance(Xtf_remap, torch.Tensor):
            thisPdsch_remap = thisPdsch_remap.index_select(
                1,
                torch.as_tensor(
                    [idx - 1 for idx in symIdx_data],
                    dtype=torch.long,
                    device=Xtf_remap.device,
                ),
            )
        else:
            thisPdsch_remap = thisPdsch_remap[:, [idx - 1 for idx in symIdx_data]]
    # Preserve NumPy summation versus Tensor nonzero counting for this mask.
    if isinstance(thisPdsch_remap, torch.Tensor):
        nRE_reserved = int(torch.count_nonzero(thisPdsch_remap).item())
    else:
        nRE_reserved = int(np.sum(thisPdsch_remap))
    return nRE_reserved


def derive_alloc_main(pdu, dmrs, Xtf_remap=None):
    Nt_dmrs = dmrs.Nt_dmrs
    symIdx_dmrs = dmrs.symIdx_dmrs

    if pdu.resourceAlloc == 0:
        rbBitmap_perbit = []
        for value in pdu.rbBitmap:
            rbBitmap_perbit.extend(int(bit) for bit in f"{int(value):08b}"[::-1])
        if Xtf_remap is not None:
            rbBitmap_perbit = rbBitmap_perbit[: Xtf_remap.shape[0] // 12]
        nPrb = sum(rbBitmap_perbit)
    else:
        nPrb = pdu.rbSize
        rbBitmap_perbit = []

    nSym = pdu.NrOfSymbols
    startSym = pdu.StartSymbolIndex + 1

    if symIdx_dmrs[0] < startSym:
        raise ValueError("Start symbol can not be after the first DMRS symbol")

    symMask_data = [0] * 14
    for idx in range(startSym, startSym + nSym):
        symMask_data[idx - 1] = 1
    for idx in symIdx_dmrs:
        symMask_data[idx - 1] = 0
    symIdx_data = [idx for idx, present in enumerate(symMask_data, start=1) if present]

    Nf_data = 12 * nPrb
    Nt_data = len(symIdx_data)
    if pdu.numDmrsCdmGrpsNoData == 1:
        N_data = Nf_data * (Nt_data + Nt_dmrs / 2)
    else:
        N_data = Nf_data * Nt_data

    N_data_used = N_data
    if Xtf_remap is not None:
        nRE_reserved = _count_reserved_allocation_resources(
            pdu=pdu,
            Xtf_remap=Xtf_remap,
            rbBitmap_perbit=rbBitmap_perbit,
            symIdx_data=symIdx_data,
            nPrb=nPrb,
        )
        N_data_used = N_data - nRE_reserved

    alloc = struct()
    alloc.resourceAlloc = pdu.resourceAlloc
    alloc.rbBitmap = rbBitmap_perbit
    alloc.nPrb = nPrb
    alloc.startPrb = pdu.rbStart + pdu.BWPStart + 1
    alloc.BWPStart = pdu.BWPStart
    alloc.nSym = nSym
    alloc.startSym = startSym
    alloc.Nf_data = Nf_data
    alloc.Nt_data = Nt_data
    alloc.N_data = N_data
    alloc.N_data_used = N_data_used
    alloc.symIdx_data = symIdx_data
    alloc.portIdx = [i + 1 for i, value in enumerate(reversed(pdu.dmrsPorts)) if value]
    alloc.nl = pdu.nrOfLayers
    alloc.RNTI = pdu.RNTI
    alloc.dataScramblingId = pdu.dataScramblingId
    alloc.SCID = pdu.SCID
    return alloc


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native allocation derivation") from exc
    return np
