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

"""Translation of ``nr_matlab/pxsch/pusch_rkhs_chEst.m``."""

from __future__ import annotations

import math

import numpy as np
import torch

from aerial_lls.common.pxsch.dmrs_sequence import (
    cached_gen_dmrs_sym_torch,
    gen_dmrs_sym,
)
from aerial_lls.interop.matlab.structure import MatlabStruct as _MatlabStruct
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pusch.gen_dmrs_dftsofdm import (
    cached_gen_dmrs_dftsofdm_torch,
    gen_dmrs_dftsofdm,
)
from aerial_lls.pusch.pusch_rkhs_chEst_kernel import pusch_rkhs_chEst_kernel


def _build_legacy_pusch_rkhs_grid_parameters(
    layer_count: int, dmrs_ports: np.ndarray, group_parameters: _MatlabStruct
) -> list[_MatlabStruct]:
    """Build legacy PUSCH RKHS grid and cover-code masks with their original layer bindings."""
    grid_parameters = []
    for _ in range(2):
        tocc = []
        for _ in range(2):
            tocc.append(
                struct(
                    foccBitmask=np.uint8(0),
                    foccPrms=[struct(layerIdx=0), struct(layerIdx=0)],
                )
            )
        grid_parameters.append(struct(toccBitmask=np.uint8(0), toccPrms=tocc))
    for layer in range(int(layer_count)):
        focc = int(dmrs_ports[layer] & 1)
        grid = int((dmrs_ports[layer] & 2) >> 1)
        tocc = int((dmrs_ports[layer] & 4) >> 2)
        group_parameters.gridBitmask = np.uint8(
            int(group_parameters.gridBitmask) | grid + 1
        )
        group_parameters.gridIdxs[layer] = grid
        grid_parameters[grid].toccBitmask = np.uint8(
            int(grid_parameters[grid].toccBitmask) | tocc + 1
        )
        item = grid_parameters[grid].toccPrms[tocc]
        item.foccBitmask = np.uint8(int(item.foccBitmask) | focc + 1)
        item.foccPrms[focc].layerIdx = layer
    return grid_parameters


def _configure_legacy_pusch_rkhs_noise_measurement(
    cdm_groups_without_data: int,
    layer_count: int,
    group_parameters: _MatlabStruct,
    block_parameters: _MatlabStruct,
) -> None:
    """Configure legacy PUSCH RKHS noise measurements from the occupied grids and layer count."""
    grid_mask = int(group_parameters.gridBitmask)
    if grid_mask == 1 and int(cdm_groups_without_data) == 2:
        noise_count = block_parameters.nDmrsSc * group_parameters.nGnbAnt
        noise_method = 1
        rolloff = 0
    elif int(layer_count) == 1:
        rolloff = max(block_parameters.nZpDmrsSc // 4, 10)
        noise_count = (
            block_parameters.nZpDmrsSc / 2 - rolloff
        ) * group_parameters.nGnbAnt
        noise_method = 2
    else:
        rolloff = max(
            math.floor((block_parameters.nZpDmrsSc / 2 - block_parameters.nCpInt) / 4),
            3,
        )
        noise_count = (
            int(layer_count)
            * (block_parameters.nZpDmrsSc / 2 - block_parameters.nCpInt - 2 * rolloff)
            * group_parameters.nGnbAnt
        )
        noise_method = 3
    block_parameters.rolloff = rolloff
    block_parameters.nNoiseMeasurments = noise_count
    block_parameters.noiseMeasurmentMethod = noise_method
    group_parameters.computeBlocksCommonPrm = block_parameters


def pusch_rkhs_chEst(
    Y,
    table,
    slotNumber,
    Nf,
    Nt,
    N_dmrs_id,
    nl,
    portIdx,
    n_scid,
    symIdx_dmrs,
    Nt_dmrs,
    nPrb,
    startPrb,
    df,
    maxLength,
    numDmrsCdmGrpsNoData,
    enableTfPrcd,
    N_slot_frame,
    N_symb_slot,
    puschIdentity,
    groupOrSequenceHopping,
    PuschParamsUeg,
    nUe,
):
    del df, Nt_dmrs
    tensor_input = isinstance(Y, torch.Tensor)
    if not tensor_input:
        Y = np.asarray(Y)
    start_prb = int(startPrb) - 1
    symbols = np.asarray(symIdx_dmrs, dtype=int).reshape(-1) - 1
    ports = np.asarray(portIdx, dtype=np.uint8).reshape(-1) - 1
    scids = np.asarray(n_scid, dtype=int).reshape(-1)

    group = struct(
        nUe=int(nUe),
        numDmrsCdmGrpsNoData=int(numDmrsCdmGrpsNoData),
        startSc=12 * start_prb,
        dmrsSymIdxs=symbols,
        nDmrsSym=int(maxLength),
        gridBitmask=np.uint8(0),
        gridIdxs=np.zeros((int(nl),), dtype=int),
        nGnbAnt=Y.shape[2],
        nLayers=int(nl),
    )

    grids = _build_legacy_pusch_rkhs_grid_parameters(nl, ports, group)

    if enableTfPrcd:
        dmrs_generator = (
            cached_gen_dmrs_dftsofdm_torch if tensor_input else gen_dmrs_dftsofdm
        )
        dmrs_args = (
            Nf,
            startPrb,
            nPrb,
            N_slot_frame,
            N_symb_slot,
            np.asarray(symIdx_dmrs, dtype=int).reshape(-1),
            slotNumber,
            puschIdentity,
            groupOrSequenceHopping,
        )
        r_dmrs, _, _ = (
            dmrs_generator(*dmrs_args, device=Y.device)
            if tensor_input
            else dmrs_generator(*dmrs_args)
        )
    elif tensor_input:
        full_dmrs, _ = cached_gen_dmrs_sym_torch(
            slotNumber=slotNumber, Nf=Nf, Nt=Nt, N_dmrs_id=N_dmrs_id, device=Y.device
        )
        frequency = torch.arange(
            start_prb * 6, (start_prb + int(nPrb)) * 6, device=Y.device
        )
        symbol_tensor = torch.as_tensor(symbols, device=Y.device)
        r_dmrs = full_dmrs[frequency[:, None], symbol_tensor[None, :], int(scids[0])]
    else:
        full_dmrs, _ = gen_dmrs_sym(
            slotNumber=slotNumber, Nf=Nf, Nt=Nt, N_dmrs_id=N_dmrs_id
        )
        frequency = np.arange(start_prb * 6, (start_prb + int(nPrb)) * 6)
        r_dmrs = full_dmrs[np.ix_(frequency, symbols, [int(scids[0])])][:, :, 0]

    block_prbs = int(nPrb) if int(nPrb) <= 64 else 64
    block_count = 1 if int(nPrb) <= 64 else math.ceil(int(nPrb) / 64)
    prb_parameters = table.push_rkhs_tables.prbPrms[block_prbs - 1]
    common = struct(
        nSc=block_prbs * 12,
        nDmrsSc=block_prbs * 6,
        nPrb=block_prbs,
        nZpDmrsSc=int(prb_parameters.nZpDmrsSc),
        zpIdx=int(prb_parameters.zpIdx),
        nCpInt=int(prb_parameters.nCpInt),
    )
    blocks = []
    for index in range(block_count):
        input_prb = start_prb + index * block_prbs
        blocks.append(
            struct(
                startInputPrb=input_prb,
                startInputSc=input_prb * 12,
                nOutputSc=block_prbs * 12,
                startOutputScInBlock=0,
                scOffsetIntoChEstBuff=12 * index * block_prbs,
            )
        )
    if block_count > 1:
        edge_prbs = (int(nPrb) + start_prb) - (blocks[-2].startInputPrb + block_prbs)
        last = blocks[-1]
        last.startInputPrb = start_prb + int(nPrb) - block_prbs
        last.startInputSc = 12 * last.startInputPrb
        last.nOutputSc = 12 * edge_prbs
        last.startOutputScInBlock = 12 * (block_prbs - edge_prbs)
        last.scOffsetIntoChEstBuff = 12 * (int(nPrb) - edge_prbs)

    _configure_legacy_pusch_rkhs_noise_measurement(
        cdm_groups_without_data=numDmrsCdmGrpsNoData,
        layer_count=nl,
        group_parameters=group,
        block_parameters=common,
    )

    users = []
    layer_start = 0
    for user in range(int(nUe)):
        user_layers = int(PuschParamsUeg.PuschParams[user].nl)
        users.append(
            struct(
                layerStartIdx=layer_start,
                nLayers=user_layers,
                nUeLayersTimesNant=user_layers * group.nGnbAnt,
            )
        )
        layer_start += user_layers

    estimate = (
        torch.zeros(
            (int(nl), group.nGnbAnt, 12 * int(nPrb)),
            dtype=Y.dtype,
            device=Y.device,
        )
        if tensor_input
        else np.zeros((int(nl), group.nGnbAnt, 12 * int(nPrb)), dtype=np.complex128)
    )
    for block in blocks:
        estimate = pusch_rkhs_chEst_kernel(
            Y=Y,
            H_est=estimate,
            r_dmrs=r_dmrs,
            compBlockPrm=block,
            ueGrpPrms=group,
            uePrms=users,
            gridPrms=grids,
            push_rkhs_tables=table.push_rkhs_tables,
        )
    estimate = (
        estimate.permute(1, 0, 2) if tensor_input else np.transpose(estimate, (1, 0, 2))
    )
    full = (
        torch.zeros((group.nGnbAnt, int(nl), 12 * 273), dtype=Y.dtype, device=Y.device)
        if tensor_input
        else np.zeros((group.nGnbAnt, int(nl), 12 * 273), dtype=np.complex128)
    )
    allocated = (
        torch.arange(start_prb * 12, (start_prb + int(nPrb)) * 12, device=Y.device)
        if tensor_input
        else np.arange(start_prb * 12, (start_prb + int(nPrb)) * 12)
    )
    full[:, :, allocated] = estimate
    return full
