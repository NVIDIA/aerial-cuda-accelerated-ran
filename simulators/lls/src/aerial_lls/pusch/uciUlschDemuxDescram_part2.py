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

"""Line-by-line translation seed for ``nr_matlab/pxsch/uciUlschDemuxDescram_part2.m``."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.pusch.uciUlschDemuxDescram_part0 import (
    PreparedUciDemuxPart0State,
    _append_route,
    _checkAssignment,
    _descrambleReLLRs_1bit_spx,
    _descrambleReLLRs_standard,
    _execute_route,
    _reshape_eq_llrs,
    _route_from_entries,
    _scrambling_grid,
    _source_index_grid,
    _UciDemuxLlrInputs,
    _UciDemuxRouteInputs,
)
from aerial_lls.runtime.numerical_policy import resolve_device


def _uci_part2_numpy_remaining_frequency(
    reserved_grids: list[Any],
    harq_grids: list[Any],
    csi1_grids: list[Any],
    punctured_harq: int,
    symbol: int,
    re_index: int,
) -> int | None:
    """Project HARQ/CSI1 exclusions independently for the NumPy part2 LLR pass."""
    virtual_frequency = re_index
    reserved = 0
    if int(harq_grids[symbol].nRes) > 0:
        (reserved, cumltNumRvdRes) = _checkAssignment(reserved_grids[symbol], re_index)
        if reserved:
            (assignFlag, _cumltNumAssignedRes) = _checkAssignment(
                harq_grids[symbol], cumltNumRvdRes
            )
            if assignFlag:
                return None
        else:
            virtual_frequency = virtual_frequency - cumltNumRvdRes
    if int(csi1_grids[symbol].nRes) > 0 and (not reserved):
        (assignFlag, cumltNumAssignedRes) = _checkAssignment(
            csi1_grids[symbol], virtual_frequency
        )
        if assignFlag:
            return None
        if punctured_harq:
            virtual_frequency = re_index - cumltNumAssignedRes
        else:
            virtual_frequency = virtual_frequency - cumltNumAssignedRes
    elif punctured_harq:
        virtual_frequency = re_index
    return virtual_frequency


def _demux_uci_part2_csi2_llrs(
    csi2_llrs: Any,
    inputs: _UciDemuxLlrInputs,
    csi2_grids: list[Any],
    symbol: int,
    re_index: int,
    csi2_payload_bits: int,
    virtual_frequency: int,
    np: Any,
) -> int | None:
    """Descramble CSI-Part-2 REs in place and signal which REs must skip SCH."""
    if int(csi2_grids[symbol].nRes) > 0:
        (assignFlag, cumltNumAssignedRes) = _checkAssignment(
            csi2_grids[symbol], virtual_frequency
        )
        if assignFlag:
            reLLRs = inputs.equalizer_llrs[:, re_index, symbol].copy()
            if int(csi2_payload_bits) == 1 and inputs.modulation_order > 1:
                reLLRs = _descrambleReLLRs_1bit_spx(
                    reLLRs=reLLRs,
                    reIdx=re_index,
                    symIdx=symbol,
                    c=inputs.scrambling_bits,
                    nl=inputs.layers,
                    qam=inputs.modulation_order,
                )
            else:
                reLLRs = _descrambleReLLRs_standard(
                    reLLRs=reLLRs,
                    reIdx=re_index,
                    symIdx=symbol,
                    c=inputs.scrambling_bits,
                )
            rmBufferIdxs = (
                int(csi2_grids[symbol].rmBufferOffset)
                + inputs.bits_per_re * cumltNumAssignedRes
                + np.arange(inputs.bits_per_re)
            )
            csi2_llrs[rmBufferIdxs] = reLLRs
            return None
        virtual_frequency = virtual_frequency - cumltNumAssignedRes
    return virtual_frequency


def _write_uci_part2_sch_llrs(
    ulsch_llrs: Any,
    inputs: _UciDemuxLlrInputs,
    sch_grids: list[Any],
    symbol: int,
    re_index: int,
    virtual_frequency: int,
    np: Any,
) -> Any:
    """Descramble SCH REs, preserving stride skips, indexed writes and dynamic growth."""
    if int(sch_grids[symbol].ReStride) == 2:
        if re_index % 2 == 0:
            return ulsch_llrs
        virtual_frequency = (re_index - 1) // 2
    reLLRs = inputs.equalizer_llrs[:, re_index, symbol].copy()
    reLLRs = _descrambleReLLRs_standard(
        reLLRs=reLLRs, reIdx=re_index, symIdx=symbol, c=inputs.scrambling_bits
    )
    rmBufferIdxs = (
        int(sch_grids[symbol].rmBufferOffset)
        + inputs.bits_per_re * int(virtual_frequency)
        + np.arange(inputs.bits_per_re)
    )
    if rmBufferIdxs.size:
        required_size = int(rmBufferIdxs[-1]) + 1
        if required_size > ulsch_llrs.size:
            ulsch_llrs = np.pad(ulsch_llrs, (0, required_size - ulsch_llrs.size))
        ulsch_llrs[rmBufferIdxs] = reLLRs
    return ulsch_llrs


def uciUlschDemuxDescram_part2(
    csi2_LLR_descr: Any,
    ulsch_LLR_descr: Any,
    eqOutLLRs: Any,
    uciOnPuschDeMuxDescr: Any,
    nBitsCsi2: int,
    numDmrsCdmGrpsNoData: int,
    isDataPresent: int,
):
    del isDataPresent
    np = _import_numpy()

    harqPunctFlag = int(uciOnPuschDeMuxDescr.harqPunctFlag)
    nBitsPerRe = int(uciOnPuschDeMuxDescr.nBitsPerRe)
    nResPerSym = int(uciOnPuschDeMuxDescr.nResPerSym)
    nDataSym = int(uciOnPuschDeMuxDescr.nDataSym)
    nDmrsSym = int(uciOnPuschDeMuxDescr.nDmrsSym)
    symIdx_data = [int(v) for v in uciOnPuschDeMuxDescr.symIdx_data]
    symIdx_dmrs = [int(v) for v in uciOnPuschDeMuxDescr.symIdx_dmrs]
    n_rnti = int(uciOnPuschDeMuxDescr.n_rnti)
    N_id = int(uciOnPuschDeMuxDescr.N_id)
    qam = int(uciOnPuschDeMuxDescr.qam)
    nl = int(uciOnPuschDeMuxDescr.nl)

    rvdHarqReGrids = uciOnPuschDeMuxDescr.rvdHarqReGrids
    harqReGrids = uciOnPuschDeMuxDescr.harqReGrids
    csi1ReGrids = uciOnPuschDeMuxDescr.csi1ReGrids
    csi2ReGrids = uciOnPuschDeMuxDescr.csi2ReGrids
    schReGrids = uciOnPuschDeMuxDescr.schReGrids

    csi2_LLR_descr = np.asarray(csi2_LLR_descr, dtype=np.float64).reshape(-1)
    ulsch_LLR_descr = np.asarray(ulsch_LLR_descr, dtype=np.float64).reshape(-1)
    eqOutLLRs = _reshape_eq_llrs(
        eqOutLLRs=eqOutLLRs,
        nBitsPerRe=nBitsPerRe,
        nResPerSym=nResPerSym,
        nDataSym=nDataSym,
        nDmrsSym=nDmrsSym,
        symIdx_data=symIdx_data,
        symIdx_dmrs=symIdx_dmrs,
        numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
    )
    c = _scrambling_grid(
        n_rnti=n_rnti,
        N_id=N_id,
        nBitsPerRe=nBitsPerRe,
        nResPerSym=nResPerSym,
        nDataSym=nDataSym,
        nDmrsSym=nDmrsSym,
        symIdx_data=symIdx_data,
        symIdx_dmrs=symIdx_dmrs,
        numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
    )

    llr_inputs = _UciDemuxLlrInputs(
        equalizer_llrs=eqOutLLRs,
        scrambling_bits=c,
        bits_per_re=nBitsPerRe,
        modulation_order=qam,
        layers=nl,
        harq_punctured=harqPunctFlag,
    )
    for symIdx in range(nDataSym + nDmrsSym):
        for reIdx in range(nResPerSym):
            virtualReIdx = _uci_part2_numpy_remaining_frequency(
                reserved_grids=rvdHarqReGrids,
                harq_grids=harqReGrids,
                csi1_grids=csi1ReGrids,
                punctured_harq=harqPunctFlag,
                symbol=symIdx,
                re_index=reIdx,
            )
            if virtualReIdx is None:
                continue
            virtualReIdx = _demux_uci_part2_csi2_llrs(
                csi2_llrs=csi2_LLR_descr,
                inputs=llr_inputs,
                csi2_grids=csi2ReGrids,
                symbol=symIdx,
                re_index=reIdx,
                csi2_payload_bits=nBitsCsi2,
                virtual_frequency=virtualReIdx,
                np=np,
            )
            if virtualReIdx is None:
                continue
            ulsch_LLR_descr = _write_uci_part2_sch_llrs(
                ulsch_llrs=ulsch_LLR_descr,
                inputs=llr_inputs,
                sch_grids=schReGrids,
                symbol=symIdx,
                re_index=reIdx,
                virtual_frequency=virtualReIdx,
                np=np,
            )

    return csi2_LLR_descr.reshape(-1, 1), ulsch_LLR_descr.reshape(-1, 1)


def _uci_part2_remaining_frequency(
    descriptor: Any,
    symbol: int,
    re_index: int,
    puncture: int,
) -> int | None:
    """Skip HARQ/CSI1 REs and project the remaining part2 virtual frequency."""
    virtual = re_index
    reserved = 0
    if int(descriptor.harqReGrids[symbol].nRes) > 0:
        (reserved, cumulative_reserved) = _checkAssignment(
            descriptor.rvdHarqReGrids[symbol], re_index
        )
        if reserved:
            (assigned, _) = _checkAssignment(
                descriptor.harqReGrids[symbol], cumulative_reserved
            )
            if assigned:
                return None
        else:
            virtual -= cumulative_reserved
    if int(descriptor.csi1ReGrids[symbol].nRes) > 0 and (not reserved):
        (assigned, cumulative) = _checkAssignment(
            descriptor.csi1ReGrids[symbol], virtual
        )
        if assigned:
            return None
        virtual = re_index - cumulative if puncture else virtual - cumulative
    elif puncture:
        virtual = re_index
    return virtual


def _append_uci_part2_csi2_entries(
    entries: list[tuple[int, int, float]],
    inputs: _UciDemuxRouteInputs,
    descriptor: Any,
    symbol: int,
    re_index: int,
    csi2_payload_bits: int,
    virtual: int,
) -> int | None:
    """Append CSI-Part-2 routes, returning None when this RE must skip SCH."""
    if int(descriptor.csi2ReGrids[symbol].nRes) > 0:
        (assigned, cumulative) = _checkAssignment(
            descriptor.csi2ReGrids[symbol], virtual
        )
        if assigned:
            _append_route(
                entries=entries,
                source_grid=inputs.source_grid,
                scrambling=inputs.scrambling,
                symbol=symbol,
                re_index=re_index,
                destination=int(descriptor.csi2ReGrids[symbol].rmBufferOffset)
                + inputs.n_bits * cumulative,
                n_bits=inputs.n_bits,
                special=int(csi2_payload_bits) == 1 and inputs.qam > 1,
                layers=inputs.layers,
                qam=inputs.qam,
            )
            return None
        virtual -= cumulative
    return virtual


def prepare_uci_demux_part2_state(
    input_length: int,
    nBitsCsi2: int,
    uciOnPuschDeMuxDescr: Any,
    numDmrsCdmGrpsNoData: int,
    *,
    csi2_length: int = 0,
    ulsch_length: int = 0,
    device=None,
) -> PreparedUciDemuxPart0State:
    np = _import_numpy()
    descr = uciOnPuschDeMuxDescr
    n_bits, n_res = int(descr.nBitsPerRe), int(descr.nResPerSym)
    n_data, n_dmrs = int(descr.nDataSym), int(descr.nDmrsSym)
    sym_data = [int(v) for v in descr.symIdx_data]
    sym_dmrs = [int(v) for v in descr.symIdx_dmrs]
    source_grid = _source_index_grid(
        input_length=int(input_length),
        n_bits=n_bits,
        n_res=n_res,
        n_data=n_data,
        n_dmrs=n_dmrs,
        sym_data=sym_data,
        sym_dmrs=sym_dmrs,
        one_cdm=int(numDmrsCdmGrpsNoData),
        np=np,
    )
    scrambling = _scrambling_grid(
        n_rnti=int(descr.n_rnti),
        N_id=int(descr.N_id),
        nBitsPerRe=n_bits,
        nResPerSym=n_res,
        nDataSym=n_data,
        nDmrsSym=n_dmrs,
        symIdx_data=sym_data,
        symIdx_dmrs=sym_dmrs,
        numDmrsCdmGrpsNoData=int(numDmrsCdmGrpsNoData),
    )
    csi2_entries: list[tuple[int, int, float]] = []
    sch_entries: list[tuple[int, int, float]] = []
    puncture = int(descr.harqPunctFlag)
    qam, layers = int(descr.qam), int(descr.nl)
    route_inputs = _UciDemuxRouteInputs(
        source_grid=source_grid,
        scrambling=scrambling,
        n_bits=n_bits,
        layers=layers,
        qam=qam,
        puncture=puncture,
    )
    for symbol in range(n_data + n_dmrs):
        for re_index in range(n_res):
            virtual = _uci_part2_remaining_frequency(
                descriptor=descr, symbol=symbol, re_index=re_index, puncture=puncture
            )
            if virtual is None:
                continue
            virtual = _append_uci_part2_csi2_entries(
                entries=csi2_entries,
                inputs=route_inputs,
                descriptor=descr,
                symbol=symbol,
                re_index=re_index,
                csi2_payload_bits=nBitsCsi2,
                virtual=virtual,
            )
            if virtual is None:
                continue
            if int(descr.schReGrids[symbol].ReStride) == 2:
                if re_index % 2 == 0:
                    continue
                virtual = (re_index - 1) // 2
            _append_route(
                entries=sch_entries,
                source_grid=source_grid,
                scrambling=scrambling,
                symbol=symbol,
                re_index=re_index,
                destination=int(descr.schReGrids[symbol].rmBufferOffset)
                + n_bits * int(virtual),
                n_bits=n_bits,
                special=False,
                layers=layers,
                qam=qam,
            )
    target = resolve_device(device)
    empty = _route_from_entries([], 0, target)
    return PreparedUciDemuxPart0State(
        harq=_route_from_entries(csi2_entries, int(csi2_length), target),
        csi1=empty,
        ulsch=_route_from_entries(sch_entries, int(ulsch_length), target),
        input_length=int(input_length),
    )


def uciUlschDemuxDescram_part2_torch(eqOutLLRs, state):
    target = state.harq.source.device
    values = torch.as_tensor(eqOutLLRs, device=target).reshape(-1)
    if values.numel() != state.input_length:
        raise ValueError(
            f"Expected {state.input_length} equalizer LLRs, got {values.numel()}"
        )
    return _execute_route(values, state.harq), _execute_route(values, state.ulsch)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run PUSCH UCI demux part2") from exc
    return np
