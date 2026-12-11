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

"""Line-by-line translation seed for ``nr_matlab/pxsch/uciUlschDemuxDescram_part0.m``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

from aerial_lls.common.gold import build_Gold_sequence
from aerial_lls.runtime.numerical_policy import resolve_device


@dataclass(frozen=True, slots=True, eq=False)
class _UciDemuxLlrInputs:
    """Host equalizer/sign grids and lane geometry for the NumPy demux pass."""

    equalizer_llrs: Any
    scrambling_bits: Any
    bits_per_re: int
    modulation_order: int
    layers: int
    harq_punctured: int


@dataclass(frozen=True, slots=True, eq=False)
class _UciDemuxRouteInputs:
    """Host source/sign grids and lane geometry used to prepare demux routes."""

    source_grid: Any
    scrambling: Any
    n_bits: int
    layers: int
    qam: int
    puncture: int


@dataclass(frozen=True, slots=True)
class _UciPart0ReWrite:
    """One ordered destination write from a part0 resource element."""

    channel: Literal["harq", "csi1", "ulsch"]
    bit_offset: int
    payload_bits: int


@dataclass(frozen=True)
class PreparedUciRoute:
    source: torch.Tensor
    destination: torch.Tensor
    signs: torch.Tensor
    output_length: int

    def to(self, device):
        target = torch.device(device)
        return PreparedUciRoute(
            source=self.source.to(target),
            destination=self.destination.to(target),
            signs=self.signs.to(target),
            output_length=self.output_length,
        )


@dataclass(frozen=True)
class PreparedUciDemuxPart0State:
    harq: PreparedUciRoute
    csi1: PreparedUciRoute
    ulsch: PreparedUciRoute
    input_length: int

    def to(self, device):
        return PreparedUciDemuxPart0State(
            harq=self.harq.to(device),
            csi1=self.csi1.to(device),
            ulsch=self.ulsch.to(device),
            input_length=self.input_length,
        )


def _uci_part0_re_writes(
    descriptor: Any,
    symbol: int,
    re_index: int,
    harq_bits: int,
    csi1_bits: int,
) -> tuple[_UciPart0ReWrite, ...]:
    """Route one RE in MATLAB order: HARQ skips, CSI1 falls through to SCH."""
    bits_per_re = int(descriptor.nBitsPerRe)
    puncture = int(descriptor.harqPunctFlag)
    virtual = re_index
    reserved = 0
    harq_grid = descriptor.harqReGrids[symbol]
    if int(harq_grid.nRes) > 0:
        reserved, cumulative_reserved = _checkAssignment(
            descriptor.rvdHarqReGrids[symbol], re_index
        )
        if reserved:
            assigned, cumulative = _checkAssignment(harq_grid, cumulative_reserved)
            if assigned:
                return (
                    _UciPart0ReWrite(
                        "harq",
                        int(harq_grid.rmBufferOffset) + bits_per_re * cumulative,
                        harq_bits,
                    ),
                )
        else:
            virtual -= cumulative_reserved

    writes = []
    csi1_grid = descriptor.csi1ReGrids[symbol]
    if int(csi1_grid.nRes) > 0 and not reserved:
        assigned, cumulative = _checkAssignment(csi1_grid, virtual)
        if assigned:
            writes.append(
                _UciPart0ReWrite(
                    "csi1",
                    int(csi1_grid.rmBufferOffset) + bits_per_re * cumulative,
                    csi1_bits,
                )
            )
        else:
            virtual = (re_index if puncture else virtual) - cumulative
    elif puncture:
        virtual = re_index

    sch_grid = descriptor.schReGrids[symbol]
    if int(sch_grid.ReStride) == 2:
        if re_index % 2 == 0:
            return tuple(writes)
        virtual = (re_index - 1) // 2
    writes.append(
        _UciPart0ReWrite(
            "ulsch",
            int(sch_grid.rmBufferOffset) + bits_per_re * int(virtual),
            0,
        )
    )
    return tuple(writes)


def _store_uci_part0_llrs(buffer, inputs, write, symbol, re_index, np):
    """Descramble then grow/store one write, returning any replacement buffer."""
    llrs = inputs.equalizer_llrs[:, re_index, symbol].copy()
    if int(write.payload_bits) == 1 and inputs.modulation_order > 1:
        llrs = _descrambleReLLRs_1bit_spx(
            llrs,
            re_index,
            symbol,
            inputs.scrambling_bits,
            inputs.layers,
            inputs.modulation_order,
        )
    else:
        llrs = _descrambleReLLRs_standard(
            llrs, re_index, symbol, inputs.scrambling_bits
        )
    indices = write.bit_offset + np.arange(inputs.bits_per_re)
    if indices.size and indices[-1] >= buffer.size:
        buffer = np.pad(buffer, (0, int(indices[-1]) + 1 - buffer.size))
    buffer[indices] = llrs
    return buffer


def uciUlschDemuxDescram_part0(
    harq_LLR_descr: Any,
    csi1_LLR_descr: Any,
    ulsch_LLR_descr: Any,
    eqOutLLRs: Any,
    nBitsHarq: int,
    nBitsCsi1: int,
    uciOnPuschDeMuxDescr: Any,
    numDmrsCdmGrpsNoData: int,
    isDataPresent: int,
):
    del isDataPresent
    np = _import_numpy()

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

    harq_LLR_descr = np.asarray(harq_LLR_descr, dtype=np.float64).reshape(-1)
    csi1_LLR_descr = np.asarray(csi1_LLR_descr, dtype=np.float64).reshape(-1)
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
        eqOutLLRs, c, nBitsPerRe, qam, nl, int(uciOnPuschDeMuxDescr.harqPunctFlag)
    )
    buffers = {
        "harq": harq_LLR_descr,
        "csi1": csi1_LLR_descr,
        "ulsch": ulsch_LLR_descr,
    }
    for symbol in range(nDataSym + nDmrsSym):
        for re_index in range(nResPerSym):
            for write in _uci_part0_re_writes(
                uciOnPuschDeMuxDescr, symbol, re_index, nBitsHarq, nBitsCsi1
            ):
                buffers[write.channel] = _store_uci_part0_llrs(
                    buffers[write.channel], llr_inputs, write, symbol, re_index, np
                )

    return tuple(
        buffers[channel].reshape(-1, 1) for channel in ("harq", "csi1", "ulsch")
    )


def prepare_uci_demux_part0_state(
    input_length: int,
    nBitsHarq: int,
    nBitsCsi1: int,
    uciOnPuschDeMuxDescr: Any,
    numDmrsCdmGrpsNoData: int,
    *,
    harq_length: int | None = None,
    csi1_length: int | None = None,
    ulsch_length: int = 0,
    device=None,
) -> PreparedUciDemuxPart0State:
    """Prepare exact MATLAB RE routes once; runtime execution is tensor-only."""

    np = _import_numpy()
    descr = uciOnPuschDeMuxDescr
    n_bits = int(descr.nBitsPerRe)
    n_res = int(descr.nResPerSym)
    n_data = int(descr.nDataSym)
    n_dmrs = int(descr.nDmrsSym)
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
    harq_entries: list[tuple[int, int, float]] = []
    csi1_entries: list[tuple[int, int, float]] = []
    sch_entries: list[tuple[int, int, float]] = []
    qam, layers = int(descr.qam), int(descr.nl)
    entries = {"harq": harq_entries, "csi1": csi1_entries, "ulsch": sch_entries}
    for symbol in range(n_data + n_dmrs):
        for re_index in range(n_res):
            for write in _uci_part0_re_writes(
                descr, symbol, re_index, nBitsHarq, nBitsCsi1
            ):
                _append_route(
                    entries[write.channel],
                    source_grid,
                    scrambling,
                    symbol,
                    re_index,
                    write.bit_offset,
                    n_bits,
                    int(write.payload_bits) == 1 and qam > 1,
                    layers,
                    qam,
                )
    target = resolve_device(device)
    return PreparedUciDemuxPart0State(
        harq=_route_from_entries(
            harq_entries,
            int(harq_length if harq_length is not None else descr.G_harq),
            target,
        ),
        csi1=_route_from_entries(
            csi1_entries, int(csi1_length if csi1_length is not None else 0), target
        ),
        ulsch=_route_from_entries(sch_entries, int(ulsch_length), target),
        input_length=int(input_length),
    )


def uciUlschDemuxDescram_part0_torch(
    eqOutLLRs: Any,
    state: PreparedUciDemuxPart0State,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target = state.harq.source.device
    values = torch.as_tensor(eqOutLLRs, device=target).reshape(-1)
    if values.numel() != state.input_length:
        raise ValueError(
            f"Expected {state.input_length} equalizer LLRs, got {values.numel()}"
        )
    return tuple(
        _execute_route(values, route) for route in (state.harq, state.csi1, state.ulsch)
    )


def _source_index_grid(
    input_length, n_bits, n_res, n_data, n_dmrs, sym_data, sym_dmrs, one_cdm, np
):
    if int(one_cdm) == 1:
        return np.arange(input_length, dtype=np.int64).reshape(
            (n_bits, n_res, n_data + n_dmrs), order="F"
        )
    compact = np.arange(input_length, dtype=np.int64).reshape(
        (n_bits, n_res, n_data), order="F"
    )
    result = np.full((n_bits, n_res, n_data + n_dmrs), -1, dtype=np.int64)
    first = min(sym_data[0], sym_dmrs[0])
    for position, symbol in enumerate(sym_data):
        result[:, :, symbol - first] = compact[:, :, position]
    return result


def _append_route(
    entries,
    source_grid,
    scrambling,
    symbol,
    re_index,
    destination,
    n_bits,
    special,
    layers,
    qam,
) -> None:
    signs = 1 - 2 * scrambling[:, re_index, symbol]
    if special:
        signs = signs * 0 + 1
        for layer in range(layers):
            sign = 1 - 2 * scrambling[layer * qam, re_index, symbol]
            signs[layer * qam : layer * qam + 2] = sign
    for bit in range(n_bits):
        source = int(source_grid[bit, re_index, symbol])
        # A two-CDM-group DMRS symbol is represented by inserted zeros in the
        # MATLAB temporary grid.  Retain it as a zero-source assignment because
        # it can overwrite an earlier dynamically grown SCH location.
        entries.append((source, int(destination + bit), float(signs[bit])))


def _route_from_entries(entries, requested_length, device):
    # MATLAB indexed assignment is ordered and the last write wins.  Collapse
    # repeated destinations during preparation so CUDA index_copy_ is unique
    # and deterministic.
    final_entries = {}
    for source, destination, sign in entries:
        final_entries[int(destination)] = (int(source), float(sign))
    entries = [
        (source, destination, sign)
        for destination, (source, sign) in final_entries.items()
    ]
    length = int(requested_length)
    if entries:
        length = max(length, max(destination for _, destination, _ in entries) + 1)
    source = torch.tensor(
        [item[0] for item in entries], dtype=torch.int64, device=device
    )
    destination = torch.tensor(
        [item[1] for item in entries], dtype=torch.int64, device=device
    )
    signs = torch.tensor(
        [item[2] for item in entries], dtype=torch.float64, device=device
    )
    return PreparedUciRoute(
        source=source, destination=destination, signs=signs, output_length=length
    )


def _execute_route(values, route):
    output = torch.zeros(route.output_length, dtype=values.dtype, device=values.device)
    if route.source.numel():
        padded = torch.cat(
            (values, torch.zeros(1, dtype=values.dtype, device=values.device))
        )
        source = torch.where(route.source < 0, values.numel(), route.source)
        output.index_copy_(
            0,
            route.destination,
            padded.index_select(0, source) * route.signs.to(values.dtype),
        )
    return output.reshape(-1, 1)


def _reshape_eq_llrs(
    eqOutLLRs,
    nBitsPerRe,
    nResPerSym,
    nDataSym,
    nDmrsSym,
    symIdx_data,
    symIdx_dmrs,
    numDmrsCdmGrpsNoData,
):
    np = _import_numpy()
    eqOutLLRs = np.asarray(eqOutLLRs, dtype=np.float64).reshape(-1, order="F")
    if int(numDmrsCdmGrpsNoData) == 1:
        return eqOutLLRs.reshape(
            (nBitsPerRe, nResPerSym, nDataSym + nDmrsSym), order="F"
        )
    eqOutLLRs = eqOutLLRs.reshape((nBitsPerRe, nResPerSym, nDataSym), order="F")
    eqOutLLRs_temp = np.zeros(
        (nBitsPerRe, nResPerSym, nDataSym + nDmrsSym), dtype=np.float64
    )
    symIdx_first = min(symIdx_data[0], symIdx_dmrs[0])
    for pos, sym in enumerate(symIdx_data):
        eqOutLLRs_temp[:, :, sym - symIdx_first] = eqOutLLRs[:, :, pos]
    return eqOutLLRs_temp


def _scrambling_grid(
    n_rnti,
    N_id,
    nBitsPerRe,
    nResPerSym,
    nDataSym,
    nDmrsSym,
    symIdx_data,
    symIdx_dmrs,
    numDmrsCdmGrpsNoData,
):
    np = _import_numpy()
    c_init = int(n_rnti) * 2**15 + int(N_id)
    symAll = list(
        range(
            min(symIdx_data[0], symIdx_dmrs[0]),
            max(symIdx_data[-1], symIdx_dmrs[-1]) + 1,
        )
    )
    symIdx_first = symAll[0]
    if int(numDmrsCdmGrpsNoData) == 1:
        c = build_Gold_sequence(
            c_init, int(nBitsPerRe * nResPerSym * (nDataSym + nDmrsSym / 2))
        ).reshape(-1)
        c2 = np.zeros((nBitsPerRe, nResPerSym, nDataSym + nDmrsSym), dtype=np.int16)
        idx_c = 0
        for symIdx in symAll:
            if symIdx in symIdx_dmrs:
                c1 = c[idx_c : idx_c + nBitsPerRe * nResPerSym // 2]
                idx_c = idx_c + nBitsPerRe * nResPerSym // 2
                c2[:, 1::2, symIdx - symIdx_first] = c1.reshape(
                    (nBitsPerRe, nResPerSym // 2), order="F"
                )
            else:
                c1 = c[idx_c : idx_c + nBitsPerRe * nResPerSym]
                idx_c = idx_c + nBitsPerRe * nResPerSym
                c2[:, :, symIdx - symIdx_first] = c1.reshape(
                    (nBitsPerRe, nResPerSym), order="F"
                )
        return c2

    c = build_Gold_sequence(c_init, nBitsPerRe * nResPerSym * nDataSym).reshape(-1)
    c2 = np.zeros((nBitsPerRe, nResPerSym, nDataSym + nDmrsSym), dtype=np.int16)
    idx_c = 0
    for symIdx in symAll:
        if symIdx not in symIdx_dmrs:
            c1 = c[idx_c : idx_c + nBitsPerRe * nResPerSym]
            idx_c = idx_c + nBitsPerRe * nResPerSym
            c2[:, :, symIdx - symIdx_first] = c1.reshape(
                (nBitsPerRe, nResPerSym), order="F"
            )
    return c2


def _checkAssignment(symRmBitsToResMapping, virtualReIdx):
    r = int(virtualReIdx) % int(symRmBitsToResMapping.ReStride)
    d = int(virtualReIdx) // int(symRmBitsToResMapping.ReStride)
    if r != 0:
        assignFlag = 0
        if d + 1 >= int(symRmBitsToResMapping.nRes):
            cumltNumAssignedRes = int(symRmBitsToResMapping.nRes)
        else:
            cumltNumAssignedRes = d + 1
    elif d >= int(symRmBitsToResMapping.nRes):
        assignFlag = 0
        cumltNumAssignedRes = int(symRmBitsToResMapping.nRes)
    else:
        cumltNumAssignedRes = d
        assignFlag = 1
    return assignFlag, cumltNumAssignedRes


def _descrambleReLLRs_standard(reLLRs, reIdx, symIdx, c):
    return reLLRs * (1 - 2 * c[:, reIdx, symIdx])


def _descrambleReLLRs_1bit_spx(reLLRs, reIdx, symIdx, c, nl, qam):
    for layerIdx in range(nl):
        cc = c[layerIdx * qam, reIdx, symIdx]
        reLLRs[layerIdx * qam] = reLLRs[layerIdx * qam] * (1 - 2 * cc)
        reLLRs[layerIdx * qam + 1] = reLLRs[layerIdx * qam + 1] * (1 - 2 * cc)
    return reLLRs


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run PUSCH UCI demux part0") from exc
    return np
