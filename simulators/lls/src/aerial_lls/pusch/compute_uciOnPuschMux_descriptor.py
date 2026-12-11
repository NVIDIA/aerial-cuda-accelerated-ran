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

"""Line-by-line translation seed for ``nr_matlab/pxsch/compute_uciOnPuschMux_descriptor.m``."""

from __future__ import annotations

from dataclasses import dataclass as _dataclass
from typing import Any

from aerial_lls.interop.matlab.structure import struct


@_dataclass(frozen=True, slots=True, eq=False)
class _UciMuxSymbolLayout:
    """Symbol coordinates and resource capacities shared by UCI allocation passes."""

    bits_per_re: int
    bits_per_symbol: int
    resource_elements_per_symbol: int
    first_symbol: int
    last_symbol: int
    harq_start_symbol: int
    dmrs_symbols: set[int]


def _assign_reserved_harq_resource_grids(
    layout: _UciMuxSymbolLayout,
    unassigned_bits: Any,
    unassigned_resources: Any,
    reserved_grids: list[Any],
    assigned_bits: int,
    rate_matched_bits: int,
) -> int:
    """Allocate reserved ACK grids and debit their per-symbol resource budgets."""
    for symIdx in range(
        layout.harq_start_symbol - layout.first_symbol,
        layout.last_symbol - layout.first_symbol + 1,
    ):
        if assigned_bits > rate_matched_bits:
            break
        if (
            unassigned_bits[symIdx] == 0
            or symIdx + layout.first_symbol in layout.dmrs_symbols
        ):
            continue
        (reserved_grids[symIdx], assigned_bits) = _assign_RE_grid(
            nUnassignedBitsInSymbol=unassigned_bits[symIdx],
            nUnassignedResInSymbol=unassigned_resources[symIdx],
            nAssignedRmBits=assigned_bits,
            G=rate_matched_bits,
            nBitsPerRe=layout.bits_per_re,
        )
        (unassigned_bits[symIdx], unassigned_resources[symIdx]) = _update_nUnassigned(
            nUnassignedBitsInSymbol=unassigned_bits[symIdx],
            nUnassignedResInSymbol=unassigned_resources[symIdx],
            symRmBitsToResMapping=reserved_grids[symIdx],
            nBitsPerRe=layout.bits_per_re,
        )
    return assigned_bits


def _assign_harq_resource_grids(
    layout: _UciMuxSymbolLayout,
    reserved_grids: list[Any],
    harq_grids: list[Any],
    assigned_bits: int,
    rate_matched_bits: int,
) -> int:
    """Allocate HARQ payload grids within the reserved ACK resources."""
    for symIdx in range(
        layout.harq_start_symbol - layout.first_symbol,
        layout.last_symbol - layout.first_symbol + 1,
    ):
        nRvdRes = reserved_grids[symIdx].nRes
        nRvdBits = nRvdRes * layout.bits_per_re
        if assigned_bits > rate_matched_bits:
            break
        if nRvdBits == 0 or symIdx + layout.first_symbol in layout.dmrs_symbols:
            continue
        (harq_grids[symIdx], assigned_bits) = _assign_RE_grid(
            nUnassignedBitsInSymbol=nRvdBits,
            nUnassignedResInSymbol=nRvdRes,
            nAssignedRmBits=assigned_bits,
            G=rate_matched_bits,
            nBitsPerRe=layout.bits_per_re,
        )
    return assigned_bits


def _assign_csi1_resource_grids(
    layout: _UciMuxSymbolLayout,
    unassigned_bits: Any,
    unassigned_resources: Any,
    csi1_grids: list[Any],
    assigned_bits: int,
    rate_matched_bits: int,
) -> int:
    """Allocate CSI-Part-1 grids from the remaining non-DMRS symbol resources."""
    for symIdx in range(0, layout.last_symbol - layout.first_symbol + 1):
        if assigned_bits >= rate_matched_bits:
            break
        if (
            unassigned_bits[symIdx] == 0
            or symIdx + layout.first_symbol in layout.dmrs_symbols
        ):
            continue
        (csi1_grids[symIdx], assigned_bits) = _assign_RE_grid(
            nUnassignedBitsInSymbol=unassigned_bits[symIdx],
            nUnassignedResInSymbol=unassigned_resources[symIdx],
            nAssignedRmBits=assigned_bits,
            G=rate_matched_bits,
            nBitsPerRe=layout.bits_per_re,
        )
    return assigned_bits


def _update_csi1_resource_budget(
    layout: _UciMuxSymbolLayout,
    punctured_harq: int,
    unassigned_bits: Any,
    unassigned_resources: Any,
    csi1_grids: list[Any],
) -> None:
    """Debit CSI-Part-1 resources, retaining the punctured-HARQ budget reset rule."""
    for symIdx in range(0, layout.last_symbol - layout.first_symbol + 1):
        if symIdx + layout.first_symbol in layout.dmrs_symbols:
            continue
        if punctured_harq:
            (unassigned_bits[symIdx], unassigned_resources[symIdx]) = (
                _update_nUnassigned(
                    nUnassignedBitsInSymbol=layout.bits_per_symbol,
                    nUnassignedResInSymbol=layout.resource_elements_per_symbol,
                    symRmBitsToResMapping=csi1_grids[symIdx],
                    nBitsPerRe=layout.bits_per_re,
                )
            )
        else:
            (unassigned_bits[symIdx], unassigned_resources[symIdx]) = (
                _update_nUnassigned(
                    nUnassignedBitsInSymbol=unassigned_bits[symIdx],
                    nUnassignedResInSymbol=unassigned_resources[symIdx],
                    symRmBitsToResMapping=csi1_grids[symIdx],
                    nBitsPerRe=layout.bits_per_re,
                )
            )


def _assign_csi2_resource_grids(
    layout: _UciMuxSymbolLayout,
    unassigned_bits: Any,
    unassigned_resources: Any,
    csi2_grids: list[Any],
    assigned_bits: int,
    rate_matched_bits: int,
) -> int:
    """Allocate CSI-Part-2 grids and debit their per-symbol resource budgets."""
    for symIdx in range(0, layout.last_symbol - layout.first_symbol + 1):
        if assigned_bits >= rate_matched_bits:
            break
        if (
            unassigned_bits[symIdx] == 0
            or symIdx + layout.first_symbol in layout.dmrs_symbols
        ):
            continue
        (csi2_grids[symIdx], assigned_bits) = _assign_RE_grid(
            nUnassignedBitsInSymbol=unassigned_bits[symIdx],
            nUnassignedResInSymbol=unassigned_resources[symIdx],
            nAssignedRmBits=assigned_bits,
            G=rate_matched_bits,
            nBitsPerRe=layout.bits_per_re,
        )
        (unassigned_bits[symIdx], unassigned_resources[symIdx]) = _update_nUnassigned(
            nUnassignedBitsInSymbol=unassigned_bits[symIdx],
            nUnassignedResInSymbol=unassigned_resources[symIdx],
            symRmBitsToResMapping=csi2_grids[symIdx],
            nBitsPerRe=layout.bits_per_re,
        )
    return assigned_bits


def _assign_sch_resource_grids(
    layout: _UciMuxSymbolLayout,
    unassigned_bits: Any,
    unassigned_resources: Any,
    sch_grids: list[Any],
    assigned_sch_bits: int,
    assigned_csi2_bits: int,
    rate_matched_bits: int,
    num_dmrs_cdm_groups: int,
    data_present: int,
) -> int:
    """Allocate SCH grids with the legacy CSI2-count guard and half-DMRS data layout."""
    for symIdx in range(0, layout.last_symbol - layout.first_symbol + 1):
        if assigned_csi2_bits >= rate_matched_bits:
            break
        if unassigned_bits[symIdx] == 0:
            if not (
                int(num_dmrs_cdm_groups) == 1
                and int(data_present)
                and (symIdx + layout.first_symbol in layout.dmrs_symbols)
            ):
                continue
        reGrid = struct(rmBufferOffset=assigned_sch_bits)
        if symIdx + layout.first_symbol in layout.dmrs_symbols:
            if int(num_dmrs_cdm_groups) == 1 and int(data_present):
                reGrid.nRes = layout.resource_elements_per_symbol // 2
                reGrid.ReStride = 2
            else:
                reGrid.nRes = 0
                reGrid.ReStride = 1
        else:
            reGrid.nRes = int(unassigned_resources[symIdx])
            reGrid.ReStride = 1
        sch_grids[symIdx] = reGrid
        assigned_sch_bits = assigned_sch_bits + reGrid.nRes * layout.bits_per_re
    return assigned_sch_bits


def compute_uciOnPuschMux_descriptor(
    nPrb: int,
    nDataSym: int,
    symIdx_data: Any,
    symIdx_dmrs: Any,
    nl: int,
    Qm: int,
    G_harq: int,
    G_harq_rvd: int,
    G_csi1: int,
    G_csi2: int,
    G_sch: int,
    nHarqBits: int,
    N_id: int,
    n_rnti: int,
    numDmrsCdmGrpsNoData: int,
    isDataPresent: int,
):
    np = _import_numpy()

    nPrb = int(nPrb)
    nDataSym = int(nDataSym)
    symIdx_data = [int(v) for v in np.asarray(symIdx_data).reshape(-1)]
    symIdx_dmrs = [int(v) for v in np.asarray(symIdx_dmrs).reshape(-1)]
    nl = int(nl)
    Qm = int(Qm)
    G_harq = int(G_harq)
    G_harq_rvd = int(G_harq_rvd)
    G_csi1 = int(G_csi1)
    G_csi2 = int(G_csi2)
    G_sch = int(G_sch)
    nHarqBits = int(nHarqBits)

    nBitsPerRe = nl * Qm
    nResPerSym = 12 * nPrb
    nBitsPerSym = nBitsPerRe * nResPerSym
    nDmrsSym = len(symIdx_dmrs)
    nSym = nDmrsSym + nDataSym

    rvdHarqReGrids = [_empty_re_grid() for _ in range(nSym)]
    harqReGrids = [_empty_re_grid() for _ in range(nSym)]
    csi1ReGrids = [_empty_re_grid() for _ in range(nSym)]
    csi2ReGrids = [_empty_re_grid() for _ in range(nSym)]
    schReGrids = [_empty_re_grid() for _ in range(nSym)]

    startDataSymHarq = 0
    for i in range(nDataSym):
        if symIdx_data[i] > symIdx_dmrs[0]:
            startDataSymHarq = i
            break

    harqPunctFlag = 0
    if nHarqBits <= 2 and nHarqBits > 0:
        harqPunctFlag = 1
    elif nHarqBits == 0:
        harqPunctFlag = 1
        G_harq = G_harq_rvd
    else:
        G_harq_rvd = G_harq

    nAssignedHarqRvdRmBits = 0
    nAssignedHarqRmBits = 0
    nAssignedCsi1RmBits = 0
    nAssignedCsi2RmBits = 0
    nAssignedSchRmBits = 0

    nUnassignedBitsInSymbol = np.ones(nDataSym + nDmrsSym, dtype=np.int64) * nBitsPerSym
    nUnassignedResInSymbol = np.ones(nDataSym + nDmrsSym, dtype=np.int64) * nResPerSym

    symIdx_last = max(symIdx_data[-1], symIdx_dmrs[-1])
    symIdx_first = min(symIdx_data[0], symIdx_dmrs[0])
    symIdx_harq = symIdx_data[startDataSymHarq]
    dmrs_set = set(symIdx_dmrs)
    symbol_layout = _UciMuxSymbolLayout(
        bits_per_re=nBitsPerRe,
        bits_per_symbol=nBitsPerSym,
        resource_elements_per_symbol=nResPerSym,
        first_symbol=symIdx_first,
        last_symbol=symIdx_last,
        harq_start_symbol=symIdx_harq,
        dmrs_symbols=dmrs_set,
    )

    nAssignedHarqRvdRmBits = _assign_reserved_harq_resource_grids(
        layout=symbol_layout,
        unassigned_bits=nUnassignedBitsInSymbol,
        unassigned_resources=nUnassignedResInSymbol,
        reserved_grids=rvdHarqReGrids,
        assigned_bits=nAssignedHarqRvdRmBits,
        rate_matched_bits=G_harq_rvd,
    )

    nAssignedHarqRmBits = _assign_harq_resource_grids(
        layout=symbol_layout,
        reserved_grids=rvdHarqReGrids,
        harq_grids=harqReGrids,
        assigned_bits=nAssignedHarqRmBits,
        rate_matched_bits=G_harq,
    )

    nAssignedCsi1RmBits = _assign_csi1_resource_grids(
        layout=symbol_layout,
        unassigned_bits=nUnassignedBitsInSymbol,
        unassigned_resources=nUnassignedResInSymbol,
        csi1_grids=csi1ReGrids,
        assigned_bits=nAssignedCsi1RmBits,
        rate_matched_bits=G_csi1,
    )

    _update_csi1_resource_budget(
        layout=symbol_layout,
        punctured_harq=harqPunctFlag,
        unassigned_bits=nUnassignedBitsInSymbol,
        unassigned_resources=nUnassignedResInSymbol,
        csi1_grids=csi1ReGrids,
    )

    nAssignedCsi2RmBits = _assign_csi2_resource_grids(
        layout=symbol_layout,
        unassigned_bits=nUnassignedBitsInSymbol,
        unassigned_resources=nUnassignedResInSymbol,
        csi2_grids=csi2ReGrids,
        assigned_bits=nAssignedCsi2RmBits,
        rate_matched_bits=G_csi2,
    )

    nAssignedSchRmBits = _assign_sch_resource_grids(
        layout=symbol_layout,
        unassigned_bits=nUnassignedBitsInSymbol,
        unassigned_resources=nUnassignedResInSymbol,
        sch_grids=schReGrids,
        assigned_sch_bits=nAssignedSchRmBits,
        assigned_csi2_bits=nAssignedCsi2RmBits,
        rate_matched_bits=G_sch,
        num_dmrs_cdm_groups=numDmrsCdmGrpsNoData,
        data_present=isDataPresent,
    )

    return struct(
        nBitsPerRe=nBitsPerRe,
        nResPerSym=nResPerSym,
        nDataSym=nDataSym,
        nDmrsSym=nDmrsSym,
        symIdx_data=symIdx_data,
        symIdx_dmrs=symIdx_dmrs,
        harqPunctFlag=harqPunctFlag,
        G_harq=G_harq,
        qam=Qm,
        nl=nl,
        N_id=int(N_id),
        n_rnti=int(n_rnti),
        rvdHarqReGrids=rvdHarqReGrids,
        harqReGrids=harqReGrids,
        csi1ReGrids=csi1ReGrids,
        csi2ReGrids=csi2ReGrids,
        schReGrids=schReGrids,
    )


def _empty_re_grid():
    return struct(nRes=0, ReStride=0, rmBufferOffset=0)


def _assign_RE_grid(
    nUnassignedBitsInSymbol, nUnassignedResInSymbol, nAssignedRmBits, G, nBitsPerRe
):
    np = _import_numpy()
    reGrid = struct(rmBufferOffset=int(nAssignedRmBits))
    nUnassignedRmBits = int(G) - int(nAssignedRmBits)
    if nUnassignedRmBits > int(nUnassignedBitsInSymbol):
        reGrid.nRes = int(nUnassignedResInSymbol)
        reGrid.ReStride = 1
    else:
        reGrid.nRes = (
            int(np.ceil(nUnassignedRmBits / int(nBitsPerRe)))
            if nUnassignedRmBits > 0
            else 0
        )
        reGrid.ReStride = (
            int(np.floor(int(nUnassignedBitsInSymbol) / nUnassignedRmBits))
            if nUnassignedRmBits > 0
            else 1
        )
    nAssignedRmBits = int(nAssignedRmBits) + reGrid.nRes * int(nBitsPerRe)
    return reGrid, nAssignedRmBits


def _update_nUnassigned(
    nUnassignedBitsInSymbol, nUnassignedResInSymbol, symRmBitsToResMapping, nBitsPerRe
):
    nUnassignedBitsInSymbol = int(nUnassignedBitsInSymbol) - int(
        symRmBitsToResMapping.nRes
    ) * int(nBitsPerRe)
    nUnassignedResInSymbol = int(nUnassignedResInSymbol) - int(
        symRmBitsToResMapping.nRes
    )
    return nUnassignedBitsInSymbol, nUnassignedResInSymbol


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to compute PUSCH UCI mux descriptor") from exc
    return np
