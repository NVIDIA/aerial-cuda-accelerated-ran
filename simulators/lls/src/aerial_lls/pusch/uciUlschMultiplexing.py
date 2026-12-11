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

"""Line-by-line translation seed for ``nr_matlab/pxsch/uciUlschMultiplexing.m``."""

from __future__ import annotations

from dataclasses import dataclass as _dataclass
from typing import Any as _Any

from aerial_lls.interop.matlab.structure import struct


@_dataclass(frozen=True, slots=True, eq=False)
class _UciMuxBitGrid:
    """Aligned payload-bit and source-kind grids with their symbol/lane extents."""

    bits: _Any
    source_kinds: _Any
    symbols: int
    lanes: int


@_dataclass(frozen=True, slots=True, eq=False)
class _UciMuxAvailability:
    """Mutable per-symbol UCI/UL-SCH resource indices and remaining counts."""

    uci_re: list[_Any]
    ulsch_re: list[_Any]
    uci_count: _Any
    ulsch_count: _Any


@_dataclass(frozen=True, slots=True, eq=False)
class _UciMuxHopPlan:
    """Existing hop starts and per-payload bit lengths used by allocation passes."""

    count: int
    ack_bits: tuple[int, int]
    csi1_bits: tuple[int, int]
    csi2_bits: tuple[int, int]
    ack_starts: tuple[int, int]
    csi_starts: tuple[int, int]


def _reserve_uci_mux_harq_resources(
    G_harq_rvd: int,
    grid: _UciMuxBitGrid,
    budget: _UciMuxAvailability,
    hops: _UciMuxHopPlan,
    phiBarRvd: list[_Any],
    np: _Any,
) -> None:
    """Reserve ACK resource elements without debiting the payload availability grids."""
    GAckRvdVal = [G_harq_rvd, 0]
    lPrime = [hops.ack_starts[0], hops.ack_starts[1]]
    mCountAck = [0, 0]
    for i in range(hops.count):
        symbol_index = lPrime[i]
        while mCountAck[i] < GAckRvdVal[i]:
            if symbol_index > grid.symbols:
                break
            if budget.uci_count[symbol_index - 1] > 0:
                GAckRvdDiff = GAckRvdVal[i] - mCountAck[i]
                if GAckRvdDiff >= budget.uci_count[symbol_index - 1] * grid.lanes:
                    d = 1
                    mReCount = int(budget.ulsch_count[symbol_index - 1])
                else:
                    d = int(
                        budget.uci_count[symbol_index - 1] * grid.lanes // GAckRvdDiff
                    )
                    mReCount = int(np.ceil(GAckRvdDiff / grid.lanes))
                idxs = budget.ulsch_re[symbol_index - 1][np.arange(mReCount) * d]
                phiBarRvd[symbol_index - 1] = _union(phiBarRvd[symbol_index - 1], idxs)
                mCountAck[i] += mReCount * grid.lanes
            symbol_index += 1


def _debit_uci_mux_resources(
    budget: _UciMuxAvailability, symbol_index: int, used: _Any
) -> None:
    """Debit allocated REs from UCI and UL-SCH availability in order."""
    budget.uci_re[symbol_index - 1] = _setdiff(budget.uci_re[symbol_index - 1], used)
    budget.ulsch_re[symbol_index - 1] = _setdiff(
        budget.ulsch_re[symbol_index - 1], used
    )
    budget.uci_count[symbol_index - 1] = len(budget.uci_re[symbol_index - 1])
    budget.ulsch_count[symbol_index - 1] = len(budget.ulsch_re[symbol_index - 1])


def _allocate_uci_mux_harq_payload(
    g_harq: _Any,
    grid: _UciMuxBitGrid,
    budget: _UciMuxAvailability,
    hops: _UciMuxHopPlan,
    np: _Any,
) -> None:
    """Allocate unpunctured HARQ bits and debit UCI/UL-SCH availability."""
    mCountAck = [0, 0]
    mCountAckAll = 0
    lPrime = [hops.ack_starts[0], hops.ack_starts[1]]
    GHarqAck = [hops.ack_bits[0], hops.ack_bits[1]]
    for i in range(hops.count):
        symbol_index = lPrime[i]
        while mCountAck[i] < GHarqAck[i]:
            if symbol_index > grid.symbols:
                break
            if budget.uci_count[symbol_index - 1] > 0:
                GAckDiff = GHarqAck[i] - mCountAck[i]
                if GAckDiff >= budget.uci_count[symbol_index - 1] * grid.lanes:
                    d = 1
                    mReCount = int(budget.uci_count[symbol_index - 1])
                else:
                    d = int(budget.uci_count[symbol_index - 1] * grid.lanes // GAckDiff)
                    mReCount = int(np.ceil(GAckDiff / grid.lanes))
                used = budget.uci_re[symbol_index - 1][np.arange(mReCount) * d]
                mCountAckAll = _write_uci_mux_payload_bits(
                    used=used,
                    symbol=symbol_index,
                    grid=grid,
                    payload=g_harq,
                    offset=mCountAckAll,
                    counts=mCountAck,
                    hop=i,
                    source_kind=-1,
                )
                _debit_uci_mux_resources(budget, symbol_index, used)
            symbol_index += 1


def _allocate_uci_mux_csi1_payload(
    g_csi1: _Any,
    grid: _UciMuxBitGrid,
    budget: _UciMuxAvailability,
    hops: _UciMuxHopPlan,
    phiBarRvd: list[_Any],
    mBarPhiBarScRvd: _Any,
    np: _Any,
) -> None:
    """Allocate CSI-Part-1 bits while excluding reserved ACK resource elements."""
    mCountCsiPart1 = [0, 0]
    mCountCsiPart1All = 0
    lPrimeCsi = [hops.csi_starts[0], hops.csi_starts[1]]
    GCsiPart1 = [hops.csi1_bits[0], hops.csi1_bits[1]]
    for i in range(hops.count):
        symbol_index = lPrimeCsi[i]
        while (
            symbol_index <= grid.symbols
            and budget.uci_count[symbol_index - 1] - mBarPhiBarScRvd[symbol_index - 1]
            <= 0
        ):
            symbol_index += 1
        while mCountCsiPart1[i] < GCsiPart1[i]:
            if symbol_index > grid.symbols:
                break
            mBarDiff = int(
                budget.uci_count[symbol_index - 1] - mBarPhiBarScRvd[symbol_index - 1]
            )
            GCsi1Diff = GCsiPart1[i] - mCountCsiPart1[i]
            if mBarDiff > 0:
                if GCsi1Diff >= mBarDiff * grid.lanes:
                    d = 1
                    mReCount = mBarDiff
                else:
                    d = int(mBarDiff * grid.lanes // GCsi1Diff)
                    mReCount = int(np.ceil(GCsi1Diff / grid.lanes))
                phiBarTmp = _setdiff(
                    budget.uci_re[symbol_index - 1], phiBarRvd[symbol_index - 1]
                )
                used = phiBarTmp[np.arange(mReCount) * d]
                mCountCsiPart1All = _write_uci_mux_payload_bits(
                    used=used,
                    symbol=symbol_index,
                    grid=grid,
                    payload=g_csi1,
                    offset=mCountCsiPart1All,
                    counts=mCountCsiPart1,
                    hop=i,
                    source_kind=-2,
                )
                _debit_uci_mux_resources(budget, symbol_index, used)
            symbol_index += 1


def _allocate_uci_mux_csi2_payload(
    g_csi2: _Any,
    grid: _UciMuxBitGrid,
    budget: _UciMuxAvailability,
    hops: _UciMuxHopPlan,
    np: _Any,
) -> None:
    """Allocate CSI-Part-2 bits in the remaining UCI resource elements."""
    mCountCsiPart2 = [0, 0]
    mCountCsiPart2All = 0
    lPrimeCsi = [hops.csi_starts[0], hops.csi_starts[1]]
    GCsiPart2 = [hops.csi2_bits[0], hops.csi2_bits[1]]
    for i in range(hops.count):
        symbol_index = lPrimeCsi[i]
        while symbol_index <= grid.symbols and budget.uci_count[symbol_index - 1] <= 0:
            symbol_index += 1
        while mCountCsiPart2[i] < GCsiPart2[i]:
            if symbol_index > grid.symbols:
                break
            if budget.uci_count[symbol_index - 1] > 0:
                GCsi2Diff = GCsiPart2[i] - mCountCsiPart2[i]
                if GCsi2Diff >= budget.uci_count[symbol_index - 1] * grid.lanes:
                    d = 1
                    mReCount = int(budget.uci_count[symbol_index - 1])
                else:
                    d = int(
                        budget.uci_count[symbol_index - 1] * grid.lanes // GCsi2Diff
                    )
                    mReCount = int(np.ceil(GCsi2Diff / grid.lanes))
                used = budget.uci_re[symbol_index - 1][np.arange(mReCount) * d]
                mCountCsiPart2All = _write_uci_mux_payload_bits(
                    used=used,
                    symbol=symbol_index,
                    grid=grid,
                    payload=g_csi2,
                    offset=mCountCsiPart2All,
                    counts=mCountCsiPart2,
                    hop=i,
                    source_kind=-3,
                )
                _debit_uci_mux_resources(budget, symbol_index, used)
            symbol_index += 1


def _allocate_uci_mux_ulsch_payload(
    g_ulsch: _Any,
    grid: _UciMuxBitGrid,
    budget: _UciMuxAvailability,
) -> None:
    """Fill remaining UL-SCH resources in symbol, frequency and lane order."""
    mCountUlsch = 0
    for symbol_index in range(grid.symbols):
        if budget.ulsch_count[symbol_index] > 0:
            for k in budget.ulsch_re[symbol_index]:
                for nu in range(grid.lanes):
                    grid.bits[symbol_index, k, nu] = g_ulsch[mCountUlsch]
                    grid.source_kinds[symbol_index, k, nu] = -4
                    mCountUlsch += 1


def _puncture_uci_mux_harq_payload(
    g_harq: _Any,
    grid: _UciMuxBitGrid,
    hops: _UciMuxHopPlan,
    phiBarRvd: list[_Any],
    mBarPhiBarScRvd: _Any,
    np: _Any,
) -> None:
    """Write punctured HARQ bits and retain the overwritten source-kind tags."""
    mCountAck = [0, 0]
    mCountAckAll = 0
    lPrime = [hops.ack_starts[0], hops.ack_starts[1]]
    GHarqAck = [hops.ack_bits[0], hops.ack_bits[1]]
    for i in range(hops.count):
        symbol_index = lPrime[i]
        while mCountAck[i] < GHarqAck[i]:
            if symbol_index > grid.symbols:
                break
            if mBarPhiBarScRvd[symbol_index - 1] > 0:
                GAckDiff = GHarqAck[i] - mCountAck[i]
                if GAckDiff >= mBarPhiBarScRvd[symbol_index - 1] * grid.lanes:
                    d = 1
                    mReCount = int(mBarPhiBarScRvd[symbol_index - 1])
                else:
                    d = int(mBarPhiBarScRvd[symbol_index - 1] * grid.lanes // GAckDiff)
                    mReCount = int(np.ceil(GAckDiff / grid.lanes))
                used = phiBarRvd[symbol_index - 1][np.arange(mReCount) * d]
                mCountAckAll = _puncture_uci_mux_harq_bits(
                    used=used,
                    symbol=symbol_index,
                    grid=grid,
                    payload=g_harq,
                    offset=mCountAckAll,
                    counts=mCountAck,
                    hop=i,
                )
            symbol_index += 1


def _uci_mux_payload_start_symbols(
    dataSymLoc_array_from_startSym: _Any,
    dmrsSymLoc_array_from_startSym: _Any,
    np: _Any,
) -> tuple[int, int]:
    """Find the first CSI symbol and first data symbol after the initial DMRS."""
    if dataSymLoc_array_from_startSym.size:
        l1Csi = int(dataSymLoc_array_from_startSym[0])
    if dmrsSymLoc_array_from_startSym.size and np.any(
        dmrsSymLoc_array_from_startSym[0] < dataSymLoc_array_from_startSym
    ):
        l1 = int(
            dataSymLoc_array_from_startSym[
                dmrsSymLoc_array_from_startSym[0] < dataSymLoc_array_from_startSym
            ][0]
        )
    else:
        l1 = l1Csi
    return (l1Csi, l1)


def _flatten_uci_mux_codeword(
    mScUlsch: _Any,
    phiUlsch: list[_Any],
    grid: _UciMuxBitGrid,
    data_dtype: _Any,
    np: _Any,
) -> tuple[_Any, _Any]:
    """Flatten original UL-SCH coordinates into the codeword and source-kind vector."""
    cwMapLen = int(np.sum(mScUlsch)) * grid.lanes
    cw = np.zeros(cwMapLen, dtype=data_dtype)
    cwMap = np.zeros(cwMapLen, dtype=np.int16)
    t = 0
    for symbol_index in range(grid.symbols):
        for k in phiUlsch[symbol_index]:
            for nu in range(grid.lanes):
                cw[t] = grid.bits[symbol_index, k, nu]
                cwMap[t] = grid.source_kinds[symbol_index, k, nu]
                t += 1
    return (cw, cwMap)


def _write_uci_mux_payload_bits(
    used: _Any,
    symbol: int,
    grid: _UciMuxBitGrid,
    payload: _Any,
    offset: int,
    counts: list[int],
    hop: int,
    source_kind: int,
) -> int:
    """Write allocated payload bits and counters in the original RE/lane order."""
    for k in used:
        for nu in range(grid.lanes):
            grid.bits[symbol - 1, k, nu] = payload[offset]
            grid.source_kinds[symbol - 1, k, nu] = source_kind
            offset += 1
            counts[hop] += 1
    return offset


def _puncture_uci_mux_harq_bits(
    used: _Any,
    symbol: int,
    grid: _UciMuxBitGrid,
    payload: _Any,
    offset: int,
    counts: list[int],
    hop: int,
) -> int:
    """Overwrite reserved HARQ bits and add the legacy puncture source-kind tag."""
    for k in used:
        for nu in range(grid.lanes):
            grid.bits[symbol - 1, k, nu] = payload[offset]
            grid.source_kinds[symbol - 1, k, nu] = (
                grid.source_kinds[symbol - 1, k, nu] + 5
            )
            offset += 1
            counts[hop] += 1
    return offset


def uciUlschMultiplexing(
    G_harq,
    G_harq_rvd,
    G_csi1,
    G_csi2,
    G,
    g_harq,
    g_csi1,
    g_csi2,
    g_ulsch,
    nPuschSym,
    dataSymLoc_array,
    dmrsSymLoc_array,
    nPrb,
    Nl,
    Qm,
    startSym,
    numDmrsCdmGrpsNoData,
    isDataPresent,
    _route_mode=False,
):
    if not _route_mode and any(
        _is_tensor(value) for value in (g_harq, g_csi1, g_csi2, g_ulsch)
    ):
        return _uciUlschMultiplexing_torch(
            G_harq,
            G_harq_rvd,
            G_csi1,
            G_csi2,
            G,
            g_harq,
            g_csi1,
            g_csi2,
            g_ulsch,
            nPuschSym,
            dataSymLoc_array,
            dmrsSymLoc_array,
            nPrb,
            Nl,
            Qm,
            startSym,
            numDmrsCdmGrpsNoData,
            isDataPresent,
        )
    del isDataPresent
    np = _import_numpy()
    G_harq = int(G_harq)
    G_harq_rvd = int(G_harq_rvd)
    G_csi1 = int(G_csi1)
    G_csi2 = int(G_csi2)
    G = int(G)
    nPuschSym = int(nPuschSym)
    nPrb = int(nPrb)
    NlQm = int(Nl) * int(Qm)
    startSym = int(startSym)

    data_dtype = np.int64 if _route_mode else np.int16
    g_harq = np.asarray(g_harq, dtype=data_dtype).reshape(-1)
    g_csi1 = np.asarray(g_csi1, dtype=data_dtype).reshape(-1)
    g_csi2 = np.asarray(g_csi2, dtype=data_dtype).reshape(-1)
    g_ulsch = np.asarray(g_ulsch, dtype=data_dtype).reshape(-1)

    mScPusch = nPrb * 12
    phiUlschGrid = np.zeros((nPuschSym, mScPusch), dtype=np.int16)
    mScUlschGrid = np.full((nPuschSym, 1), phiUlschGrid.shape[1], dtype=np.int64)

    mScUlsch = mScUlschGrid.copy()
    dmrsSymLoc_array_from_startSym = (
        np.asarray(dmrsSymLoc_array, dtype=np.int64).reshape(-1) - startSym + 1
    )
    dataSymLoc_array_from_startSym = (
        np.asarray(dataSymLoc_array, dtype=np.int64).reshape(-1) - startSym + 1
    )

    if int(numDmrsCdmGrpsNoData) == 1:
        mScUlsch[dmrsSymLoc_array_from_startSym - 1, :] = (
            mScUlsch[dmrsSymLoc_array_from_startSym - 1, :] // 2
        )
    else:
        mScUlsch[dmrsSymLoc_array_from_startSym - 1, :] = 0
    mScUci = mScUlschGrid.copy()
    mScUci[dmrsSymLoc_array_from_startSym - 1, :] = 0

    phiUlsch = [
        np.arange(int(mScUlsch[j, 0]), dtype=np.int64) for j in range(nPuschSym)
    ]
    phiUci = [np.arange(int(mScUci[j, 0]), dtype=np.int64) for j in range(nPuschSym)]

    l1Csi, l1 = _uci_mux_payload_start_symbols(
        dataSymLoc_array_from_startSym, dmrsSymLoc_array_from_startSym, np
    )

    GAck1 = G_harq
    GCsiPart11 = G_csi1
    GCsiPart21 = G_csi2
    nHopPusch = 1
    GAck2 = 0
    GCsiPart12 = 0
    GCsiPart22 = 0
    l2 = 0
    l2Csi = 0

    gBar = np.zeros((nPuschSym, mScPusch, NlQm), dtype=data_dtype)
    gBarMap = np.zeros((nPuschSym, mScPusch, NlQm), dtype=np.int16)

    phiBarUlsch = [arr.copy() for arr in phiUlsch]
    mBarScUlsch = mScUlsch.reshape(-1).copy()
    phiBarUci = [arr.copy() for arr in phiUci]
    mBarScUci = mScUci.reshape(-1).copy()
    phiBarRvd = [np.zeros(0, dtype=np.int64) for _ in range(nPuschSym)]
    bit_grid = _UciMuxBitGrid(
        bits=gBar, source_kinds=gBarMap, symbols=nPuschSym, lanes=NlQm
    )
    resource_budget = _UciMuxAvailability(
        uci_re=phiBarUci,
        ulsch_re=phiBarUlsch,
        uci_count=mBarScUci,
        ulsch_count=mBarScUlsch,
    )
    hop_plan = _UciMuxHopPlan(
        count=nHopPusch,
        ack_bits=(GAck1, GAck2),
        csi1_bits=(GCsiPart11, GCsiPart12),
        csi2_bits=(GCsiPart21, GCsiPart22),
        ack_starts=(l1, l2),
        csi_starts=(l1Csi, l2Csi),
    )

    if G_harq_rvd:
        _reserve_uci_mux_harq_resources(
            G_harq_rvd=G_harq_rvd,
            grid=bit_grid,
            budget=resource_budget,
            hops=hop_plan,
            phiBarRvd=phiBarRvd,
            np=np,
        )

    mBarPhiBarScRvd = np.asarray([len(arr) for arr in phiBarRvd], dtype=np.int64)

    if not G_harq_rvd and G_harq:
        _allocate_uci_mux_harq_payload(
            g_harq=g_harq, grid=bit_grid, budget=resource_budget, hops=hop_plan, np=np
        )

    if G_csi1:
        _allocate_uci_mux_csi1_payload(
            g_csi1=g_csi1,
            grid=bit_grid,
            budget=resource_budget,
            hops=hop_plan,
            phiBarRvd=phiBarRvd,
            mBarPhiBarScRvd=mBarPhiBarScRvd,
            np=np,
        )

    if G_csi2:
        _allocate_uci_mux_csi2_payload(
            g_csi2=g_csi2, grid=bit_grid, budget=resource_budget, hops=hop_plan, np=np
        )

    if G:
        _allocate_uci_mux_ulsch_payload(g_ulsch, bit_grid, resource_budget)

    if G_harq_rvd and G_harq:
        _puncture_uci_mux_harq_payload(
            g_harq=g_harq,
            grid=bit_grid,
            hops=hop_plan,
            phiBarRvd=phiBarRvd,
            mBarPhiBarScRvd=mBarPhiBarScRvd,
            np=np,
        )

    cw, cwMap = _flatten_uci_mux_codeword(
        mScUlsch=mScUlsch,
        phiUlsch=phiUlsch,
        grid=bit_grid,
        data_dtype=data_dtype,
        np=np,
    )

    idxinfo = struct()
    idxinfo.ackInd = np.sort(
        np.concatenate((np.flatnonzero(cwMap == -1), np.flatnonzero(cwMap > 0))) + 1
    ).reshape(-1, 1)
    idxinfo.csi1Ind = (np.flatnonzero(cwMap == -2) + 1).reshape(-1, 1)
    ackRvdCsi2Ind = np.flatnonzero(cwMap == 2) + 1
    idxinfo.ackRvdCsi2Ind = ackRvdCsi2Ind.reshape(-1, 1)
    idxinfo.csi2Ind = np.sort(
        np.concatenate((np.flatnonzero(cwMap == -3) + 1, ackRvdCsi2Ind))
    ).reshape(-1, 1)
    ackRvdUlschInd = np.flatnonzero(cwMap == 1) + 1
    idxinfo.ackRvdUlschInd = ackRvdUlschInd.reshape(-1, 1)
    idxinfo.ulschInd = np.sort(
        np.concatenate((np.flatnonzero(cwMap == -4) + 1, ackRvdUlschInd))
    ).reshape(-1, 1)
    return cw.reshape(-1, 1), idxinfo


def _uciUlschMultiplexing_torch(*args):
    """Prepare the 38.212 route on the host and gather live bits on device."""

    import torch

    fixed = list(args)
    live_positions = (5, 6, 7, 8)
    live = [fixed[index] for index in live_positions]
    target = next(value.device for value in live if isinstance(value, torch.Tensor))
    tensors = [torch.as_tensor(value, device=target).reshape(-1) for value in live]

    import numpy as np

    # Route index zero is reserved for literal zeros left in ``gBar``.  Live
    # input positions start at one so that unassigned REs are not confused
    # with the first HARQ bit when the route is gathered on the device.
    offset = 1
    for position, tensor in zip(live_positions, tensors):
        count = tensor.numel()
        fixed[position] = np.arange(offset, offset + count, dtype=np.int64)
        offset += count
    route, idxinfo = uciUlschMultiplexing(*fixed, _route_mode=True)
    live_source = torch.cat(tensors) if tensors else torch.empty(0, device=target)
    source = torch.cat((live_source.new_zeros(1), live_source))
    route_indices = torch.as_tensor(route.reshape(-1), dtype=torch.long, device=target)
    return source[route_indices].reshape(-1, 1), idxinfo


def _is_tensor(value):
    try:
        import torch
    except ModuleNotFoundError:
        return False
    return isinstance(value, torch.Tensor)


def _union(a, b):
    np = _import_numpy()
    return np.union1d(a, b).astype(np.int64)


def _setdiff(a, b):
    np = _import_numpy()
    return np.setdiff1d(a, b, assume_unique=False).astype(np.int64)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native UCI/ULSCH multiplexing"
        ) from exc
    return np
