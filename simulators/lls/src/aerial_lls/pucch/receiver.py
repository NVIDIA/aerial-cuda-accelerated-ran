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

"""GPU-resident LLS PUCCH receiver."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from aerial_lls.common.reference_signals import low_papr_sequence
from aerial_lls.common.scrambling import build_gold_sequence
from aerial_lls.fec.uci.polar_decoder import (
    PreparedUciPolarDecoderState,
    decode_uci_polar,
)
from aerial_lls.pucch.tables import PucchTables, cyclic_shift_table
from aerial_lls.runtime.device_constants import device_owner_value

from .coding import RM_GENERATOR, derive_format3_sizes
from .config import PucchAlgorithmConfig, PucchCarrierConfig, PucchPduConfig
from .receiver_tables import PucchReceiverTables
from .transmitter import PucchPayload, _hopping
from .transmitter import _cs_for_payload as _cs_for_payload


def _device_constant(
    namespace: object,
    value,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Cache immutable receiver tables before CUDA graph capture."""

    return device_owner_value(value, namespace, value, dtype=dtype, device=device)


@dataclass(frozen=True, slots=True)
class PucchDetection:
    pdu: PucchPduConfig
    sequence1: torch.Tensor
    sequence2: torch.Tensor
    dtx: torch.Tensor
    crc_error1: torch.Tensor
    crc_error2: torch.Tensor
    sinr_db: torch.Tensor
    rsrp_db: torch.Tensor
    rssi_db: torch.Tensor
    interference_db: torch.Tensor
    timing_microseconds: torch.Tensor
    front_end_llrs: torch.Tensor
    segment1_llrs: torch.Tensor
    segment2_llrs: torch.Tensor
    confidence: torch.Tensor | None = None
    sr_indication: torch.Tensor | None = None

    @property
    def harq(self) -> torch.Tensor:
        return self.sequence1[: self.pdu.harq_bits]

    @property
    def sr(self) -> torch.Tensor:
        begin = self.pdu.harq_bits
        return self.sequence1[begin : begin + self.pdu.sr_bits]

    @property
    def csi_part1(self) -> torch.Tensor:
        begin = self.pdu.harq_bits + self.pdu.sr_bits
        return self.sequence1[begin : begin + self.pdu.csi_part1_bits]


def _db(value: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(value)


def _clamp_measurement(value: torch.Tensor) -> torch.Tensor:
    return torch.clamp(
        torch.nan_to_num(value, nan=-99.0, posinf=99.0, neginf=-99.0), -99, 99
    )


def _rm_decode(
    llr: torch.Tensor, bits: int, encoded: int, threshold: float, dtx_mode: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    count = 1 << int(bits)
    indices = torch.arange(count, device=llr.device)
    shifts = torch.arange(bits - 1, -1, -1, device=llr.device)
    messages = torch.bitwise_and(indices[:, None] >> shifts[None, :], 1)
    generator = _device_constant(
        "rm-generator", RM_GENERATOR, dtype=llr.dtype, device=llr.device
    )[:32, :bits]
    codewords = torch.remainder(
        torch.sum(messages[:, None, :].to(llr.dtype) * generator[None, :, :], dim=2), 2
    )
    if encoded > 32:
        derated = torch.zeros(32, dtype=llr.dtype, device=llr.device)
        derated.index_add_(0, torch.arange(encoded, device=llr.device) % 32, llr)
    else:
        derated = llr
    bipolar = 1 - 2 * codewords[:, : derated.numel()]
    metrics = bipolar @ derated
    choice = torch.argmax(metrics)
    selected_message = messages.index_select(0, choice.reshape(1))[0]
    selected_metric = metrics.index_select(0, choice.reshape(1))[0]
    decoded = selected_message.to(torch.uint8)
    confidence = (selected_metric / encoded).square() / torch.mean(
        torch.abs(llr).square()
    )
    factor = min(0.8, max(0.1, 0.2 * math.sqrt(64 / encoded) * math.sqrt(bits / 4)))
    dtx = _device_constant(
        ("dtx-mode", bool(dtx_mode)),
        bool(dtx_mode),
        dtype=torch.bool,
        device=llr.device,
    ) & (confidence < float(factor * threshold))
    return decoded, dtx.to(torch.uint8)


def _decode(
    llr: torch.Tensor,
    bits: int,
    threshold: float,
    dtx_mode: bool,
    list_length: int,
    prepared: PreparedUciPolarDecoderState | None = None,
    defer_polar: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if bits < 12:
        decoded, dtx = _rm_decode(
            llr=llr,
            bits=bits,
            encoded=llr.numel(),
            threshold=threshold,
            dtx_mode=dtx_mode,
        )
        return decoded, dtx, torch.zeros((), dtype=torch.uint8, device=llr.device)
    if defer_polar:
        empty = torch.empty(0, dtype=torch.uint8, device=llr.device)
        zero = torch.zeros((), dtype=torch.uint8, device=llr.device)
        return empty, zero, zero
    decoded, error = decode_uci_polar(
        llr, bits, llr.numel(), list_length=list_length, prepared=prepared
    )
    return (
        decoded.reshape(-1),
        torch.zeros((), dtype=torch.uint8, device=llr.device),
        error,
    )


def _empty(pdu: PucchPduConfig, grid: torch.Tensor) -> PucchDetection:
    empty = torch.empty(0, dtype=torch.uint8, device=grid.device)
    zero = grid.real.new_zeros(())
    empty_llr = grid.real.new_empty(0)
    return PucchDetection(
        pdu=pdu,
        sequence1=empty,
        sequence2=empty,
        dtx=zero.to(torch.uint8),
        crc_error1=zero.to(torch.uint8),
        crc_error2=zero.to(torch.uint8),
        sinr_db=zero,
        rsrp_db=zero,
        rssi_db=zero,
        interference_db=zero,
        timing_microseconds=zero,
        front_end_llrs=empty_llr,
        segment1_llrs=empty_llr,
        segment2_llrs=empty_llr,
    )


def _received(grid: torch.Tensor, pdu: PucchPduConfig) -> torch.Tensor:
    width = 12 * pdu.prb_size
    first = 12 * (pdu.bwp_start + pdu.prb_start)
    if pdu.frequency_hopping:
        split = pdu.symbol_count // 2
        second = 12 * (pdu.bwp_start + pdu.second_hop_prb)
        return torch.cat(
            (
                grid[
                    first : first + width, pdu.start_symbol : pdu.start_symbol + split
                ],
                grid[
                    second : second + width,
                    pdu.start_symbol + split : pdu.start_symbol + pdu.symbol_count,
                ],
            ),
            dim=1,
        )
    return grid[
        first : first + width, pdu.start_symbol : pdu.start_symbol + pdu.symbol_count
    ]


def _common_cyclic_shifts(
    pdu: PucchPduConfig, slot: int, device: torch.device
) -> torch.Tensor:
    needed = 14 * 8 * slot + 8 * (pdu.start_symbol + pdu.symbol_count - 1) + 8
    gold = build_gold_sequence(pdu.hopping_id, needed, device).reshape(-1)
    begins = 14 * 8 * slot + 8 * (
        pdu.start_symbol + torch.arange(pdu.symbol_count, device=device)
    )
    positions = begins[:, None] + torch.arange(8, device=device)
    weights = 1 << torch.arange(8, dtype=torch.int64, device=device)
    return torch.sum(gold[positions].to(torch.int64) * weights, dim=1)


@dataclass(frozen=True, slots=True)
class PreparedPucchF0Group:
    correlations: torch.Tensor
    common: torch.Tensor
    noise: torch.Tensor
    rssi_db: torch.Tensor
    n_rx: int
    n_sym: int


def _f0_offsets(pdu: PucchPduConfig) -> tuple[int, ...]:
    if pdu.harq_bits == 0:
        return (0,)
    if pdu.harq_bits == 1:
        return (0, 3, 6, 9) if pdu.sr_flag else (0, 6)
    return (0, 1, 3, 4, 6, 7, 9, 10) if pdu.sr_flag else (0, 3, 6, 9)


def _f0_metrics(state: PreparedPucchF0Group, pdu: PucchPduConfig) -> torch.Tensor:
    offsets = _f0_offsets(pdu)
    candidates = _device_constant(
        ("f0-offsets", offsets), offsets, dtype=torch.int64, device=state.common.device
    )
    indices = (
        state.common[None, :] + int(pdu.initial_cyclic_shift) + candidates[:, None]
    ) % 12
    symbols = torch.arange(state.n_sym, device=state.common.device)
    return state.correlations[indices, symbols[None, :]].sum(dim=1)


def prepare_pucch_f0_group(
    pdu, tables, grid, slot, group_members
) -> PreparedPucchF0Group:
    received = _received(grid, pdu)
    n_rx = received.shape[2]
    n_sym = pdu.symbol_count
    rssi_source = received
    if pdu.frequency_hopping and received.shape[1] != 2:
        # The accepted cuPHY format-0 kernel always consumes one RE symbol
        # from each hop, even when a permissive RUNSIM template carries a
        # larger nSym value.  Its correlation workspace still has nSym
        # columns, with the unused columns left at zero.
        first = 12 * (pdu.bwp_start + pdu.prb_start)
        second = 12 * (pdu.bwp_start + pdu.second_hop_prb)
        rssi_source = torch.stack(
            (
                grid[first : first + 12, pdu.start_symbol],
                grid[second : second + 12, pdu.start_symbol + 1],
            ),
            dim=1,
        )
        received = torch.zeros((12, n_sym, n_rx), dtype=grid.dtype, device=grid.device)
        received[:, :2] = rssi_source
    rssi_db = _db(
        torch.sum(torch.mean(torch.sum(torch.abs(rssi_source) ** 2, dim=0), dim=0))
    )
    groups, _ = _hopping(pdu, slot, grid.device)
    base = _device_constant(
        "base-sequences", tables.base_sequences, dtype=grid.dtype, device=grid.device
    )
    ramps = cyclic_shift_table(device=grid.device, dtype=grid.dtype)
    common = _common_cyclic_shifts(pdu, slot, grid.device)
    group_values = tuple(
        groups[min(symbol if pdu.frequency_hopping else 0, len(groups) - 1)]
        for symbol in range(n_sym)
    )
    group_indices = _device_constant(
        ("f0-groups", group_values),
        group_values,
        dtype=torch.int64,
        device=grid.device,
    )
    sequences = base[:, group_indices]
    references = sequences[:, None, :] * ramps[:, :, None]
    projected = torch.einsum("qks,qsa->ksa", torch.conj(references), received)
    correlations = torch.sum(torch.abs(projected) ** 2, dim=2)
    members = tuple(group_members) or (pdu,)
    state = PreparedPucchF0Group(
        correlations=correlations,
        common=common,
        noise=torch.sum(correlations),
        rssi_db=rssi_db,
        n_rx=n_rx,
        n_sym=n_sym,
    )
    noise = state.noise
    for member in members:
        if member.harq_bits == 0 and not member.sr_flag:
            continue
        noise = noise - torch.max(_f0_metrics(state, member))
    return PreparedPucchF0Group(
        correlations=correlations,
        common=common,
        noise=noise,
        rssi_db=rssi_db,
        n_rx=n_rx,
        n_sym=n_sym,
    )


def _f0(pdu, carrier, tables, grid, slot, group_members, prepared=None):
    if pdu.harq_bits == 0 and not pdu.sr_flag:
        return _empty(pdu, grid)
    members = tuple(group_members) or (pdu,)
    state = prepared or prepare_pucch_f0_group(
        pdu=pdu, tables=tables, grid=grid, slot=slot, group_members=members
    )
    possible = _f0_metrics(state, pdu)
    maximum, index = torch.max(possible, dim=0)
    threshold = (
        state.noise
        * (7.7 / math.sqrt(state.n_rx * state.n_sym))
        * pdu.dtx_threshold
        / (12 - len(members))
    )
    detected = maximum > threshold
    dtx = (~detected).to(torch.uint8)
    confidence = ((maximum - threshold) / maximum < 0.1).to(torch.uint8)
    if pdu.harq_bits == 0:
        bits = torch.empty(0, dtype=torch.uint8, device=grid.device)
        sr = (
            torch.where(detected, torch.ones_like(dtx), torch.zeros_like(dtx))
            if pdu.sr_flag
            else torch.zeros_like(dtx)
        )
    elif pdu.harq_bits == 1:
        bits = (index // 2 if pdu.sr_flag else index).reshape(1).to(torch.uint8)
        sr = (
            torch.where(detected, (index % 2).to(torch.uint8), torch.zeros_like(dtx))
            if pdu.sr_flag
            else torch.zeros_like(dtx)
        )
    else:
        lookup = (
            ((0, 0), (0, 0), (0, 1), (0, 1), (1, 1), (1, 1), (1, 0), (1, 0))
            if pdu.sr_flag
            else ((0, 0), (0, 1), (1, 1), (1, 0))
        )
        table = _device_constant(
            ("f0-lookup", lookup), lookup, dtype=torch.uint8, device=grid.device
        )
        bits = torch.gather(
            table, 0, index.reshape(1, 1).expand(1, table.shape[1])
        ).squeeze(0)
        sr = (
            torch.where(detected, (index % 2).to(torch.uint8), torch.zeros_like(dtx))
            if pdu.sr_flag
            else torch.zeros_like(dtx)
        )
    if pdu.harq_bits:
        bits = torch.where(detected, bits, torch.full_like(bits, 2))
    rsrp_db = _db(maximum / state.n_sym / (12**2) / state.n_rx)
    zero = grid.real.new_zeros(())
    empty_llr = grid.real.new_empty(0)
    return PucchDetection(
        pdu=pdu,
        sequence1=bits,
        sequence2=torch.empty(0, dtype=torch.uint8, device=grid.device),
        dtx=dtx,
        crc_error1=zero.to(torch.uint8),
        crc_error2=zero.to(torch.uint8),
        sinr_db=zero,
        rsrp_db=rsrp_db,
        rssi_db=state.rssi_db,
        interference_db=zero,
        timing_microseconds=zero,
        front_end_llrs=empty_llr,
        segment1_llrs=empty_llr,
        segment2_llrs=empty_llr,
        confidence=confidence,
        sr_indication=sr,
    )


def _isolate_pucch_format1_user_symbols(
    pdu,
    tables,
    grid,
    dmrs,
    data,
    split,
    data_first,
    dmrs_first,
    n_data,
    n_dmrs,
    ramps,
    shifts,
    centered,
):
    """Remove format-1 OCC and cyclic shifts from data and DMRS symbols."""
    user_dmrs = torch.empty_like(dmrs)
    user_data = torch.empty_like(data)
    for begin, end, d_begin, d_end, m_begin, m_end in (
        (
            (0, split, 0, data_first, 0, dmrs_first),
            (split, pdu.symbol_count, data_first, n_data, dmrs_first, n_dmrs),
        )
        if pdu.frequency_hopping
        else ((0, pdu.symbol_count, 0, n_data, 0, n_dmrs),)
    ):
        docc_value = tables.occ(m_end - m_begin, pdu.time_domain_occ_index)
        aocc_value = tables.occ(d_end - d_begin, pdu.time_domain_occ_index)
        docc = _device_constant(
            ("occ", m_end - m_begin, pdu.time_domain_occ_index),
            docc_value,
            dtype=grid.dtype,
            device=grid.device,
        )
        aocc = _device_constant(
            ("occ", d_end - d_begin, pdu.time_domain_occ_index),
            aocc_value,
            dtype=grid.dtype,
            device=grid.device,
        )
        for i in range(m_begin, m_end):
            ramp = ramps.index_select(1, shifts[2 * i].reshape(1))[:, 0]
            user_dmrs[:, i] = (
                centered[:, i] * torch.conj(docc[i - m_begin] * ramp)[:, None]
            )
        for i in range(d_begin, d_end):
            ramp = ramps.index_select(1, shifts[2 * i + 1].reshape(1))[:, 0]
            user_data[:, i] = data[:, i] * torch.conj(aocc[i - d_begin] * ramp)[:, None]
    return (user_dmrs, user_data)


def _estimate_pucch_format1_hopped_symbols(
    pdu,
    grid,
    rx_tables,
    wt,
    all_w,
    data_first,
    n_rx,
    n_data,
    user_dmrs,
    dmrs_first,
    center,
    user_data,
):
    """Estimate both format-1 hops and combine equalized data symbols."""
    mapping = {
        4: (wt(1, 1), wt(1, 1)),
        5: (wt(1, 1), wt(2, 1)),
        6: (wt(2, 1), wt(1, 2)),
        7: (all_w[1], all_w[1]),
        8: (all_w[0], all_w[0]),
        9: (all_w[0], all_w[3]),
        10: (all_w[3], all_w[2]),
        11: (all_w[3], all_w[5]),
        12: (all_w[4], all_w[4]),
        13: (all_w[4], all_w[7]),
        14: (all_w[7], all_w[6]),
    }
    (wt_first, wt_second) = mapping[pdu.symbol_count]
    first_estimate = torch.empty(
        (12, data_first, n_rx), dtype=grid.dtype, device=grid.device
    )
    second_estimate = torch.empty(
        (12, n_data - data_first, n_rx), dtype=grid.dtype, device=grid.device
    )
    rsrp = grid.real.new_zeros(())
    for antenna in range(n_rx):
        average = torch.mean(user_dmrs[:, :dmrs_first, antenna], dim=1) * torch.conj(
            center
        )
        rsrp += torch.abs(torch.mean(average)) ** 2
        first_estimate[:, :, antenna] = (
            rx_tables.f1_frequency @ user_dmrs[:, :dmrs_first, antenna] @ wt_first
        )
        average = torch.mean(user_dmrs[:, dmrs_first:, antenna], dim=1) * torch.conj(
            center
        )
        rsrp += torch.abs(torch.mean(average)) ** 2
        second_estimate[:, :, antenna] = (
            rx_tables.f1_frequency @ user_dmrs[:, dmrs_first:, antenna] @ wt_second
        )
    first_estimate *= torch.conj(center)[:, None, None]
    second_estimate *= torch.conj(center)[:, None, None]
    qam = torch.sum(user_data[:, :data_first] * torch.conj(first_estimate)) + torch.sum(
        user_data[:, data_first:] * torch.conj(second_estimate)
    )
    rsrp_db = _db(rsrp / n_rx / 2)
    return (qam, rsrp_db)


def _estimate_pucch_format1_unhopped_symbols(
    grid, rx_tables, pdu, all_w, n_data, n_rx, user_dmrs, center, user_data
):
    """Estimate the unhopped format-1 channel and combine equalized symbols."""
    mapping = {
        4: all_w[0],
        5: all_w[3],
        6: all_w[4],
        7: all_w[7],
        8: all_w[8],
        9: all_w[9],
        10: all_w[10],
        11: all_w[11],
        12: all_w[12],
        13: all_w[13],
        14: all_w[14],
    }
    estimate = torch.empty((12, n_data, n_rx), dtype=grid.dtype, device=grid.device)
    rsrp = grid.real.new_zeros(())
    for antenna in range(n_rx):
        average = torch.mean(user_dmrs[:, :, antenna], dim=1) * torch.conj(center)
        rsrp += torch.abs(torch.mean(average)) ** 2
        estimate[:, :, antenna] = (
            rx_tables.f1_frequency
            @ user_dmrs[:, :, antenna]
            @ mapping[pdu.symbol_count]
        )
    estimate *= torch.conj(center)[:, None, None]
    qam = torch.sum(user_data * torch.conj(estimate))
    rsrp_db = _db(rsrp / n_rx)
    return (qam, rsrp_db)


def _isolate_pucch_format1_batch_symbols(
    tables,
    grid,
    dmrs,
    data,
    first_pdu,
    split,
    data_first,
    dmrs_first,
    n_data,
    n_dmrs,
    device,
    ramps,
    shifts,
    centered,
):
    """Remove format-1 OCC and cyclic shifts for the compatible PDU batch."""
    user_dmrs = torch.empty_like(dmrs)
    user_data = torch.empty_like(data)
    halves = (
        (
            (0, split, 0, data_first, 0, dmrs_first),
            (split, first_pdu.symbol_count, data_first, n_data, dmrs_first, n_dmrs),
        )
        if first_pdu.frequency_hopping
        else ((0, first_pdu.symbol_count, 0, n_data, 0, n_dmrs),)
    )
    for begin, end, d_begin, d_end, m_begin, m_end in halves:
        docc_value = tables.occ(m_end - m_begin, first_pdu.time_domain_occ_index)
        docc = _device_constant(
            ("occ", m_end - m_begin, first_pdu.time_domain_occ_index),
            docc_value,
            dtype=grid.dtype,
            device=device,
        )
        aocc_value = tables.occ(d_end - d_begin, first_pdu.time_domain_occ_index)
        aocc = _device_constant(
            ("occ", d_end - d_begin, first_pdu.time_domain_occ_index),
            aocc_value,
            dtype=grid.dtype,
            device=device,
        )
        for index in range(m_begin, m_end):
            ramp = ramps.index_select(1, shifts[2 * index].reshape(1))[:, 0]
            reference = torch.conj(docc[index - m_begin] * ramp)
            user_dmrs[:, :, index] = centered[:, :, index] * reference[None, :, None]
        for index in range(d_begin, d_end):
            ramp = ramps.index_select(1, shifts[2 * index + 1].reshape(1))[:, 0]
            reference = torch.conj(aocc[index - d_begin] * ramp)
            user_data[:, :, index] = data[:, :, index] * reference[None, :, None]
    return (user_dmrs, user_data)


def _estimate_pucch_format1_batch_symbols(
    grid,
    rx_tables,
    first_pdu,
    batch,
    data_first,
    n_rx,
    device,
    n_data,
    dmrs_first,
    n_dmrs,
    user_dmrs,
    center,
    user_data,
    rsrp,
):
    """Estimate format-1 channels and combine batch data without changing reduction order."""
    if first_pdu.frequency_hopping:
        first_estimate = torch.empty(
            (batch, 12, data_first, n_rx), dtype=grid.dtype, device=device
        )
        second_estimate = torch.empty(
            (batch, 12, n_data - data_first, n_rx), dtype=grid.dtype, device=device
        )
        first_weights = (
            torch.ones((dmrs_first, data_first), dtype=grid.dtype, device=device)
            / dmrs_first
        )
        second_weights = torch.ones(
            (n_dmrs - dmrs_first, n_data - data_first), dtype=grid.dtype, device=device
        ) / (n_dmrs - dmrs_first)
        for antenna in range(n_rx):
            average = (
                torch.mean(user_dmrs[:, :, :dmrs_first, antenna], dim=2)
                * torch.conj(center)[None]
            )
            rsrp += torch.abs(torch.mean(average, dim=1)) ** 2
            first_estimate[:, :, :, antenna] = (
                rx_tables.f1_frequency
                @ user_dmrs[:, :, :dmrs_first, antenna]
                @ first_weights
            )
            average = (
                torch.mean(user_dmrs[:, :, dmrs_first:, antenna], dim=2)
                * torch.conj(center)[None]
            )
            rsrp += torch.abs(torch.mean(average, dim=1)) ** 2
            second_estimate[:, :, :, antenna] = (
                rx_tables.f1_frequency
                @ user_dmrs[:, :, dmrs_first:, antenna]
                @ second_weights
            )
        first_estimate *= torch.conj(center)[None, :, None, None]
        second_estimate *= torch.conj(center)[None, :, None, None]
        qam = torch.sum(
            user_data[:, :, :data_first] * torch.conj(first_estimate), dim=(1, 2, 3)
        ) + torch.sum(
            user_data[:, :, data_first:] * torch.conj(second_estimate), dim=(1, 2, 3)
        )
        rsrp_db = _db(rsrp / n_rx / 2)
    else:
        estimate = torch.empty(
            (batch, 12, n_data, n_rx), dtype=grid.dtype, device=device
        )
        weights = torch.ones((n_dmrs, n_data), dtype=grid.dtype, device=device) / n_dmrs
        for antenna in range(n_rx):
            average = (
                torch.mean(user_dmrs[:, :, :, antenna], dim=2)
                * torch.conj(center)[None]
            )
            rsrp += torch.abs(torch.mean(average, dim=1)) ** 2
            estimate[:, :, :, antenna] = (
                rx_tables.f1_frequency @ user_dmrs[:, :, :, antenna] @ weights
            )
        estimate *= torch.conj(center)[None, :, None, None]
        qam = torch.sum(user_data * torch.conj(estimate), dim=(1, 2, 3))
        rsrp_db = _db(rsrp / n_rx)
    return (qam, rsrp_db)


def _pucch_format1_batch_harq_bits(first_pdu, qam, batch, device, detected):
    """Demodulate batched format-1 HARQ bits and apply the DTX sentinel."""
    if first_pdu.harq_bits == 2:
        bits = torch.stack((qam.real <= 0, qam.imag <= 0), dim=1).to(torch.uint8)
    elif first_pdu.harq_bits == 1:
        bits = (((1 - 1j) * qam).real <= 0).to(torch.uint8)[:, None]
    else:
        bits = torch.empty((batch, 0), dtype=torch.uint8, device=device)
    if first_pdu.harq_bits:
        bits = torch.where(detected[:, None], bits, torch.full_like(bits, 2))
    return bits


def _pucch_format1_batch_sr_indication(first_pdu, detected, qam, dtx, device):
    """Resolve batched format-1 SR indications from detection and HARQ presence."""
    if first_pdu.harq_bits == 0:
        sr = torch.where(detected, (qam.real > 0).to(torch.uint8), dtx.new_zeros(()))
    else:
        sr = torch.where(
            detected,
            _device_constant(
                ("sr-flag", first_pdu.sr_flag),
                first_pdu.sr_flag,
                dtype=torch.uint8,
                device=device,
            ),
            dtx.new_zeros(()),
        )
    return sr


def _pucch_format1_batch_dtx_thresholds(pdus, grid, device, group_sizes, n_rx, rssi):
    """Scale immutable per-PDU thresholds by received power, antenna count and group size."""
    threshold_values = tuple((pdu.dtx_threshold for pdu in pdus))
    thresholds = _device_constant(
        ("f1-thresholds", threshold_values),
        threshold_values,
        dtype=grid.real.dtype,
        device=device,
    )
    sizes = _device_constant(
        ("f1-group-sizes", tuple(group_sizes)),
        tuple(group_sizes),
        dtype=grid.real.dtype,
        device=device,
    )
    # Keep cached base thresholds immutable across warm-up, capture and replay;
    # repeated warm-up must not compound the scale factor.
    thresholds = thresholds * (
        (31 / 3 if n_rx <= 2 else 23.5 if n_rx <= 5 else 370 / 4)
        * torch.pow(rssi.square(), 0.94)
        / torch.pow(sizes, 5.25 / 12)
    )
    thresholds = torch.clamp(thresholds, min=1e-16)
    return thresholds


def _f1(pdu, carrier, tables, rx_tables, grid, slot, group_size):
    if pdu.harq_bits == 0 and not pdu.sr_flag:
        return _empty(pdu, grid)
    received = _received(grid, pdu)
    n_rx = received.shape[2]
    n_data = pdu.symbol_count // 2
    n_dmrs = pdu.symbol_count - n_data
    dmrs = received[:, 0::2, :][:, :n_dmrs].clone()
    data = received[:, 1::2, :][:, :n_data].clone()
    rssi = torch.mean(torch.abs(dmrs) ** 2)
    rssi_db = _db(rssi * n_rx * 12)
    _unused_dummy = PucchPayload(
        torch.zeros(max(2, pdu.harq_bits), dtype=torch.uint8, device=grid.device),
        torch.empty(0, dtype=torch.uint8, device=grid.device),
    )
    groups, _ = _hopping(pdu, slot, grid.device)
    common = _common_cyclic_shifts(pdu, slot, grid.device)
    shifts = torch.remainder(common + pdu.initial_cyclic_shift, 12)
    ramps = cyclic_shift_table(device=grid.device, dtype=grid.dtype)
    base = _device_constant(
        "base-sequences", tables.base_sequences, dtype=grid.dtype, device=grid.device
    )
    center = rx_tables.f1_center
    split = pdu.symbol_count // 2 if pdu.frequency_hopping else pdu.symbol_count
    data_first = sum(i % 2 == 1 for i in range(split))
    dmrs_first = split - data_first
    sequence = base[:, groups[0]]
    data[:, :data_first] *= torch.conj(sequence)[:, None, None]
    centered = torch.empty_like(dmrs)
    centered[:, :dmrs_first] = (
        dmrs[:, :dmrs_first]
        * torch.conj(sequence)[:, None, None]
        * center[:, None, None]
    )
    if pdu.frequency_hopping:
        if pdu.group_hopping:
            sequence = base[:, groups[1]]
        data[:, data_first:] *= torch.conj(sequence)[:, None, None]
        centered[:, dmrs_first:] = (
            dmrs[:, dmrs_first:]
            * torch.conj(sequence)[:, None, None]
            * center[:, None, None]
        )
    else:
        centered = dmrs * torch.conj(sequence)[:, None, None] * center[:, None, None]
    user_dmrs, user_data = _isolate_pucch_format1_user_symbols(
        pdu=pdu,
        tables=tables,
        grid=grid,
        dmrs=dmrs,
        data=data,
        split=split,
        data_first=data_first,
        dmrs_first=dmrs_first,
        n_data=n_data,
        n_dmrs=n_dmrs,
        ramps=ramps,
        shifts=shifts,
        centered=centered,
    )
    isolated = torch.einsum("ij,jka->ika", rx_tables.f1_noise, user_dmrs)
    noise = torch.sum(torch.abs(isolated) ** 2) / (
        n_dmrs * n_rx * rx_tables.f1_noise_dimension
    )
    noise_db = _db(noise)
    signal = rssi - noise
    snr = torch.where(
        signal <= 0, torch.full_like(signal, -65.6), _db(torch.abs(signal)) - noise_db
    )
    snr = torch.clamp(snr, -65.6, 65.6)
    centered_dmrs = torch.conj(center)[:, None, None] * user_dmrs
    correlation = torch.sum(torch.conj(centered_dmrs[:-1]) * centered_dmrs[1:]) / (
        n_rx * 11 * n_dmrs
    )
    timing = (
        -1e6 * torch.angle(correlation) / (2 * torch.pi * carrier.subcarrier_spacing_hz)
    )

    def wt(rows, columns):
        return torch.ones((rows, columns), dtype=grid.dtype, device=grid.device) / rows

    all_w = (
        wt(2, 2),
        wt(2, 2),
        wt(2, 3),
        wt(3, 2),
        wt(3, 3),
        wt(3, 3),
        wt(3, 4),
        wt(4, 3),
        wt(4, 4),
        wt(5, 4),
        wt(5, 5),
        wt(6, 5),
        wt(6, 6),
        wt(7, 6),
        wt(7, 7),
    )
    if pdu.frequency_hopping:
        qam, rsrp_db = _estimate_pucch_format1_hopped_symbols(
            pdu=pdu,
            grid=grid,
            rx_tables=rx_tables,
            wt=wt,
            all_w=all_w,
            data_first=data_first,
            n_rx=n_rx,
            n_data=n_data,
            user_dmrs=user_dmrs,
            dmrs_first=dmrs_first,
            center=center,
            user_data=user_data,
        )
    else:
        qam, rsrp_db = _estimate_pucch_format1_unhopped_symbols(
            grid=grid,
            rx_tables=rx_tables,
            pdu=pdu,
            all_w=all_w,
            n_data=n_data,
            n_rx=n_rx,
            user_dmrs=user_dmrs,
            center=center,
            user_data=user_data,
        )
    threshold = (
        pdu.dtx_threshold
        * (31 / 3 if n_rx <= 2 else 23.5 if n_rx <= 5 else 370 / 4)
        * torch.pow(rssi.square(), 0.94)
        / (int(group_size) ** (5.25 / 12))
    )
    threshold = torch.clamp(threshold, min=1e-16)
    power = torch.abs(qam).square()
    detected = power > threshold
    dtx = (~detected).to(torch.uint8)
    confidence = ((power - threshold) / power < 0.1).to(torch.uint8)
    if pdu.harq_bits == 2:
        bits = torch.stack((qam.real <= 0, qam.imag <= 0)).to(torch.uint8)
    elif pdu.harq_bits == 1:
        bits = (((1 - 1j) * qam).real <= 0).reshape(1).to(torch.uint8)
    else:
        bits = torch.empty(0, dtype=torch.uint8, device=grid.device)
    if pdu.harq_bits:
        bits = torch.where(detected, bits, torch.full_like(bits, 2))
    zero = grid.real.new_zeros(())
    timing = torch.where(detected, timing, zero)
    sr = torch.where(
        detected,
        (qam.real > 0).to(torch.uint8)
        if pdu.harq_bits == 0
        else _device_constant(
            ("sr-flag", pdu.sr_flag), pdu.sr_flag, dtype=torch.uint8, device=grid.device
        ),
        torch.zeros_like(dtx),
    )
    empty_llr = grid.real.new_empty(0)
    return PucchDetection(
        pdu=pdu,
        sequence1=bits,
        sequence2=torch.empty(0, dtype=torch.uint8, device=grid.device),
        dtx=dtx,
        crc_error1=zero.to(torch.uint8),
        crc_error2=zero.to(torch.uint8),
        sinr_db=snr,
        rsrp_db=rsrp_db,
        rssi_db=rssi_db,
        interference_db=noise_db,
        timing_microseconds=timing,
        front_end_llrs=empty_llr,
        segment1_llrs=empty_llr,
        segment2_llrs=empty_llr,
        confidence=confidence,
        sr_indication=sr,
    )


def detect_pucch_f1_batch(
    pdus: tuple[PucchPduConfig, ...],
    carrier: PucchCarrierConfig,
    tables: PucchTables,
    rx_tables: PucchReceiverTables,
    grid: torch.Tensor,
    *,
    slot_index: int,
    group_sizes: tuple[int, ...],
) -> tuple[PucchDetection, ...]:
    """Detect structurally compatible format-1 PDUs in one GPU batch."""

    if not pdus:
        return ()
    first_pdu = pdus[0]
    signature = lambda pdu: (
        pdu.format_type,
        pdu.start_symbol,
        pdu.symbol_count,
        pdu.frequency_hopping,
        pdu.group_hopping,
        pdu.sequence_hopping,
        pdu.hopping_id,
        pdu.initial_cyclic_shift,
        pdu.time_domain_occ_index,
        pdu.harq_bits,
        pdu.sr_flag,
    )
    if first_pdu.format_type != 1 or any(
        signature(pdu) != signature(first_pdu) for pdu in pdus[1:]
    ):
        raise ValueError("batched PUCCH format-1 PDUs are not compatible")
    if len(group_sizes) != len(pdus):
        raise ValueError("one PUCCH group size is required per batched PDU")
    if first_pdu.harq_bits == 0 and not first_pdu.sr_flag:
        return tuple(_empty(pdu, grid) for pdu in pdus)

    device = grid.device
    batch = len(pdus)
    n_rx = grid.shape[2]
    n_data = first_pdu.symbol_count // 2
    n_dmrs = first_pdu.symbol_count - n_data
    split = (
        first_pdu.symbol_count // 2
        if first_pdu.frequency_hopping
        else first_pdu.symbol_count
    )
    offsets = torch.arange(12, dtype=torch.int64, device=device)
    first_values = tuple(pdu.bwp_start + pdu.prb_start for pdu in pdus)
    first_frequencies = (
        12
        * _device_constant(
            ("f1-first", first_values),
            first_values,
            dtype=torch.int64,
            device=device,
        )[:, None]
        + offsets[None]
    )
    first_symbols = first_pdu.start_symbol + torch.arange(
        split, dtype=torch.int64, device=device
    )
    received_first = grid[
        first_frequencies[:, :, None], first_symbols[None, None, :], :
    ]
    if first_pdu.frequency_hopping:
        second_values = tuple(pdu.bwp_start + pdu.second_hop_prb for pdu in pdus)
        second_frequencies = (
            12
            * _device_constant(
                ("f1-second", second_values),
                second_values,
                dtype=torch.int64,
                device=device,
            )[:, None]
            + offsets[None]
        )
        second_symbols = first_pdu.start_symbol + torch.arange(
            split, first_pdu.symbol_count, dtype=torch.int64, device=device
        )
        received = torch.cat(
            (
                received_first,
                grid[
                    second_frequencies[:, :, None],
                    second_symbols[None, None, :],
                    :,
                ],
            ),
            dim=2,
        )
    else:
        received = received_first

    dmrs = received[:, :, 0::2, :][:, :, :n_dmrs].clone()
    data = received[:, :, 1::2, :][:, :, :n_data].clone()
    rssi = torch.mean(torch.abs(dmrs) ** 2, dim=(1, 2, 3))
    rssi_db = _db(rssi * n_rx * 12)
    slot = int(slot_index) % carrier.slots_per_frame
    groups, _ = _hopping(first_pdu, slot, device)
    common = _common_cyclic_shifts(first_pdu, slot, device)
    shifts = torch.remainder(common + first_pdu.initial_cyclic_shift, 12)
    ramps = cyclic_shift_table(device=device, dtype=grid.dtype)
    base = _device_constant(
        "base-sequences",
        tables.base_sequences,
        dtype=grid.dtype,
        device=device,
    )
    center = rx_tables.f1_center
    data_first = sum(index % 2 == 1 for index in range(split))
    dmrs_first = split - data_first

    sequence = base[:, groups[0]]
    data[:, :, :data_first] *= torch.conj(sequence)[None, :, None, None]
    centered = torch.empty_like(dmrs)
    centered[:, :, :dmrs_first] = (
        dmrs[:, :, :dmrs_first]
        * torch.conj(sequence)[None, :, None, None]
        * center[None, :, None, None]
    )
    if first_pdu.frequency_hopping:
        if first_pdu.group_hopping:
            sequence = base[:, groups[1]]
        data[:, :, data_first:] *= torch.conj(sequence)[None, :, None, None]
        centered[:, :, dmrs_first:] = (
            dmrs[:, :, dmrs_first:]
            * torch.conj(sequence)[None, :, None, None]
            * center[None, :, None, None]
        )
    else:
        centered = (
            dmrs
            * torch.conj(sequence)[None, :, None, None]
            * center[None, :, None, None]
        )

    user_dmrs, user_data = _isolate_pucch_format1_batch_symbols(
        tables=tables,
        grid=grid,
        dmrs=dmrs,
        data=data,
        first_pdu=first_pdu,
        split=split,
        data_first=data_first,
        dmrs_first=dmrs_first,
        n_data=n_data,
        n_dmrs=n_dmrs,
        device=device,
        ramps=ramps,
        shifts=shifts,
        centered=centered,
    )

    isolated = torch.einsum("ij,bjka->bika", rx_tables.f1_noise, user_dmrs)
    noise = torch.sum(torch.abs(isolated) ** 2, dim=(1, 2, 3)) / (
        n_dmrs * n_rx * rx_tables.f1_noise_dimension
    )
    noise_db = _db(noise)
    signal = rssi - noise
    snr = torch.where(
        signal <= 0,
        torch.full_like(signal, -65.6),
        _db(torch.abs(signal)) - noise_db,
    )
    snr = torch.clamp(snr, -65.6, 65.6)
    centered_dmrs = torch.conj(center)[None, :, None, None] * user_dmrs
    correlation = torch.sum(
        torch.conj(centered_dmrs[:, :-1]) * centered_dmrs[:, 1:],
        dim=(1, 2, 3),
    ) / (n_rx * 11 * n_dmrs)
    timing = (
        -1e6 * torch.angle(correlation) / (2 * torch.pi * carrier.subcarrier_spacing_hz)
    )

    rsrp = grid.real.new_zeros((batch,))
    (qam, rsrp_db) = _estimate_pucch_format1_batch_symbols(
        grid=grid,
        rx_tables=rx_tables,
        first_pdu=first_pdu,
        batch=batch,
        data_first=data_first,
        n_rx=n_rx,
        device=device,
        n_data=n_data,
        dmrs_first=dmrs_first,
        n_dmrs=n_dmrs,
        user_dmrs=user_dmrs,
        center=center,
        user_data=user_data,
        rsrp=rsrp,
    )

    thresholds = _pucch_format1_batch_dtx_thresholds(
        pdus=pdus,
        grid=grid,
        device=device,
        group_sizes=group_sizes,
        n_rx=n_rx,
        rssi=rssi,
    )
    power = torch.abs(qam).square()
    detected = power > thresholds
    dtx = (~detected).to(torch.uint8)
    confidence = ((power - thresholds) / power < 0.1).to(torch.uint8)
    bits = _pucch_format1_batch_harq_bits(
        first_pdu=first_pdu, qam=qam, batch=batch, device=device, detected=detected
    )
    timing = torch.where(detected, timing, torch.zeros_like(timing))
    sr = _pucch_format1_batch_sr_indication(
        first_pdu=first_pdu, detected=detected, qam=qam, dtx=dtx, device=device
    )
    empty = torch.empty(0, dtype=torch.uint8, device=device)
    empty_llr = grid.real.new_empty(0)
    zero_u8 = torch.zeros((), dtype=torch.uint8, device=device)
    return tuple(
        PucchDetection(
            pdu=pdu,
            sequence1=bits[index],
            sequence2=empty,
            dtx=dtx[index],
            crc_error1=zero_u8,
            crc_error2=zero_u8,
            sinr_db=snr[index],
            rsrp_db=rsrp_db[index],
            rssi_db=rssi_db[index],
            interference_db=noise_db[index],
            timing_microseconds=timing[index],
            front_end_llrs=empty_llr,
            segment1_llrs=empty_llr,
            segment2_llrs=empty_llr,
            confidence=confidence[index],
            sr_indication=sr[index],
        )
        for index, pdu in enumerate(pdus)
    )


def _filter_f2(chest, prb, tables):
    if prb <= 4:
        return torch.einsum("ij,jka->ika", tables.f2_frequency[prb - 1], chest)
    blocks = math.ceil(prb / 4)
    full = torch.zeros(
        (12 * prb, chest.shape[1], chest.shape[2]),
        dtype=chest.dtype,
        device=chest.device,
    )
    matrix = tables.f2_frequency[3]
    for block in range(blocks):
        if (block + 1) * 4 < prb:
            source = 16 * block
            target = 48 * block
            skip = 0
            stop = target + 48
        else:
            skip = (blocks * 4 - prb) * 4
            source = 16 * block - skip
            target = 48 * block
            stop = 12 * prb
        full[target:stop] = torch.einsum(
            "ij,jka->ika", matrix, chest[source : source + 16]
        )[skip * 3 :]
    return full


def _filter_f3(chest, prb, tables):
    """Apply MATLAB's four-PRB overlapping filter to every F3 DMRS RE."""

    if prb <= 4:
        return torch.einsum("ij,jka->ika", tables.f3_frequency[prb - 1], chest)
    blocks = math.ceil(prb / 4)
    matrix = tables.f3_frequency[3]
    filtered = []
    for block in range(blocks):
        output_start = 48 * block
        output_stop = min(output_start + 48, 12 * prb)
        overlap = 12 * (blocks * 4 - prb) if block == blocks - 1 else 0
        input_start = output_start - overlap
        values = torch.einsum(
            "ij,jka->ika", matrix, chest[input_start : input_start + 48]
        )
        filtered.append(values[overlap : overlap + output_stop - output_start])
    return torch.cat(filtered, dim=0)


def _f2(pdu, carrier, rx_tables, grid, slot, algorithm, prepared, defer_polar):
    received = _received(grid, pdu)
    n_rx = received.shape[2]
    width = 12 * pdu.prb_size
    n_sym = pdu.symbol_count
    rssi_db = _db(
        torch.sum(torch.mean(torch.sum(torch.abs(received) ** 2, dim=0), dim=0))
    )
    y_dmrs = received[1::3]
    x = []
    for symbol in range(n_sym):
        prb = pdu.bwp_start + (
            pdu.second_hop_prb if symbol and pdu.frequency_hopping else pdu.prb_start
        )
        offset = 4 * prb
        seed = (
            2**17
            * (14 * slot + pdu.start_symbol + symbol + 1)
            * (2 * pdu.dmrs_scrambling_id + 1)
            + 2 * pdu.dmrs_scrambling_id
        ) % 2**31
        bits = build_gold_sequence(
            seed, pdu.prb_size * 8 + 2 * offset, grid.device
        ).reshape(-1)[2 * offset :]
        pairs = bits.reshape(-1, 2).to(grid.real.dtype)
        x.append(
            torch.complex(1 - 2 * pairs[:, 0], 1 - 2 * pairs[:, 1]) * math.sqrt(0.5)
        )
    x_dmrs = torch.stack(x, dim=1).to(grid.dtype)
    chest = y_dmrs * torch.conj(x_dmrs)[:, :, None]
    correlation = torch.sum(torch.conj(chest[:3]) * chest[1:4]) / (n_rx * 3 * n_sym)
    timing = (
        -1e6
        * torch.angle(correlation)
        / (2 * torch.pi * carrier.subcarrier_spacing_hz * 3)
    )
    full = _filter_f2(chest, pdu.prb_size, rx_tables)
    rsrp = torch.mean(torch.abs(full) ** 2)
    rsrp_db = _db(rsrp)
    residual = y_dmrs - x_dmrs[:, :, None] * full[1::3]
    noise = torch.mean(torch.abs(residual) ** 2)
    noise_db = _db(noise) - 10 * math.log10(1.75 / 3)
    snr = rsrp_db - noise_db
    data_values = tuple(i for i in range(width) if i % 3 != 1)
    data_indices = _device_constant(
        ("f2-data", data_values), data_values, dtype=torch.int64, device=grid.device
    )
    symbols = []
    for symbol in range(n_sym):
        symbols.append(
            torch.sum(
                torch.conj(full[data_indices, symbol]) * received[data_indices, symbol],
                dim=1,
            )
        )
    values = torch.cat(symbols)
    scrambled = torch.empty(
        2 * values.numel(), dtype=grid.real.dtype, device=grid.device
    )
    scaled = 2 * values / noise
    zero_noise = noise == 0
    scrambled[0::2] = torch.where(
        zero_noise, torch.full_like(scaled.real, float("nan")), scaled.real
    )
    scrambled[1::2] = torch.where(
        zero_noise, torch.zeros_like(scaled.imag), scaled.imag
    )
    gold = build_gold_sequence(
        pdu.rnti * 2**15 + pdu.data_scrambling_id, scrambled.numel(), grid.device
    ).reshape(-1)
    llr = (1 - 2 * gold.to(scrambled.dtype)) * scrambled
    bits = pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits
    decoded, dtx, crc = _decode(
        llr=llr,
        bits=bits,
        threshold=pdu.dtx_threshold,
        dtx_mode=algorithm.dtx_mode_format2,
        list_length=algorithm.list_length,
        prepared=prepared,
        defer_polar=defer_polar,
    )
    dtx = torch.where(zero_noise, torch.ones_like(dtx), dtx)
    decoded = torch.where(dtx.bool(), torch.full_like(decoded, 2), decoded)
    zero = grid.real.new_zeros(())
    timing = torch.where(dtx.bool(), zero, timing)
    empty_llr = grid.real.new_empty(0)
    return PucchDetection(
        pdu=pdu,
        sequence1=decoded,
        sequence2=torch.empty(0, dtype=torch.uint8, device=grid.device),
        dtx=dtx,
        crc_error1=crc,
        crc_error2=zero.to(torch.uint8),
        sinr_db=_clamp_measurement(snr),
        rsrp_db=_clamp_measurement(rsrp_db),
        rssi_db=_clamp_measurement(rssi_db),
        interference_db=_clamp_measurement(noise_db),
        timing_microseconds=timing,
        front_end_llrs=llr,
        segment1_llrs=empty_llr,
        segment2_llrs=empty_llr,
    )


def _f3(pdu, carrier, rx_tables, grid, slot, algorithm, prepared, defer_polar):
    sizes = derive_format3_sizes(
        sr_bits=pdu.sr_bits,
        harq_bits=pdu.harq_bits,
        csi1_bits=pdu.csi_part1_bits,
        csi2_bits=0,
        frequency_hopping=pdu.frequency_hopping,
        additional_dmrs=pdu.additional_dmrs,
        max_code_rate=pdu.max_code_rate,
        pi2_bpsk=pdu.pi2_bpsk,
        symbol_count=pdu.symbol_count,
        prb_size=pdu.prb_size,
    )
    received = _received(grid, pdu)
    n_rx = received.shape[2]
    width = sizes.subcarriers
    dmrs_symbols = _device_constant(
        ("f3-dmrs", tuple(sizes.dmrs_symbols)),
        tuple(sizes.dmrs_symbols),
        dtype=torch.int64,
        device=grid.device,
    )
    data_symbols = _device_constant(
        ("f3-data", tuple(sizes.data_symbols)),
        tuple(sizes.data_symbols),
        dtype=torch.int64,
        device=grid.device,
    )
    y_dmrs = received.index_select(1, dmrs_symbols)
    y_data = received.index_select(1, data_symbols)
    rssi_db = _db(
        torch.sum(torch.mean(torch.sum(torch.abs(y_dmrs) ** 2, dim=0), dim=0))
    )
    groups, sequences = _hopping(pdu, slot, grid.device)
    common = _common_cyclic_shifts(pdu, slot, grid.device)
    phase = (
        torch.arange(width, dtype=grid.real.dtype, device=grid.device)
        * 2
        * torch.pi
        / 12
    )
    x_dmrs = []
    for index, symbol in enumerate(sizes.dmrs_symbols):
        hop = (
            0
            if (
                (index == 0 and not pdu.additional_dmrs)
                or (index < 2 and pdu.additional_dmrs)
            )
            else 1
        )
        base = low_papr_sequence(
            width,
            groups[min(hop, len(groups) - 1)],
            sequences[min(hop, len(sequences) - 1)],
            device=grid.device,
            dtype=grid.dtype,
        )
        x_dmrs.append(base * torch.exp(1j * common[symbol] * phase))
    x = torch.stack(x_dmrs, dim=1)
    channel = y_dmrs * torch.conj(x)[:, :, None]
    channel = _filter_f3(channel, pdu.prb_size, rx_tables)
    rsrp = torch.mean(torch.abs(channel) ** 2)
    rsrp_db = _db(rsrp)
    residual = y_dmrs - x[:, :, None] * channel
    noise = torch.mean(torch.abs(residual) ** 2)
    noise_db = _db(noise) + 0.5
    snr = rsrp_db - noise_db
    correlation = torch.sum(torch.conj(channel[:-1]) * channel[1:]) / (
        n_rx * (width - 1) * len(sizes.dmrs_symbols)
    )
    timing = (
        -1e6 * torch.angle(correlation) / (2 * torch.pi * carrier.subcarrier_spacing_hz)
    )
    data_first = len(sizes.data_symbols) // 2
    first = (
        torch.mean(channel[:, :2], dim=1)
        if algorithm.tdi_mode_format3 == 1 and len(sizes.dmrs_symbols) == 4
        else channel[:, 0]
    )
    second = (
        first
        if len(sizes.dmrs_symbols) == 1
        else channel[:, 1]
        if len(sizes.dmrs_symbols) == 2
        else torch.mean(channel[:, 2:4], dim=1)
        if algorithm.tdi_mode_format3 == 1
        else channel[:, 2]
    )
    equalized = []
    for symbol in range(len(sizes.data_symbols)):
        estimate = first if symbol < data_first else second
        power = torch.sum(torch.abs(estimate) ** 2, dim=1)
        coefficient = (1 + noise) / (power + noise)
        equalized.append(
            coefficient * torch.sum(torch.conj(estimate) * y_data[:, symbol], dim=1)
        )
    values = torch.cat(
        [torch.fft.ifft(value) * math.sqrt(width) for value in equalized]
    )
    total = sum(sizes.encoded_lengths)
    scrambled = torch.empty(total, dtype=grid.real.dtype, device=grid.device)
    if pdu.pi2_bpsk:
        rotated = math.sqrt(2) * (1 - 1j) * values / noise
        scrambled[0::2] = rotated[0::2].real
        scrambled[1::2] = rotated[1::2].imag
    else:
        scaled = 2 * values / noise
        scrambled[0::2] = scaled.real
        scrambled[1::2] = scaled.imag
        zero_noise = noise == 0
        forced = torch.full_like(scrambled, float("nan"))
        forced[1::width] = 0
        scrambled = torch.where(zero_noise, forced, scrambled)
    gold = build_gold_sequence(
        pdu.rnti * 2**15 + pdu.data_scrambling_id, total, grid.device
    ).reshape(-1)
    llr = (1 - 2 * gold.to(scrambled.dtype)) * scrambled
    # Sequence 2 is absent in the migrated Level-1/performance catalog, so the multiplex mask is all sequence 1.
    decoded, dtx, crc = _decode(
        llr=llr,
        bits=sizes.payload_lengths[0],
        threshold=pdu.dtx_threshold,
        dtx_mode=True,
        list_length=algorithm.list_length,
        prepared=prepared,
        defer_polar=defer_polar,
    )
    dtx = torch.where(noise == 0, torch.ones_like(dtx), dtx)
    decoded = torch.where(dtx.bool(), torch.full_like(decoded, 2), decoded)
    zero = grid.real.new_zeros(())
    timing = torch.where(dtx.bool(), zero, timing)
    empty_llr = grid.real.new_empty(0)
    return PucchDetection(
        pdu=pdu,
        sequence1=decoded,
        sequence2=torch.empty(0, dtype=torch.uint8, device=grid.device),
        dtx=dtx,
        crc_error1=crc,
        crc_error2=zero.to(torch.uint8),
        sinr_db=_clamp_measurement(snr),
        rsrp_db=_clamp_measurement(rsrp_db),
        rssi_db=_clamp_measurement(rssi_db),
        interference_db=_clamp_measurement(noise_db),
        timing_microseconds=timing,
        front_end_llrs=llr,
        segment1_llrs=llr,
        segment2_llrs=empty_llr,
    )


def detect_pucch(
    pdu: PucchPduConfig,
    carrier: PucchCarrierConfig,
    tables: PucchTables,
    receiver_tables: PucchReceiverTables,
    grid: torch.Tensor,
    *,
    slot_index: int,
    algorithm: PucchAlgorithmConfig,
    prepared_polar: PreparedUciPolarDecoderState | None = None,
    prepared_f0: PreparedPucchF0Group | None = None,
    group_size: int = 1,
    group_members: tuple[PucchPduConfig, ...] = (),
    defer_polar: bool = False,
) -> PucchDetection:
    slot = int(slot_index) % carrier.slots_per_frame
    if pdu.format_type == 0:
        return _f0(
            pdu=pdu,
            carrier=carrier,
            tables=tables,
            grid=grid,
            slot=slot,
            group_members=group_members,
            prepared=prepared_f0,
        )
    if pdu.format_type == 1:
        return _f1(
            pdu=pdu,
            carrier=carrier,
            tables=tables,
            rx_tables=receiver_tables,
            grid=grid,
            slot=slot,
            group_size=group_size,
        )
    if pdu.format_type == 2:
        return _f2(
            pdu=pdu,
            carrier=carrier,
            rx_tables=receiver_tables,
            grid=grid,
            slot=slot,
            algorithm=algorithm,
            prepared=prepared_polar,
            defer_polar=defer_polar,
        )
    return _f3(
        pdu=pdu,
        carrier=carrier,
        rx_tables=receiver_tables,
        grid=grid,
        slot=slot,
        algorithm=algorithm,
        prepared=prepared_polar,
        defer_polar=defer_polar,
    )


__all__ = [
    "PreparedPucchF0Group",
    "PucchDetection",
    "detect_pucch",
    "detect_pucch_f1_batch",
    "prepare_pucch_f0_group",
]
