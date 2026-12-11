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

"""Torch/CUDA PUCCH transmitter for formats 0, 1, 2, and 3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

from aerial_lls.common.modulation import modulate
from aerial_lls.common.reference_signals import low_papr_sequence
from aerial_lls.common.scrambling import build_gold_sequence
from aerial_lls.fec.uci.polar import encode_uci_polar
from aerial_lls.pucch.tables import (
    PucchTables,
    base_sequence_table,
    cyclic_shift_table,
    occ_table,
)
from aerial_lls.runtime.device_constants import device_tuple

from ._mapping_resources import _PucchFormat1References, _PucchMappingTraces
from .coding import (
    derive_format3_sizes,
    encode_reed_muller,
    multiplex_format34,
)
from .config import PucchCarrierConfig, PucchPduConfig


@dataclass(frozen=True, slots=True)
class PucchPayload:
    sequence1: torch.Tensor
    sequence2: torch.Tensor


@dataclass(frozen=True, slots=True)
class PucchTransmitResult:
    pdu: PucchPduConfig
    grid: torch.Tensor
    payload: PucchPayload
    data_indices: torch.Tensor
    dmrs_indices: torch.Tensor

    @property
    def data_symbols(self) -> torch.Tensor:
        return (
            self.grid[self.data_indices[:, 0], self.data_indices[:, 1], 0]
            if self.data_indices.numel()
            else self.grid.new_empty(0)
        )

    @property
    def dmrs_symbols(self) -> torch.Tensor:
        return (
            self.grid[self.dmrs_indices[:, 0], self.dmrs_indices[:, 1], 0]
            if self.dmrs_indices.numel()
            else self.grid.new_empty(0)
        )


def payload_lengths(pdu: PucchPduConfig) -> tuple[int, int]:
    if pdu.format_type in (0, 1):
        return int(pdu.harq_bits), 0
    return (
        int(pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits),
        0,
    )


def _indices(rows: list[tuple[int, int]], device: torch.device) -> torch.Tensor:
    return _static_rows(tuple(rows), str(device))


def _static_rows(rows: tuple[tuple[int, int], ...], device: str) -> torch.Tensor:
    if not rows:
        return device_tuple((), torch.int64, device).reshape(0, 2)
    flattened = tuple(value for row in rows for value in row)
    return device_tuple(flattened, torch.int64, device).reshape(-1, 2)


def _static_indices(values: tuple[int, ...], device: str) -> torch.Tensor:
    return device_tuple(values, torch.int64, device)


@lru_cache(maxsize=128)
def _host_gold_bits(c_init: int, length: int) -> tuple[int, ...]:
    """Resolve static hopping bits once, before a CUDA graph capture."""

    values = build_gold_sequence(c_init, length, torch.device("cpu"))
    return tuple(int(value) for value in values.reshape(-1).tolist())


def _hopping(
    pdu: PucchPduConfig, slot: int, device: torch.device
) -> tuple[list[int], list[int]]:
    del device
    f_ss = pdu.hopping_id % 30
    if not pdu.group_hopping and not pdu.sequence_hopping:
        return [f_ss], [0]
    if pdu.group_hopping:
        gold = _host_gold_bits(pdu.hopping_id // 30, 16 * (slot + 1))
        first = sum(int(gold[16 * slot + bit]) << bit for bit in range(8)) % 30
        groups = [(first + f_ss) % 30]
        if pdu.frequency_hopping:
            second = sum(int(gold[16 * slot + 8 + bit]) << bit for bit in range(8)) % 30
            groups.append((second + f_ss) % 30)
        return groups, [0]
    gold = _host_gold_bits(
        2**5 * (pdu.hopping_id // 30) + pdu.hopping_id % 30,
        2 * slot + 2,
    )
    sequences = [int(gold[2 * slot])]
    if pdu.frequency_hopping:
        sequences.append(int(gold[2 * slot + 1]))
    return [f_ss], sequences


def _cs_for_payload(
    pdu: PucchPduConfig, payload: PucchPayload, slot: int, device: torch.device
) -> torch.Tensor:
    # Avoid adding mutable payload state to the immutable PDU.
    start, count = pdu.start_symbol, pdu.symbol_count
    needed = 14 * 8 * slot + 8 * (start + count - 1) + 8
    gold = build_gold_sequence(pdu.hopping_id, needed, device).reshape(-1)
    m_cs = torch.zeros((), dtype=torch.int64, device=device)
    if pdu.format_type == 0 and pdu.harq_bits:
        values = payload.sequence1[:2].to(torch.int64)
        if pdu.harq_bits == 1:
            if pdu.sr_flag and pdu.positive_sr:
                m_cs = 3 + values[0] * 6
            else:
                m_cs = values[0] * 6
        else:
            value = values[0] * 2 + values[1]
            lookup = (1, 4, 10, 7) if pdu.sr_flag and pdu.positive_sr else (0, 3, 9, 6)
            # Warm-up populates this device constant before graph capture;
            # replay therefore performs no pageable CPU-to-CUDA copy.
            m_cs = torch.gather(
                _static_indices(lookup, str(device)),
                0,
                value.reshape(1),
            ).squeeze(0)
    base_cs = 0 if pdu.format_type == 3 else pdu.initial_cyclic_shift
    begins = 14 * 8 * slot + 8 * (start + torch.arange(count, device=device))
    positions = begins[:, None] + torch.arange(8, device=device)
    weights = 1 << torch.arange(8, dtype=torch.int64, device=device)
    values = torch.sum(gold[positions].to(torch.int64) * weights, dim=1)
    return torch.remainder(values + base_cs + m_cs, 12)


def _map_pucch_format0_grid(
    pdu,
    base,
    groups,
    device,
    cs_table,
    shifts,
    grid,
    traces: _PucchMappingTraces,
) -> None:
    """Generate and map the format-0 PUCCH data and reference symbols."""
    sequence = base[:, groups[0]]
    for symbol in range(pdu.symbol_count):
        hop = 1 if pdu.frequency_hopping and symbol else 0
        if hop and pdu.group_hopping:
            sequence = base[:, groups[hop]]
        prb = pdu.bwp_start + (pdu.second_hop_prb if hop else pdu.prb_start)
        freq = torch.arange(12 * prb, 12 * (prb + 1), device=device)
        shifted = cs_table.index_select(1, shifts[symbol : symbol + 1]).squeeze(1)
        grid[freq, pdu.start_symbol + symbol, 0] += sequence * shifted
        if traces.enabled:
            traces.data_rows.extend(
                ((int(f), pdu.start_symbol + symbol) for f in freq.tolist())
            )


def _map_pucch_format1_grid(
    pdu,
    payload,
    dtype,
    device,
    grid,
    traces: _PucchMappingTraces,
    references: _PucchFormat1References,
) -> None:
    """Generate and map the format-1 PUCCH data and reference symbols."""
    symbol = _pucch_format1_data_symbol(
        pdu=pdu, dtype=dtype, device=device, payload=payload, grid=grid
    )
    n_data = pdu.symbol_count // 2
    n_dmrs = pdu.symbol_count - n_data
    first_symbols = pdu.symbol_count // 2 if pdu.frequency_hopping else pdu.symbol_count
    halves = (
        ((0, first_symbols), (first_symbols, pdu.symbol_count))
        if pdu.frequency_hopping
        else ((0, pdu.symbol_count),)
    )
    data_seen = dmrs_seen = 0
    for hop_index, (begin, end) in enumerate(halves):
        prb = pdu.bwp_start + (pdu.prb_start if hop_index == 0 else pdu.second_hop_prb)
        freq = torch.arange(12 * prb, 12 * (prb + 1), device=device)
        sequence = (
            references.base_sequences[
                :,
                references.hopping_groups[
                    min(hop_index, len(references.hopping_groups) - 1)
                ],
            ]
            if pdu.group_hopping
            else references.base_sequences[:, references.hopping_groups[0]]
        )
        data_in_half = sum(
            (1 for symbol_index in range(begin, end) if symbol_index % 2 == 1)
        )
        dmrs_in_half = end - begin - data_in_half
        data_occ = occ_table(
            data_in_half, pdu.time_domain_occ_index, device=str(device), dtype=dtype
        )
        dmrs_occ = occ_table(
            dmrs_in_half, pdu.time_domain_occ_index, device=str(device), dtype=dtype
        )
        local_data = local_dmrs = 0
        for symbol_index in range(begin, end):
            absolute = pdu.start_symbol + symbol_index
            reference = sequence * references.cyclic_shift_table.index_select(
                1, references.cyclic_shifts[symbol_index : symbol_index + 1]
            ).squeeze(1)
            if symbol_index % 2:
                grid[freq, absolute, 0] += symbol * data_occ[local_data] * reference
                _record_pucch_tensor_resource_rows(
                    rows=traces.data_rows,
                    frequencies=freq,
                    symbol=absolute,
                    enabled=traces.enabled,
                )
                local_data += 1
                data_seen += 1
            else:
                grid[freq, absolute, 0] += dmrs_occ[local_dmrs] * reference
                _record_pucch_tensor_resource_rows(
                    rows=traces.dmrs_rows,
                    frequencies=freq,
                    symbol=absolute,
                    enabled=traces.enabled,
                )
                local_dmrs += 1
                dmrs_seen += 1
    if data_seen != n_data or dmrs_seen != n_dmrs:
        raise RuntimeError("PUCCH format-1 resource count mismatch")


def _map_pucch_format2_grid(
    pdu,
    payload,
    device,
    dtype,
    slot,
    grid,
    traces: _PucchMappingTraces,
) -> None:
    """Generate and map the format-2 PUCCH data and reference symbols."""
    n_bits = pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits
    encoded_length = pdu.symbol_count * pdu.prb_size * 16
    encoded = (
        encode_reed_muller(payload.sequence1, encoded_length)
        if 3 <= n_bits <= 11
        else encode_uci_polar(payload.sequence1, encoded_length)
        .reshape(-1)
        .to(torch.uint8)
    )
    gold = build_gold_sequence(
        pdu.rnti * 2**15 + pdu.data_scrambling_id, encoded_length, device
    ).reshape(-1)
    values = (
        modulate(torch.bitwise_xor(encoded, gold), "QPSK", complex_dtype=dtype)
        .reshape(-1)
        .reshape(pdu.symbol_count, pdu.prb_size * 8)
    )
    for symbol in range(pdu.symbol_count):
        _map_pucch_format2_symbol(
            pdu=pdu,
            slot=slot,
            device=device,
            dtype=dtype,
            grid=grid,
            symbol=symbol,
            values=values,
            traces=traces,
        )


def _map_pucch_format3_grid(
    pdu,
    payload,
    device,
    dtype,
    grid,
    groups,
    sequences,
    shifts,
    traces: _PucchMappingTraces,
) -> None:
    """Generate and map the format-3 PUCCH data and reference symbols."""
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
    transformed = _encode_pucch_format3_payload(
        payload=payload, device=device, pdu=pdu, dtype=dtype, sizes=sizes
    )
    first_half = pdu.symbol_count // 2
    halves = (
        ((0, first_half), (first_half, pdu.symbol_count))
        if pdu.frequency_hopping
        else ((0, pdu.symbol_count),)
    )
    data_position = 0
    phase_index = (
        torch.arange(sizes.subcarriers, dtype=grid.real.dtype, device=device)
        * 2
        * torch.pi
        / 12
    )
    for hop_index, (begin, end) in enumerate(halves):
        prb = pdu.bwp_start + (pdu.prb_start if hop_index == 0 else pdu.second_hop_prb)
        freq = torch.arange(12 * prb, 12 * prb + sizes.subcarriers, device=device)
        group = groups[min(hop_index, len(groups) - 1)]
        sequence = sequences[min(hop_index, len(sequences) - 1)]
        low_papr = low_papr_sequence(
            sizes.subcarriers, group, sequence, device=device, dtype=dtype
        )
        data_position = _map_pucch_format3_data_symbols(
            pdu=pdu,
            grid=grid,
            sizes=sizes,
            begin=begin,
            end=end,
            freq=freq,
            transformed=transformed,
            data_position=data_position,
            traces=traces,
        )
        _map_pucch_format3_dmrs_symbols(
            pdu=pdu,
            grid=grid,
            shifts=shifts,
            sizes=sizes,
            begin=begin,
            end=end,
            freq=freq,
            low_papr=low_papr,
            phase_index=phase_index,
            traces=traces,
        )


def _pucch_format1_data_symbol(pdu, dtype, device, payload, grid):
    """Modulate format-1 HARQ bits or the positive SR-only symbol."""
    if pdu.harq_bits == 0:
        symbol = torch.ones((), dtype=dtype, device=device)
        symbol = symbol * (math.sqrt(0.5) * (1 + 1j))
    elif pdu.harq_bits == 1:
        bit = payload.sequence1[0].to(grid.real.dtype)
        symbol = torch.complex(1 - 2 * bit, 1 - 2 * bit).to(dtype) * math.sqrt(0.5)
    else:
        real = 1 - 2 * payload.sequence1[0].to(grid.real.dtype)
        imag = 1 - 2 * payload.sequence1[1].to(grid.real.dtype)
        symbol = torch.complex(real, imag).to(dtype) * math.sqrt(0.5)
    return symbol


def _map_pucch_format2_symbol(
    pdu,
    slot,
    device,
    dtype,
    grid,
    symbol,
    values,
    traces: _PucchMappingTraces,
) -> None:
    """Map the format-2 data subcarriers and symbol-specific DMRS sequence."""
    prb = pdu.bwp_start + (
        pdu.second_hop_prb if symbol and pdu.frequency_hopping else pdu.prb_start
    )
    absolute = pdu.start_symbol + symbol
    seed = (
        2**17 * (14 * slot + absolute + 1) * (2 * pdu.dmrs_scrambling_id + 1)
        + 2 * pdu.dmrs_scrambling_id
    ) % 2**31
    offset = 4 * prb
    dmrs_bits = build_gold_sequence(
        seed, pdu.prb_size * 8 + 2 * offset, device
    ).reshape(-1)[2 * offset :]
    dmrs = modulate(dmrs_bits, "QPSK", complex_dtype=dtype).reshape(-1)
    data_freq = []
    dmrs_freq = []
    for rb in range(pdu.prb_size):
        data_freq.extend((12 * (prb + rb) + i for i in (0, 2, 3, 5, 6, 8, 9, 11)))
        dmrs_freq.extend((12 * (prb + rb) + i for i in (1, 4, 7, 10)))
    data_index = _static_indices(tuple(data_freq), str(device))
    dmrs_index = _static_indices(tuple(dmrs_freq), str(device))
    grid[data_index, absolute, 0] += values[symbol]
    grid[dmrs_index, absolute, 0] += dmrs
    if traces.enabled:
        traces.data_rows.extend(((value, absolute) for value in data_freq))
        traces.dmrs_rows.extend(((value, absolute) for value in dmrs_freq))


def _encode_pucch_format3_payload(payload, device, pdu, dtype, sizes):
    """Encode, multiplex, scramble, modulate and transform the format-3 payload."""
    encoded = []
    for length, rate, source in zip(
        sizes.payload_lengths,
        sizes.encoded_lengths,
        (payload.sequence1, payload.sequence2),
        strict=True,
    ):
        if rate == 0:
            encoded.append(torch.empty(0, dtype=torch.uint8, device=device))
        elif length < 12:
            encoded.append(encode_reed_muller(source, rate))
        else:
            encoded.append(encode_uci_polar(source, rate).reshape(-1).to(torch.uint8))
    multiplexed = multiplex_format34(
        encoded[0],
        encoded[1],
        symbol_count=pdu.symbol_count,
        dmrs_count=len(sizes.dmrs_symbols),
        pi2_bpsk=pdu.pi2_bpsk,
        subcarriers=sizes.subcarriers,
        first_length=sizes.encoded_lengths[0],
        second_length=sizes.encoded_lengths[1],
    )
    gold = build_gold_sequence(
        pdu.rnti * 2**15 + pdu.data_scrambling_id, sum(sizes.encoded_lengths), device
    ).reshape(-1)
    scrambled = torch.bitwise_xor(multiplexed, gold)
    modulation = "pi/2-BPSK" if pdu.pi2_bpsk else "QPSK"
    qam = modulate(scrambled, modulation, complex_dtype=dtype).reshape(-1)
    transformed = torch.fft.fft(qam.reshape(-1, sizes.subcarriers), dim=1).reshape(
        -1
    ) / math.sqrt(sizes.subcarriers)
    return transformed


def _map_pucch_format3_data_symbols(
    pdu,
    grid,
    sizes,
    begin,
    end,
    freq,
    transformed,
    data_position,
    traces: _PucchMappingTraces,
):
    """Map the current hop data symbols while carrying the transformed-data offset."""
    for symbol in sizes.data_symbols:
        if begin <= symbol < end:
            absolute = pdu.start_symbol + symbol
            grid[freq, absolute, 0] += transformed[
                data_position * sizes.subcarriers : (data_position + 1)
                * sizes.subcarriers
            ]
            if traces.enabled:
                traces.data_rows.extend(((int(f), absolute) for f in freq.tolist()))
            data_position += 1
    return data_position


def _map_pucch_format3_dmrs_symbols(
    pdu,
    grid,
    shifts,
    sizes,
    begin,
    end,
    freq,
    low_papr,
    phase_index,
    traces: _PucchMappingTraces,
) -> None:
    """Map the current hop DMRS symbols with their cyclic shifts."""
    for symbol in sizes.dmrs_symbols:
        if begin <= symbol < end:
            absolute = pdu.start_symbol + symbol
            grid[freq, absolute, 0] += low_papr * torch.exp(
                1j * shifts[symbol] * phase_index
            )
            if traces.enabled:
                traces.dmrs_rows.extend(((int(f), absolute) for f in freq.tolist()))


def _record_pucch_tensor_resource_rows(rows, frequencies, symbol, enabled) -> None:
    """Record tensor resource coordinates only when observation is enabled."""
    if enabled:
        rows.extend(((int(f), symbol) for f in frequencies.tolist()))


def transmit_pucch(
    pdu: PucchPduConfig,
    carrier: PucchCarrierConfig,
    tables: PucchTables,
    payload: PucchPayload,
    *,
    slot_index: int,
    device: torch.device,
    dtype: torch.dtype,
    record_resource_elements: bool = True,
    output_grid: torch.Tensor | None = None,
) -> PucchTransmitResult:
    expected_shape = (carrier.subcarriers, 14, carrier.ue_antennas)
    if output_grid is None:
        grid = torch.zeros(expected_shape, dtype=dtype, device=device)
    else:
        if (
            output_grid.shape != expected_shape
            or output_grid.dtype != dtype
            or output_grid.device != device
        ):
            raise ValueError(
                "PUCCH output grid does not match the carrier execution: "
                f"shape={tuple(output_grid.shape)} expected={expected_shape}, "
                f"dtype={output_grid.dtype} expected_dtype={dtype}, "
                f"device={output_grid.device} expected_device={device}"
            )
        grid = output_grid
    if pdu.dtx:
        empty = torch.empty((0, 2), dtype=torch.int64, device=device)
        return PucchTransmitResult(
            pdu=pdu, grid=grid, payload=payload, data_indices=empty, dmrs_indices=empty
        )
    if (
        pdu.format_type in (0, 1)
        and pdu.harq_bits == 0
        and (not pdu.sr_flag or not pdu.positive_sr)
    ):
        empty = torch.empty((0, 2), dtype=torch.int64, device=device)
        return PucchTransmitResult(
            pdu=pdu, grid=grid, payload=payload, data_indices=empty, dmrs_indices=empty
        )

    slot = int(slot_index) % carrier.slots_per_frame
    groups: list[int] = []
    sequences: list[int] = []
    shifts = torch.empty(0, dtype=torch.int64, device=device)
    if pdu.format_type != 2:
        groups, sequences = _hopping(pdu, slot, device)
        shifts = _cs_for_payload(pdu=pdu, payload=payload, slot=slot, device=device)
    cs_table = cyclic_shift_table(device=device, dtype=dtype)
    base = base_sequence_table(device=str(device), dtype=dtype)
    data_rows: list[tuple[int, int]] = []
    dmrs_rows: list[tuple[int, int]] = []
    traces = _PucchMappingTraces(
        enabled=record_resource_elements,
        data_rows=data_rows,
        dmrs_rows=dmrs_rows,
    )

    if pdu.format_type == 0:
        _map_pucch_format0_grid(
            pdu=pdu,
            base=base,
            groups=groups,
            device=device,
            cs_table=cs_table,
            shifts=shifts,
            grid=grid,
            traces=traces,
        )

    elif pdu.format_type == 1:
        references = _PucchFormat1References(
            base_sequences=base,
            hopping_groups=groups,
            cyclic_shift_table=cs_table,
            cyclic_shifts=shifts,
        )
        _map_pucch_format1_grid(
            pdu=pdu,
            payload=payload,
            dtype=dtype,
            device=device,
            grid=grid,
            traces=traces,
            references=references,
        )

    elif pdu.format_type == 2:
        _map_pucch_format2_grid(
            pdu=pdu,
            payload=payload,
            device=device,
            dtype=dtype,
            slot=slot,
            grid=grid,
            traces=traces,
        )

    else:
        _map_pucch_format3_grid(
            pdu=pdu,
            payload=payload,
            device=device,
            dtype=dtype,
            grid=grid,
            groups=groups,
            sequences=sequences,
            shifts=shifts,
            traces=traces,
        )

    return PucchTransmitResult(
        pdu=pdu,
        grid=grid,
        payload=payload,
        data_indices=_indices(data_rows, device),
        dmrs_indices=_indices(dmrs_rows, device),
    )


__all__ = ["PucchPayload", "PucchTransmitResult", "payload_lengths", "transmit_pucch"]
