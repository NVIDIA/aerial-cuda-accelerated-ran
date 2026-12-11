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

"""GPU-native TS 38.211 SRS generation and sparse resource mapping."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from aerial_lls.common import build_gold_sequence
from aerial_lls.srs.tables import SRS_BANDWIDTH_TABLE, bandwidth_resource_blocks

from .config import SrsCarrierConfig, SrsPduConfig
from .receiver_tables import derive_srs_receiver_tables


@dataclass(frozen=True, slots=True)
class SrsTransmitResult:
    pdu: SrsPduConfig
    grid: torch.Tensor
    frequencies: tuple[torch.Tensor, ...]
    sequences: tuple[torch.Tensor, ...]


def _lls_sequence(length: int, group: int, sequence: int) -> NDArray[np.generic]:
    """Build the immutable LLS sparse-plan values at float64 parity."""
    table = derive_srs_receiver_tables()
    if length == 12:
        return np.exp(1j * np.pi * np.asarray(table.srsLowPaprTable0)[group] / 4)
    if length == 24:
        return np.exp(1j * np.pi * np.asarray(table.srsLowPaprTable1)[group] / 4)
    output = np.zeros((length,), dtype=np.complex128)
    if length == 30:
        for r_index in range(1, length + 1):
            output[r_index - 1] = np.exp(
                -1j * np.pi * (group + 1) * r_index * (r_index + 1) / 31
            )
        return output
    prime = int(np.asarray(table.srsPrimes)[np.asarray(table.srsPrimes) < length][-1])
    qbar = prime * (group + 1) / 31
    q = np.floor(qbar + 0.5) + sequence * ((-1) ** np.floor(2 * qbar))
    for r_index in range(1, length + 1):
        m = (r_index - 1) % prime
        output[r_index - 1] = np.exp(-1j * np.pi * q * m * (m + 1) / prime)
    return output


def _hopping_state(
    pdu: SrsPduConfig,
    carrier: SrsCarrierConfig,
    symbol_offset: int,
    length: int,
    slot_index: int,
    device: torch.device,
) -> tuple[int, int]:
    hopping = pdu.group_or_sequence_hopping
    if hopping == 0:
        return pdu.sequence_id % 30, 0
    gold = build_gold_sequence(
        pdu.sequence_id,
        10 * carrier.slots_per_frame * 14,
        device,
    ).reshape(-1)
    absolute_symbol = (
        (slot_index % carrier.slots_per_frame) * 14 + pdu.start_symbol + symbol_offset
    )
    if hopping == 1:
        bits = gold[8 * absolute_symbol : 8 * absolute_symbol + 8].to(torch.int64)
        weights = 1 << torch.arange(8, dtype=torch.int64, device=device)
        return (int(torch.sum(bits * weights).item()) + pdu.sequence_id) % 30, 0
    if hopping == 2:
        return pdu.sequence_id % 30, int(
            gold[absolute_symbol].item()
        ) if length >= 72 else 0
    raise ValueError("SRS group/sequence hopping must be 0, 1, or 2")


def _srs_frequency_hopping_occasion_index(
    pdu: SrsPduConfig, symbol_offset: int, carrier: SrsCarrierConfig, slot_index: int
) -> float:
    """Resolve the SRS hopping occasion counter and retain unscheduled-slot warnings."""
    if pdu.resource_type == 0:
        occasion_index = math.floor(symbol_offset / pdu.repetitions)
    else:
        absolute_slot = (
            carrier.slots_per_frame * carrier.sfn_start + slot_index - pdu.offset
        )
        if absolute_slot % pdu.periodicity:
            warnings.warn("not a scheduled SRS slot", RuntimeWarning)
            occasion_index = 0
        else:
            occasion_index = absolute_slot / pdu.periodicity * (
                pdu.symbols / pdu.repetitions
            ) + math.floor(symbol_offset / pdu.repetitions)
    return occasion_index


def _start_subcarrier(
    pdu: SrsPduConfig,
    *,
    symbol_offset: int,
    port: int,
    slot_index: int,
    carrier: SrsCarrierConfig,
) -> int:
    cs_max = 8 if pdu.comb_size == 2 else 12
    comb_offset = (
        (pdu.comb_offset + pdu.comb_size / 2) % pdu.comb_size
        if pdu.cyclic_shift >= cs_max / 2 and pdu.antenna_ports == 4 and port in (1, 3)
        else pdu.comb_offset
    )
    position = int(pdu.frequency_shift * 12 + comb_offset)
    table = SRS_BANDWIDTH_TABLE[pdu.configuration_index]
    for bandwidth in range(pdu.bandwidth_index + 1):
        count = table[2 * bandwidth + 1]
        m_srs = table[2 * bandwidth]
        if (
            pdu.frequency_hopping >= pdu.bandwidth_index
            or bandwidth <= pdu.frequency_hopping
        ):
            nb = math.floor(4 * pdu.frequency_position / m_srs) % count
        else:
            n_srs = _srs_frequency_hopping_occasion_index(
                pdu=pdu,
                symbol_offset=symbol_offset,
                carrier=carrier,
                slot_index=slot_index,
            )
            previous = math.prod(
                table[2 * value + 1]
                for value in range(pdu.frequency_hopping + 1, bandwidth)
            )
            total = previous * count
            if count % 2 == 0:
                hop = count / 2 * math.floor((n_srs % total) / previous) + math.floor(
                    (n_srs % total) / (2 * previous)
                )
            else:
                hop = math.floor(count / 2) * math.floor(n_srs / previous)
            nb = int(hop + math.floor(4 * pdu.frequency_position / m_srs)) % count
        length = m_srs * 12 // pdu.comb_size
        position += pdu.comb_size * length * nb
    return pdu.bwp_start * 12 + position


def transmit_srs(
    pdu: SrsPduConfig,
    carrier: SrsCarrierConfig,
    *,
    slot_index: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> SrsTransmitResult:
    """Generate one UE SRS grid entirely on the selected device."""

    target = torch.device(device)
    m_srs = bandwidth_resource_blocks(pdu.configuration_index, pdu.bandwidth_index)
    length = m_srs * 12 // pdu.comb_size
    cs_max = 8 if pdu.comb_size == 2 else 12
    grid = torch.zeros(
        (carrier.subcarriers, 14, carrier.ue_antennas),
        dtype=dtype,
        device=target,
    )
    frequency_sets: list[torch.Tensor] = []
    sequence_sets: list[torch.Tensor] = []
    for symbol_offset in range(pdu.symbols):
        group, sequence_index = _hopping_state(
            pdu=pdu,
            carrier=carrier,
            symbol_offset=symbol_offset,
            length=length,
            slot_index=slot_index,
            device=target,
        )
        base_values = _lls_sequence(length, group, sequence_index)
        for port in range(pdu.antenna_ports):
            alpha_index = (
                pdu.cyclic_shift + cs_max * port / pdu.antenna_ports
            ) % cs_max
            alpha = 2 * np.pi * alpha_index / cs_max
            values = torch.as_tensor(
                base_values * np.exp(1j * np.arange(length, dtype=np.float64) * alpha),
                dtype=dtype,
                device=target,
            )
            start = _start_subcarrier(
                pdu,
                symbol_offset=symbol_offset,
                port=port,
                slot_index=slot_index,
                carrier=carrier,
            )
            frequency = (
                start
                + torch.arange(length, device=target, dtype=torch.long) * pdu.comb_size
            )
            if int(frequency[-1].item()) >= carrier.subcarriers:
                raise ValueError("resolved SRS allocation exceeds the carrier grid")
            grid[frequency, pdu.start_symbol + symbol_offset, port] = values
            frequency_sets.append(frequency)
            sequence_sets.append(values)
    return SrsTransmitResult(
        pdu=pdu,
        grid=grid,
        frequencies=tuple(frequency_sets),
        sequences=tuple(sequence_sets),
    )


__all__ = ["SrsTransmitResult", "transmit_srs"]
