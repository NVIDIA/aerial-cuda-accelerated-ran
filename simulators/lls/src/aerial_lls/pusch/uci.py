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

"""GPU execution helpers for LLS UCI-on-PUSCH multiplexing."""

from __future__ import annotations

import math
from collections.abc import Callable as _Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from aerial_lls.common.scrambling import build_gold_sequence
from aerial_lls.runtime.device_constants import device_tuple

from .config import PuschCaseConfig

if TYPE_CHECKING:
    from aerial_lls.fec.uci.polar_decoder import PreparedUciPolarDecoderState


_RM_GENERATOR = (
    (1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1),
    (1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1),
    (1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1),
    (1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1),
    (1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1),
    (1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1),
    (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1),
    (1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1),
    (1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1),
    (1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1),
    (1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1),
    (1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1),
    (1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1),
    (1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1),
    (1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1),
    (1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1),
    (1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0),
    (1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0),
    (1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0),
    (1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0),
    (1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1),
    (1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1),
    (1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1),
    (1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1),
    (1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0),
    (1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1),
    (1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0),
    (1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0),
    (1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0),
    (1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0),
    (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
)


@dataclass(frozen=True, slots=True)
class PuschUciRoute:
    harq_rate_matched_bits: int
    harq_reserved_bits: int
    csi1_rate_matched_bits: int
    csi2_rate_matched_bits: int
    ulsch_rate_matched_bits: int
    gather_indices: torch.Tensor
    harq_indices: torch.Tensor
    csi1_indices: torch.Tensor
    csi2_indices: torch.Tensor
    csi2_puncture_indices: torch.Tensor
    ulsch_indices: torch.Tensor
    ulsch_puncture_indices: torch.Tensor
    sch_source_indices: torch.Tensor
    sch_destination_indices: torch.Tensor
    sch_length: int
    csi_only_sch_source_indices: torch.Tensor
    csi_only_sch_destination_indices: torch.Tensor
    csi_only_sch_length: int


def _beta_harq(index: int) -> float:
    return (
        1.0,
        2.0,
        2.5,
        3.125,
        4.0,
        5.0,
        6.25,
        8.0,
        10.0,
        12.625,
        15.875,
        20.0,
        31.0,
        50.0,
        80.0,
        126.0,
    )[int(index)]


def _beta_csi(index: int) -> float:
    return (
        1.125,
        1.25,
        1.375,
        1.625,
        1.75,
        2.0,
        2.25,
        2.5,
        2.875,
        3.125,
        3.5,
        4.0,
        5.0,
        6.25,
        8.0,
        10.0,
        12.625,
        15.875,
        20.0,
    )[int(index)]


def _uci_crc_length(bit_count: int) -> int:
    if bit_count <= 11:
        return 0
    if bit_count <= 19:
        return 6
    return 11


def effective_harq_ack_bit_length(config: PuschCaseConfig) -> int:
    """Return LLS's numerical ACK length for CSI-only PUSCH."""

    if (
        not (int(config.pdu_bitmap) & 1)
        and config.csi_part1_bit_length
        and not config.csi_part2_bit_length
        and config.harq_ack_bit_length <= 1
    ):
        return 2
    return int(config.harq_ack_bit_length)


def receiver_csi2_bit_length(
    config: PuschCaseConfig, decoded_csi1: torch.Tensor
) -> int:
    """Resolve legacy CSI-Part-2 size from the detected Part-1 rank bits."""

    configured = int(config.csi_part2_bit_length)
    if (
        not configured
        or config.forced_csi2_bit_length
        or config.csi2_fapi_v3_enabled
        or not (int(config.pdu_bitmap) & (1 << 5))
        or not config.csi_part1_bit_length
    ):
        return configured
    start = int(config.rank_bit_offset)
    width = int(config.rank_bit_size)
    bits = decoded_csi1.reshape(-1)[start : start + width]
    if bits.numel() != width:
        raise ValueError("decoded CSI-Part-1 payload does not contain rank bits")
    weights = 2 ** torch.arange(
        width - 1, -1, -1, dtype=torch.int64, device=bits.device
    )
    rank = int((bits.to(torch.int64) * weights).sum().item()) + 1
    if rank in (1, 2):
        return 5
    if rank in (3, 4):
        return 4
    raise ValueError("decoded CSI rank is outside the legacy 1..4 range")


def configured_receiver_csi2_bit_length(config: PuschCaseConfig) -> int:
    """Resolve the fixed CSI-Part-2 graph signature from configured rank."""

    configured = int(config.csi_part2_bit_length)
    if (
        not configured
        or config.forced_csi2_bit_length
        or config.csi2_fapi_v3_enabled
        or not (int(config.pdu_bitmap) & (1 << 5))
        or not config.csi_part1_bit_length
    ):
        return configured
    rank = int(config.csi_rank)
    if rank in (1, 2):
        return 5
    if rank in (3, 4):
        return 4
    raise ValueError("configured CSI rank is outside the legacy 1..4 range")


def _uci_resource_counts(
    config: PuschCaseConfig,
    data_present: int,
) -> tuple[int, int, int]:
    """Return UL-SCH, total UCI and post-DMRS UCI resource-element counts."""

    allocation = config.allocation
    n_sym = allocation.symbol_count
    n_prb = allocation.rb_size
    start_symbol = allocation.start_symbol_one_based
    local_dmrs = tuple(
        symbol - start_symbol + 1
        for symbol in config.dmrs.symbols
        if 1 <= symbol - start_symbol + 1 <= n_sym
    )
    local_data = tuple(
        symbol - start_symbol + 1
        for symbol in allocation.data_symbols
        if 1 <= symbol - start_symbol + 1 <= n_sym
    )
    re_per_symbol = n_prb * 12
    ulsch_re = n_sym * re_per_symbol
    for _symbol in local_dmrs:
        ulsch_re -= (
            re_per_symbol // 2
            if config.dmrs.cdm_groups_without_data == 1 and data_present
            else re_per_symbol
        )
    uci_re = (n_sym - len(local_dmrs)) * re_per_symbol
    first_after_dmrs = next(
        (symbol for symbol in local_data if not local_dmrs or symbol > local_dmrs[0]),
        None,
    )
    uci_re_from_l0 = (
        0
        if first_after_dmrs is None
        else sum(
            re_per_symbol
            for symbol in range(first_after_dmrs, n_sym + 1)
            if symbol not in local_dmrs
        )
    )
    return ulsch_re, uci_re, uci_re_from_l0


def calculate_uci_segment_lengths(
    config: PuschCaseConfig,
) -> tuple[int, int, int, int, int]:
    """Return LLS's ``G_harq/G_rvd/G_csi1/G_csi2/G_ulsch`` tuple."""

    n_harq = effective_harq_ack_bit_length(config)
    n_csi1 = int(config.csi_part1_bit_length)
    n_csi2 = int(config.csi_part2_bit_length)
    qm = config.coding.modulation_order
    layers = config.allocation.layers
    data_present = int(config.pdu_bitmap) & 1
    ulsch_re, uci_re, uci_re_from_l0 = _uci_resource_counts(config, data_present)
    coded_bits = config.coding.code_block_size * config.coding.code_blocks
    # TS 38.212 reserves the two-bit ACK region even when O_ACK is zero.
    # LLS exposes this as G_harq_rvd in every generated receiver TV.
    reserved_ack_bits = 2 if n_harq <= 2 else 0

    def first_term(bit_count: int, crc_length: int, beta: float) -> int:
        if data_present:
            numerator = (bit_count + crc_length) * beta * uci_re
            denominator = coded_bits
        else:
            numerator = (bit_count + crc_length) * beta
            denominator = (config.coding.target_code_rate / 1024) * qm
        return math.ceil(numerator / denominator)

    def rate_match_ack(bit_count: int) -> tuple[int, int]:
        first = first_term(
            bit_count,
            _uci_crc_length(bit_count),
            _beta_harq(int(config.beta_offset_harq_ack)),
        )
        alpha = (0.5, 0.65, 0.8, 1.0)[int(config.alpha_scaling)]
        second = math.ceil(alpha * uci_re_from_l0)
        q_prime = min(first, second)
        return q_prime, layers * q_prime * qm

    q_harq_reserved, harq_reserved = rate_match_ack(reserved_ack_bits)
    q_harq, harq = rate_match_ack(n_harq)
    alpha = (0.5, 0.65, 0.8, 1.0)[int(config.alpha_scaling)]
    q_csi1 = 0
    csi1 = 0
    if n_csi1:
        q_ack_csi1 = q_harq if n_harq > 2 else q_harq_reserved
        csi1_first = first_term(
            n_csi1,
            _uci_crc_length(n_csi1),
            _beta_csi(int(config.beta_offset_csi1)),
        )
        if data_present:
            q_csi1 = min(csi1_first, math.ceil(alpha * uci_re) - q_ack_csi1)
        elif n_csi2:
            q_csi1 = min(csi1_first, uci_re - q_ack_csi1)
        else:
            q_csi1 = uci_re - q_ack_csi1
        csi1 = layers * q_csi1 * qm
    if n_csi2:
        q_ack_csi2 = q_harq if n_harq > 2 else 0
        csi2_first = first_term(
            n_csi2,
            _uci_crc_length(n_csi2),
            _beta_csi(int(config.beta_offset_csi2)),
        )
        if data_present:
            q_csi2 = min(
                csi2_first,
                math.ceil(alpha * uci_re) - q_ack_csi2 - q_csi1,
            )
        else:
            q_csi2 = uci_re - q_ack_csi2 - q_csi1
        csi2 = layers * q_csi2 * qm
    else:
        csi2 = 0
    total_ulsch = ulsch_re * layers * qm
    if data_present:
        ulsch = total_ulsch - harq * (reserved_ack_bits == 0) - csi1 - csi2
    else:
        ulsch = 0
    return harq, harq_reserved, csi1, csi2, ulsch


def calculate_uci_lengths(config: PuschCaseConfig) -> tuple[int, int, int]:
    """Retain the original aerial_lls HARQ-focused public tuple contract."""

    harq, reserved, _csi1, _csi2, ulsch = calculate_uci_segment_lengths(config)
    return harq, reserved, ulsch


def uci_route_key(config: PuschCaseConfig) -> tuple[object, ...]:
    """Return the structural inputs that fully determine a UCI route."""

    allocation = config.allocation
    coding = config.coding
    dmrs = config.dmrs
    return (
        int(config.pdu_bitmap),
        int(config.harq_ack_bit_length),
        int(config.csi_part1_bit_length),
        int(config.csi_part2_bit_length),
        int(config.alpha_scaling),
        int(config.beta_offset_harq_ack),
        int(config.beta_offset_csi1),
        int(config.beta_offset_csi2),
        int(allocation.rb_size),
        int(allocation.symbol_count),
        int(allocation.layers),
        int(allocation.start_symbol_one_based),
        tuple(allocation.data_symbols),
        int(coding.modulation_order),
        float(coding.target_code_rate),
        int(coding.code_block_size),
        int(coding.code_blocks),
        int(coding.rate_matched_bits),
        tuple(dmrs.symbols),
        int(dmrs.cdm_groups_without_data),
        int(dmrs.mapping_type),
    )


@dataclass(frozen=True, slots=True, eq=False)
class _UciSchLayout:
    """Source coordinates and destination bounds for an SCH workspace."""

    data_present: bool
    local_dmrs: set[int]
    config: PuschCaseConfig
    sch_offsets: list[int]
    bits_per_re: int
    sch_length: int
    source_lookup: dict[tuple[int, int, int], int]
    source_cursor: int


@dataclass(frozen=True, slots=True, eq=False)
class _UciSchSymbolResources:
    """Ordered HARQ/CSI allocations and membership lookups for one symbol."""

    harq_values: list[int]
    harq_set: set[int]
    reserved_values: list[int]
    reserved_set: set[int]
    csi1_values: list[int]
    csi1_set: set[int]
    csi2_values: list[int] | None = None
    csi2_set: set[int] | None = None


def _select_uci_resource_elements(
    available: list[list[int]],
    start_at: int,
    count_bits: int,
    n_sym: int,
    bits_per_re: int,
    *,
    excluded: list[set[int]] | None = None,
) -> list[list[int]]:
    """Select evenly spaced UCI resource elements in symbol order."""
    selected = [[] for _ in range(n_sym)]
    remaining = count_bits
    for symbol in range(start_at, n_sym + 1):
        candidates = available[symbol - 1]
        if excluded is not None:
            candidates = [
                value for value in candidates if value not in excluded[symbol - 1]
            ]
        if not candidates or remaining <= 0:
            continue
        capacity = len(candidates) * bits_per_re
        if remaining >= capacity:
            stride = 1
            count = len(candidates)
        else:
            stride = capacity // remaining
            count = math.ceil(remaining / bits_per_re)
        selected[symbol - 1] = [candidates[index * stride] for index in range(count)]
        remaining -= count * bits_per_re
    if remaining > 0:
        raise AssertionError("UCI route could not assign the requested bits")
    return selected


def _assign_uci_route_labels(
    selected: list[list[int]],
    source: str,
    labels: list[list[list[int]]],
    counters: dict[str, int],
    bits_per_re: int,
) -> None:
    """Assign source-bit labels in symbol, frequency and layer/modulation-lane order."""
    for symbol, frequencies in enumerate(selected):
        for frequency in frequencies:
            for lane in range(bits_per_re):
                labels[symbol][frequency][lane] = counters[source]
                counters[source] += 1


def _write_uci_sch_frequency(
    assignments: dict[int, int],
    symbol: int,
    frequency: int,
    virtual: int,
    layout: _UciSchLayout,
) -> None:
    """Map one virtual SCH frequency to bounded destination lanes and source coordinates."""
    if (
        layout.data_present
        and symbol + 1 in layout.local_dmrs
        and (layout.config.dmrs.cdm_groups_without_data == 1)
    ):
        if frequency % 2 == 0:
            return
        virtual = (frequency - 1) // 2
    destination_base = layout.sch_offsets[symbol] + virtual * layout.bits_per_re
    for lane in range(layout.bits_per_re):
        destination = destination_base + lane
        if 0 <= destination < layout.sch_length:
            assignments[destination] = layout.source_lookup.get(
                (symbol, frequency, lane), layout.source_cursor
            )


def _uci_sch_harq_frequency(
    frequency: int, resources: _UciSchSymbolResources
) -> tuple[int, bool] | None:
    """Project reserved HARQ positions, returning None for a transmitted HARQ frequency."""
    virtual = frequency
    is_reserved = False
    if resources.harq_values:
        is_reserved = frequency in resources.reserved_set
        if is_reserved:
            if frequency in resources.harq_set:
                return None
        else:
            virtual -= sum((value < frequency for value in resources.reserved_values))
    return (virtual, is_reserved)


def _write_uci_sch_part0_frequencies(
    assignments: dict[int, int],
    symbol: int,
    n_re: int,
    resources: _UciSchSymbolResources,
    punctured_harq: bool,
    write_sch: _Callable[[dict[int, int], int, int, int], None],
) -> None:
    """Write one symbol through the legacy SCH part0 frequency rules."""
    for frequency in range(n_re):
        selection = _uci_sch_harq_frequency(frequency, resources)
        if selection is None:
            continue
        (virtual, is_reserved) = selection
        if resources.csi1_values and (not is_reserved):
            if frequency not in resources.csi1_set:
                csi1_before = sum(
                    (value < frequency for value in resources.csi1_values)
                )
                virtual = (
                    frequency - csi1_before if punctured_harq else virtual - csi1_before
                )
        elif punctured_harq:
            virtual = frequency
        write_sch(assignments, symbol, frequency, virtual)


def _build_uci_sch_part0_sources(
    n_sym: int,
    n_re: int,
    harq_selected: list[list[int]],
    reserved: list[list[int]],
    punctured_harq: bool,
    csi1_selected: list[list[int]],
    write_sch: _Callable[[dict[int, int], int, int, int], None],
) -> dict[int, int]:
    """Build ordered source assignments for the legacy SCH part0 workspace."""
    assignments: dict[int, int] = {}
    for symbol in range(n_sym):
        harq_values = harq_selected[symbol]
        harq_set = set(harq_values)
        reserved_values = reserved[symbol] if punctured_harq else harq_values
        reserved_set = set(reserved_values)
        csi1_values = csi1_selected[symbol]
        csi1_set = set(csi1_values)
        resources = _UciSchSymbolResources(
            harq_values=harq_values,
            harq_set=harq_set,
            reserved_values=reserved_values,
            reserved_set=reserved_set,
            csi1_values=csi1_values,
            csi1_set=csi1_set,
        )
        _write_uci_sch_part0_frequencies(
            assignments=assignments,
            symbol=symbol,
            n_re=n_re,
            resources=resources,
            punctured_harq=punctured_harq,
            write_sch=write_sch,
        )
    return assignments


def _uci_sch_csi2_frequency(
    frequency: int, virtual: int, resources: _UciSchSymbolResources
) -> int | None:
    """Skip CSI-Part-2 frequencies and subtract preceding CSI-Part-2 allocations."""
    if resources.csi2_values:
        if frequency in resources.csi2_set:
            return None
        virtual -= sum((value < frequency for value in resources.csi2_values))
    return virtual


def _write_uci_sch_part2_frequencies(
    assignments: dict[int, int],
    symbol: int,
    n_re: int,
    resources: _UciSchSymbolResources,
    punctured_harq: bool,
    write_sch: _Callable[[dict[int, int], int, int, int], None],
) -> None:
    """Write one symbol through the legacy SCH part2 frequency rules."""
    for frequency in range(n_re):
        selection = _uci_sch_harq_frequency(frequency, resources)
        if selection is None:
            continue
        (virtual, is_reserved) = selection
        if resources.csi1_values and (not is_reserved):
            if frequency in resources.csi1_set:
                continue
            csi1_before = sum((value < frequency for value in resources.csi1_values))
            virtual = (
                frequency - csi1_before if punctured_harq else virtual - csi1_before
            )
        elif punctured_harq:
            virtual = frequency
        virtual = _uci_sch_csi2_frequency(frequency, virtual, resources)
        if virtual is None:
            continue
        write_sch(assignments, symbol, frequency, virtual)


def _build_uci_sch_part2_sources(
    n_sym: int,
    n_re: int,
    harq_selected: list[list[int]],
    reserved: list[list[int]],
    punctured_harq: bool,
    csi1_selected: list[list[int]],
    csi2_selected: list[list[int]],
    write_sch: _Callable[[dict[int, int], int, int, int], None],
) -> dict[int, int]:
    """Build ordered source assignments for the legacy SCH part2 workspace."""
    assignments: dict[int, int] = {}
    for symbol in range(n_sym):
        harq_values = harq_selected[symbol]
        harq_set = set(harq_values)
        reserved_values = reserved[symbol] if punctured_harq else harq_values
        reserved_set = set(reserved_values)
        csi1_values = csi1_selected[symbol]
        csi1_set = set(csi1_values)
        csi2_values = csi2_selected[symbol]
        csi2_set = set(csi2_values)
        resources = _UciSchSymbolResources(
            harq_values=harq_values,
            harq_set=harq_set,
            reserved_values=reserved_values,
            reserved_set=reserved_set,
            csi1_values=csi1_values,
            csi1_set=csi1_set,
            csi2_values=csi2_values,
            csi2_set=csi2_set,
        )
        _write_uci_sch_part2_frequencies(
            assignments=assignments,
            symbol=symbol,
            n_re=n_re,
            resources=resources,
            punctured_harq=punctured_harq,
            write_sch=write_sch,
        )
    return assignments


def _uci_resource_element_grids(
    config: PuschCaseConfig,
    n_sym: int,
    n_re: int,
    local_dmrs: set[int],
    bits_per_re: int,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[list[int]]]]:
    """Initialize transmit/receive resource availability and source-bit label grids."""
    original = [
        list(range(n_re))
        if symbol not in local_dmrs
        else (
            list(range(n_re // 2)) if config.dmrs.cdm_groups_without_data == 1 else []
        )
        for symbol in range(1, n_sym + 1)
    ]
    uci_available = [
        list(range(n_re)) if symbol not in local_dmrs else []
        for symbol in range(1, n_sym + 1)
    ]
    ulsch_available = [values.copy() for values in original]
    labels = [[[0] * bits_per_re for _ in range(n_re)] for _ in range(n_sym)]
    return original, uci_available, ulsch_available, labels


def _remove_uci_allocated_resources(
    selected: list[list[int]],
    uci_available: list[list[int]],
    ulsch_available: list[list[int]],
) -> None:
    """Remove each allocated resource element from both UCI and UL-SCH availability."""
    for symbol, used in enumerate(selected):
        used_set = set(used)
        uci_available[symbol] = [v for v in uci_available[symbol] if v not in used_set]
        ulsch_available[symbol] = [
            v for v in ulsch_available[symbol] if v not in used_set
        ]


def _flatten_uci_route_labels(
    original: list[list[int]],
    labels: list[list[list[int]]],
    n_sym: int,
) -> list[int]:
    """Flatten labels in original symbol/frequency order, retaining zero lanes."""
    route: list[int] = []
    for symbol_index in range(n_sym):
        for frequency in original[symbol_index]:
            route.extend(labels[symbol_index][frequency])
    return route


def _validate_uci_route_allocations(
    route: list[int],
    config: PuschCaseConfig,
    counters: dict[str, int],
    offsets: dict[str, int],
    harq_bits: int,
    csi1_bits: int,
    csi2_bits: int,
    ulsch_bits: int,
) -> None:
    """Validate total codeword coverage and every source allocation count."""
    if len(route) != config.coding.rate_matched_bits:
        raise AssertionError("UCI route does not cover the PUSCH codeword")
    if counters["harq"] - offsets["harq"] != harq_bits:
        raise AssertionError("UCI route HARQ allocation is inconsistent")
    if counters["csi1"] - offsets["csi1"] != csi1_bits:
        raise AssertionError("UCI route CSI-Part-1 allocation is inconsistent")
    if counters["csi2"] - offsets["csi2"] != csi2_bits:
        raise AssertionError("UCI route CSI-Part-2 allocation is inconsistent")
    if counters["ulsch"] - offsets["ulsch"] != ulsch_bits:
        raise AssertionError("UCI route UL-SCH allocation is inconsistent")


def _expand_uci_receive_routes(
    config: PuschCaseConfig,
    local_dmrs: set[int],
    data_present: bool,
    n_re: int,
    original: list[list[int]],
    route: list[int],
    pre_harq_route: list[int],
    n_sym: int,
    bits_per_re: int,
) -> tuple[list[list[int]], list[int], list[int]]:
    """Expand compact one-CDM receive coordinates and preserve pre-HARQ labels."""
    rx_original = [
        list(range(n_re))
        if (
            symbol + 1 in local_dmrs
            and config.dmrs.cdm_groups_without_data == 1
            and not data_present
        )
        else values
        for symbol, values in enumerate(original)
    ]
    rx_route: list[int] = []
    pre_harq_rx_route: list[int] = []
    route_cursor = 0
    for symbol_index in range(n_sym):
        width = bits_per_re
        if (
            symbol_index + 1 in local_dmrs
            and config.dmrs.cdm_groups_without_data == 1
            and not data_present
        ):
            symbol_route = route[
                route_cursor : route_cursor + len(original[symbol_index]) * width
            ]
            symbol_pre_route = pre_harq_route[
                route_cursor : route_cursor + len(original[symbol_index]) * width
            ]
            _append_uci_expanded_dmrs_symbol(
                rx_original=rx_original,
                symbol_index=symbol_index,
                data_present=data_present,
                width=width,
                symbol_route=symbol_route,
                symbol_pre_route=symbol_pre_route,
                rx_route=rx_route,
                pre_harq_rx_route=pre_harq_rx_route,
            )
            route_cursor += len(original[symbol_index]) * width
        else:
            for _frequency in original[symbol_index]:
                rx_route.extend(route[route_cursor : route_cursor + width])
                pre_harq_rx_route.extend(
                    pre_harq_route[route_cursor : route_cursor + width]
                )
                route_cursor += width
    return rx_original, rx_route, pre_harq_rx_route


def _uci_reserved_receive_positions(
    n_sym: int,
    reserved_sets: list[set[int]],
    rx_original: list[list[int]],
    bits_per_re: int,
    offsets: dict[str, int],
    pre_harq_rx_route: list[int],
    harq_bits: int,
    rx_route: list[int],
) -> tuple[list[int], list[int]]:
    """Locate reserved ACK lanes and punctured UL-SCH source positions."""
    punctured_positions: list[int] = []
    reserved_positions: list[int] = []
    output_index = 0
    for symbol_index in range(n_sym):
        reserved_set = reserved_sets[symbol_index]
        for frequency in rx_original[symbol_index]:
            for _lane in range(bits_per_re):
                if frequency in reserved_set:
                    reserved_positions.append(output_index)
                if (
                    frequency in reserved_set
                    and offsets["ulsch"] <= pre_harq_rx_route[output_index]
                    and (
                        not harq_bits
                        or (
                            offsets["harq"] <= rx_route[output_index]
                            and rx_route[output_index] < offsets["csi1"]
                        )
                    )
                ):
                    punctured_positions.append(output_index)
                output_index += 1
    return punctured_positions, reserved_positions


def _uci_ulsch_puncture_indices(
    punctured_positions: list[int],
    ulsch_positions: torch.Tensor,
    device: torch.device,
    data_present: bool,
    config: PuschCaseConfig,
    csi2_bits: int,
    bits_per_re: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map UL-SCH punctures and retain the mapping-type-B zero-ACK first-RE rule."""
    if punctured_positions:
        punctured_tensor = torch.tensor(
            punctured_positions, dtype=torch.int64, device=device
        )
        ulsch_puncture = torch.nonzero(
            torch.isin(ulsch_positions, punctured_tensor), as_tuple=False
        ).reshape(-1)
    else:
        ulsch_puncture = torch.empty(0, dtype=torch.int64, device=device)
    if (
        data_present
        and config.dmrs.mapping_type == 1
        and not effective_harq_ack_bit_length(config)
        and not csi2_bits
        and ulsch_positions.numel() >= bits_per_re
        and ulsch_puncture.numel() >= bits_per_re
    ):
        # With mapping type B and O_ACK=0, LLS's CSI1 assignment at the
        # first reserved RE falls through into the SCH workspace.  The rest
        # of the reserved ACK grid remains punctured.
        ulsch_positions = ulsch_positions.clone()
        ulsch_positions[:bits_per_re] += bits_per_re
        ulsch_puncture = ulsch_puncture[bits_per_re:]
    return ulsch_positions, ulsch_puncture


def _uci_csi2_puncture_indices(
    punctured_harq: bool,
    reserved_positions: list[int],
    csi2_positions: torch.Tensor,
    harq_bits: int,
    config: PuschCaseConfig,
    positions: torch.Tensor,
    rx_route_tensor: torch.Tensor,
    offsets: dict[str, int],
    device: torch.device,
) -> torch.Tensor:
    """Map CSI-Part-2 punctures from transmitted HARQ or the reserved ACK region."""
    if punctured_harq and reserved_positions and csi2_positions.numel():
        if harq_bits and config.dmrs.mapping_type == 0:
            blocked_tensor = positions[
                (rx_route_tensor >= offsets["harq"])
                & (rx_route_tensor < offsets["csi1"])
            ]
        else:
            blocked_tensor = torch.tensor(
                reserved_positions, dtype=torch.int64, device=device
            )
        csi2_puncture = torch.nonzero(
            torch.isin(csi2_positions, blocked_tensor), as_tuple=False
        ).reshape(-1)
    else:
        csi2_puncture = torch.empty(0, dtype=torch.int64, device=device)
    return csi2_puncture


def _uci_sch_source_coordinates(
    n_sym: int,
    rx_original: list[list[int]],
    bits_per_re: int,
) -> tuple[dict[tuple[int, int, int], int], int]:
    """Index receive symbol/frequency/lane coordinates for the SCH workspace."""
    source_lookup: dict[tuple[int, int, int], int] = {}
    source_cursor = 0
    for symbol in range(n_sym):
        for frequency in rx_original[symbol]:
            for lane in range(bits_per_re):
                source_lookup[(symbol, frequency, lane)] = source_cursor
                source_cursor += 1
    return source_lookup, source_cursor


def _uci_sch_symbol_offsets(
    ulsch_available: list[list[int]],
    data_present: bool,
    bits_per_re: int,
    ulsch_bits: int,
) -> list[int]:
    """Compute SCH destination offsets and check the data-bearing workspace length."""
    sch_offsets: list[int] = []
    sch_cursor = 0
    for values in ulsch_available:
        sch_offsets.append(sch_cursor)
        if data_present:
            sch_cursor += len(values) * bits_per_re
    if data_present and sch_cursor != ulsch_bits:
        raise AssertionError("SCH route length is inconsistent")
    return sch_offsets


def _append_uci_expanded_dmrs_symbol(
    rx_original: list[list[int]],
    symbol_index: int,
    data_present: bool,
    width: int,
    symbol_route: list[int],
    symbol_pre_route: list[int],
    rx_route: list[int],
    pre_harq_rx_route: list[int],
) -> None:
    """Append expanded DMRS lanes to the received and pre-HARQ label sequences."""
    for frequency in rx_original[symbol_index]:
        if data_present and frequency % 2 == 1:
            start_lane = (frequency // 2) * width
            rx_route.extend(symbol_route[start_lane : start_lane + width])
            pre_harq_rx_route.extend(symbol_pre_route[start_lane : start_lane + width])
        else:
            rx_route.extend([0] * width)
            pre_harq_rx_route.extend([0] * width)


def _uci_local_symbol_positions(
    config: PuschCaseConfig,
) -> tuple[set[int], int, int]:
    """Translate DMRS/data symbols to allocation-local positions and first UCI starts."""
    start = config.allocation.start_symbol_one_based
    local_dmrs = {symbol - start + 1 for symbol in config.dmrs.symbols}
    local_data = tuple(symbol - start + 1 for symbol in config.allocation.data_symbols)
    first_csi_symbol = local_data[0]
    first_uci_symbol = next(
        (symbol for symbol in local_data if not local_dmrs or symbol > min(local_dmrs)),
        first_csi_symbol,
    )
    return local_dmrs, first_csi_symbol, first_uci_symbol


def prepare_uci_route(
    config: PuschCaseConfig, *, device: torch.device
) -> PuschUciRoute | None:
    """Prepare LLS's semantic UCI/UL-SCH route outside the live GPU path."""

    if not (
        config.harq_ack_bit_length
        or config.csi_part1_bit_length
        or config.csi_part2_bit_length
    ):
        return None
    harq_bits, reserved_bits, csi1_bits, csi2_bits, ulsch_bits = (
        calculate_uci_segment_lengths(config)
    )
    n_sym = config.allocation.symbol_count
    n_re = config.allocation.rb_size * 12
    bits_per_re = config.allocation.layers * config.coding.modulation_order
    data_present = bool(int(config.pdu_bitmap) & 1)
    local_dmrs, first_csi_symbol, first_uci_symbol = _uci_local_symbol_positions(config)
    original, uci_available, ulsch_available, labels = _uci_resource_element_grids(
        config=config,
        n_sym=n_sym,
        n_re=n_re,
        local_dmrs=local_dmrs,
        bits_per_re=bits_per_re,
    )

    def select(
        available: list[list[int]],
        start_at: int,
        count_bits: int,
        *,
        excluded: list[set[int]] | None = None,
    ) -> list[list[int]]:
        return _select_uci_resource_elements(
            available=available,
            start_at=start_at,
            count_bits=count_bits,
            n_sym=n_sym,
            bits_per_re=bits_per_re,
            excluded=excluded,
        )

    reserved = select(ulsch_available, first_uci_symbol, reserved_bits)
    reserved_sets = [set(values) for values in reserved]
    punctured_harq = effective_harq_ack_bit_length(config) <= 2

    if punctured_harq:
        harq_selected = [[] for _ in range(n_sym)]
    else:
        harq_selected = select(uci_available, first_uci_symbol, harq_bits)
        _remove_uci_allocated_resources(harq_selected, uci_available, ulsch_available)

    csi1_selected = select(
        uci_available, first_csi_symbol, csi1_bits, excluded=reserved_sets
    )
    _remove_uci_allocated_resources(csi1_selected, uci_available, ulsch_available)

    csi2_selected = select(uci_available, first_csi_symbol, csi2_bits)
    _remove_uci_allocated_resources(csi2_selected, uci_available, ulsch_available)

    offsets = {
        "harq": 1,
        "csi1": 1 + harq_bits,
        "csi2": 1 + harq_bits + csi1_bits,
        "ulsch": 1 + harq_bits + csi1_bits + csi2_bits,
    }
    counters = dict(offsets)

    def assign(selected: list[list[int]], source: str) -> None:
        _assign_uci_route_labels(
            selected=selected,
            source=source,
            labels=labels,
            counters=counters,
            bits_per_re=bits_per_re,
        )

    assign(csi1_selected, "csi1")
    assign(csi2_selected, "csi2")
    if ulsch_bits:
        assign(ulsch_available, "ulsch")
    # For one/two-bit HARQ, LLS punctures the reserved ACK positions in the
    # transmitted UL-SCH sequence.  The receive demux nevertheless restores
    # the full G_ULSCH vector and writes zero LLRs at those positions before
    # LDPC derate matching.  Preserve the UL-SCH route before HARQ overwrites
    # the shared resource elements so RX can reconstruct that full vector.
    pre_harq_route = _flatten_uci_route_labels(original, labels, n_sym)
    if punctured_harq and harq_bits:
        harq_selected = select(reserved, first_uci_symbol, harq_bits)
    assign(harq_selected, "harq")
    route = _flatten_uci_route_labels(original, labels, n_sym)
    _validate_uci_route_allocations(
        route=route,
        config=config,
        counters=counters,
        offsets=offsets,
        harq_bits=harq_bits,
        csi1_bits=csi1_bits,
        csi2_bits=csi2_bits,
        ulsch_bits=ulsch_bits,
    )
    route_tensor = torch.tensor(route, dtype=torch.int64, device=device)
    rx_original, rx_route, pre_harq_rx_route = _expand_uci_receive_routes(
        config=config,
        local_dmrs=local_dmrs,
        data_present=data_present,
        n_re=n_re,
        original=original,
        route=route,
        pre_harq_route=pre_harq_route,
        n_sym=n_sym,
        bits_per_re=bits_per_re,
    )
    rx_route_tensor = torch.tensor(rx_route, dtype=torch.int64, device=device)
    positions = torch.arange(len(rx_route), dtype=torch.int64, device=device)
    punctured_positions, reserved_positions = _uci_reserved_receive_positions(
        n_sym=n_sym,
        reserved_sets=reserved_sets,
        rx_original=rx_original,
        bits_per_re=bits_per_re,
        offsets=offsets,
        pre_harq_rx_route=pre_harq_rx_route,
        harq_bits=harq_bits,
        rx_route=rx_route,
    )
    pre_harq_route_tensor = torch.tensor(
        pre_harq_rx_route, dtype=torch.int64, device=device
    )
    ulsch_positions = positions[pre_harq_route_tensor >= offsets["ulsch"]]
    # CSI-Part-2 is allocated after CSI-Part-1 on the puncture-time grid.
    # For O_ACK <= 2 its allocation can overlap the reserved ACK region.
    # LLS retains those entries in the G_csi2 receive buffer and writes
    # zeros wherever the actual HARQ payload later overwrites them.  Use the
    # pre-HARQ labels here so those output positions are not dropped.
    csi2_route_tensor = pre_harq_route_tensor if punctured_harq else rx_route_tensor
    csi2_positions = positions[
        (csi2_route_tensor >= offsets["csi2"]) & (csi2_route_tensor < offsets["ulsch"])
    ]
    ulsch_positions, ulsch_puncture = _uci_ulsch_puncture_indices(
        punctured_positions=punctured_positions,
        ulsch_positions=ulsch_positions,
        device=device,
        data_present=data_present,
        config=config,
        csi2_bits=csi2_bits,
        bits_per_re=bits_per_re,
    )
    csi2_puncture = _uci_csi2_puncture_indices(
        punctured_harq=punctured_harq,
        reserved_positions=reserved_positions,
        csi2_positions=csi2_positions,
        harq_bits=harq_bits,
        config=config,
        positions=positions,
        rx_route_tensor=rx_route_tensor,
        offsets=offsets,
        device=device,
    )

    sch_sources = torch.empty(0, dtype=torch.int64, device=device)
    sch_destinations = torch.empty(0, dtype=torch.int64, device=device)
    sch_length = -1
    # A one-CDM data-bearing receiver uses LLS's compact half-DMRS input
    # layout.  Data-bearing CSI routes without HARQ also retain the direct
    # ordered gather used by LLS's zero-ACK descriptor.  Every other layout
    # can use the literal two-pass part0/part2 SCH workspace route below.
    legacy_data_route = data_present and (
        config.dmrs.cdm_groups_without_data == 1
        or effective_harq_ack_bit_length(config) == 0
    )
    if not legacy_data_route:
        sch_length = ulsch_bits if data_present else n_re * bits_per_re
        source_lookup, source_cursor = _uci_sch_source_coordinates(
            n_sym, rx_original, bits_per_re
        )
        sch_offsets = _uci_sch_symbol_offsets(
            ulsch_available=ulsch_available,
            data_present=data_present,
            bits_per_re=bits_per_re,
            ulsch_bits=ulsch_bits,
        )

        sch_layout = _UciSchLayout(
            data_present=data_present,
            local_dmrs=local_dmrs,
            config=config,
            sch_offsets=sch_offsets,
            bits_per_re=bits_per_re,
            sch_length=sch_length,
            source_lookup=source_lookup,
            source_cursor=source_cursor,
        )

        def write_sch(
            assignments: dict[int, int],
            symbol: int,
            frequency: int,
            virtual: int,
        ) -> None:
            _write_uci_sch_frequency(
                assignments=assignments,
                symbol=symbol,
                frequency=frequency,
                virtual=virtual,
                layout=sch_layout,
            )

        def part0_route() -> dict[int, int]:
            return _build_uci_sch_part0_sources(
                n_sym=n_sym,
                n_re=n_re,
                harq_selected=harq_selected,
                reserved=reserved,
                punctured_harq=punctured_harq,
                csi1_selected=csi1_selected,
                write_sch=write_sch,
            )

        def part2_route() -> dict[int, int]:
            # LLS's tensor part2 helper creates a fresh zero-filled SCH
            # workspace; it does not inherit the part0 buffer.
            return _build_uci_sch_part2_sources(
                n_sym=n_sym,
                n_re=n_re,
                harq_selected=harq_selected,
                reserved=reserved,
                punctured_harq=punctured_harq,
                csi1_selected=csi1_selected,
                csi2_selected=csi2_selected,
                write_sch=write_sch,
            )

        final_sources = part2_route() if csi2_bits else part0_route()
        if final_sources:
            sch_destinations = torch.tensor(
                tuple(final_sources), dtype=torch.int64, device=device
            )
            sch_sources = torch.tensor(
                tuple(final_sources.values()), dtype=torch.int64, device=device
            )
    return PuschUciRoute(
        harq_rate_matched_bits=harq_bits,
        harq_reserved_bits=reserved_bits,
        csi1_rate_matched_bits=csi1_bits,
        csi2_rate_matched_bits=csi2_bits,
        ulsch_rate_matched_bits=ulsch_bits,
        gather_indices=route_tensor,
        harq_indices=positions[
            (rx_route_tensor >= offsets["harq"]) & (rx_route_tensor < offsets["csi1"])
        ],
        csi1_indices=positions[
            (rx_route_tensor >= offsets["csi1"]) & (rx_route_tensor < offsets["csi2"])
        ],
        csi2_indices=csi2_positions,
        csi2_puncture_indices=csi2_puncture,
        ulsch_indices=ulsch_positions,
        ulsch_puncture_indices=ulsch_puncture,
        sch_source_indices=sch_sources,
        sch_destination_indices=sch_destinations,
        sch_length=sch_length,
        csi_only_sch_source_indices=(
            sch_sources
            if not data_present
            else torch.empty(0, dtype=torch.int64, device=device)
        ),
        csi_only_sch_destination_indices=(
            sch_destinations
            if not data_present
            else torch.empty(0, dtype=torch.int64, device=device)
        ),
        csi_only_sch_length=(sch_length if not data_present else 0),
    )


def encode_harq_rm(payload: torch.Tensor, output_length: int) -> torch.Tensor:
    bits = torch.as_tensor(payload, dtype=torch.int16).reshape(-1)
    if not 3 <= bits.numel() <= 11:
        raise NotImplementedError("the migrated RM slice supports 3..11 HARQ bits")
    generator = device_tuple(
        tuple(value for row in _RM_GENERATOR for value in row),
        torch.int32,
        str(bits.device),
    ).reshape(32, 11)[:, : bits.numel()]
    base = torch.remainder(
        (generator * bits.to(torch.int32).reshape(1, -1)).sum(dim=1), 2
    ).to(torch.int16)
    return base[
        torch.arange(output_length, dtype=torch.int64, device=bits.device) % 32
    ].reshape(-1, 1)


def decode_harq_rm(llrs: torch.Tensor, payload_length: int) -> torch.Tensor:
    values = torch.as_tensor(llrs).reshape(1, -1)
    return _decode_harq_rm_batch_with_confidence(values, payload_length)[0][0]


def decode_harq_rm_batch(llrs: torch.Tensor, payload_length: int) -> torch.Tensor:
    """Decode equal-sized independent RM UCI segments in one GPU batch."""

    return _decode_harq_rm_batch_with_confidence(llrs, payload_length)[0]


def _decode_harq_rm_batch_with_confidence(
    llrs: torch.Tensor, payload_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FecRmObj's winning codeword and normalized correlation power."""

    values = torch.as_tensor(llrs)
    if values.ndim != 2:
        raise ValueError("batched RM UCI LLRs must be two-dimensional")
    bit_count = int(payload_length)
    if not 3 <= bit_count <= 11:
        raise NotImplementedError("the migrated RM slice supports 3..11 UCI bits")
    generator = device_tuple(
        tuple(value for row in _RM_GENERATOR for value in row),
        torch.int64,
        str(values.device),
    ).reshape(32, 11)[:, :bit_count]
    messages = torch.arange(1 << bit_count, device=values.device)
    shifts = torch.arange(bit_count - 1, -1, -1, device=values.device)
    message_bits = torch.bitwise_and(
        torch.bitwise_right_shift(messages[:, None], shifts[None, :]), 1
    )
    codewords = torch.remainder(
        (message_bits[:, None, :] * generator[None, :, :]).sum(dim=2), 2
    )
    signs = 1 - 2 * codewords.to(values.dtype)
    if values.shape[1] > 32:
        derated = torch.zeros(
            (values.shape[0], 32), dtype=values.dtype, device=values.device
        )
        derated.index_add_(
            1,
            torch.arange(values.shape[1], device=values.device) % 32,
            values,
        )
    else:
        derated = values
    metrics = derated @ signs[:, : derated.shape[1]].transpose(0, 1)
    decoded_indices = torch.argmax(metrics, dim=1)
    power = values.square().sum(dim=1)
    confidence = torch.where(
        power > 0,
        metrics.max(dim=1).values.square() / (values.shape[1] * power),
        torch.zeros_like(power),
    )
    return message_bits.index_select(0, decoded_indices).to(torch.uint8), confidence


def decode_uci(
    llrs: torch.Tensor,
    payload_length: int,
    modulation_order: int = 1,
    *,
    list_length: int = 8,
    prepared_polar: PreparedUciPolarDecoderState | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode a UCI payload on GPU and return bits plus confidence/CRC status."""

    values = torch.as_tensor(llrs).reshape(-1)
    bit_count = int(payload_length)
    if bit_count <= 0 or values.numel() <= 0:
        return (
            torch.empty((0,), dtype=torch.uint8, device=values.device),
            torch.zeros((), dtype=values.dtype, device=values.device),
        )
    if bit_count <= 2:
        return _decode_uci_simplex(values, bit_count, int(modulation_order))
    if bit_count <= 11:
        bits, confidence = _decode_harq_rm_batch_with_confidence(
            values[None], bit_count
        )
        factor = {1: 1.0, 2: 1.0, 4: 1.5, 6: 2.0, 8: 3.0}[int(modulation_order)]
        return bits[0], confidence[0] * factor
    from aerial_lls.fec.uci.polar_decoder import decode_uci_polar

    decoded, crc_error = decode_uci_polar(
        values,
        bit_count,
        values.numel(),
        list_length=int(list_length),
        prepared=prepared_polar,
    )
    return decoded.reshape(-1), 1.0 - crc_error.to(values.dtype)


def decode_uci_batch(
    llrs: torch.Tensor,
    payload_length: int,
    modulation_order: int = 1,
    *,
    list_length: int = 8,
    prepared_polar: PreparedUciPolarDecoderState | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode independent equal-sized UCI segments as one GPU batch."""

    values = torch.as_tensor(llrs)
    if values.ndim != 2:
        raise ValueError("batched UCI LLRs must be two-dimensional")
    bit_count = int(payload_length)
    if bit_count <= 0 or values.shape[1] <= 0:
        return (
            torch.empty((values.shape[0], 0), dtype=torch.uint8, device=values.device),
            torch.zeros(values.shape[0], dtype=values.dtype, device=values.device),
        )
    if bit_count <= 2:
        return _decode_uci_simplex_batch(values, bit_count, int(modulation_order))
    if bit_count <= 11:
        bits, confidence = _decode_harq_rm_batch_with_confidence(values, bit_count)
        factor = {1: 1.0, 2: 1.0, 4: 1.5, 6: 2.0, 8: 3.0}[int(modulation_order)]
        return bits, confidence * factor
    from aerial_lls.fec.uci.polar_decoder import decode_uci_polar_batch

    decoded, crc_error = decode_uci_polar_batch(
        values,
        bit_count,
        values.shape[1],
        list_length=int(list_length),
        prepared=prepared_polar,
    )
    return decoded, 1.0 - crc_error.to(values.dtype)


def _decode_uci_simplex(
    llrs: torch.Tensor,
    payload_length: int,
    modulation_order: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU translation of LLS's one-/two-bit UCI simplex detector."""

    values = torch.as_tensor(llrs).reshape(-1)
    encoded = values.numel()
    qam = int(modulation_order)
    if int(payload_length) == 1:
        indices = torch.arange(encoded, device=values.device)
        mask = torch.ones(encoded, dtype=torch.bool, device=values.device)
        if qam > 2:
            position = torch.remainder(indices + 1, qam)
            mask = (position == 1) | (position == 2)
        weights = mask.to(values.dtype)
        total = (values.square() * weights).sum()
        count = (
            encoded
            if qam <= 2
            else sum(1 for index in range(encoded) if (index + 1) % qam in (1, 2))
        )
        summed = (values * weights).sum()
        bit = (summed < 0).to(torch.uint8).reshape(1)
        confidence = torch.where(
            total > 0,
            (torch.abs(summed) / count) / torch.sqrt(total / count),
            torch.zeros((), dtype=values.dtype, device=values.device),
        )
        return bit, confidence
    if int(payload_length) != 2:
        raise ValueError("simplex UCI payload length must be one or two")
    if qam == 1:
        positions = torch.remainder(torch.arange(encoded, device=values.device) + 1, 3)
        sums = torch.stack(
            (
                (values * (positions == 1).to(values.dtype)).sum(),
                (values * (positions == 2).to(values.dtype)).sum(),
                (values * (positions == 0).to(values.dtype)).sum(),
            )
        )
        selected = values
    else:
        pairs = values[: (encoded // qam) * qam].reshape(-1, qam)[:, :2]
        groups = torch.remainder(torch.arange(pairs.shape[0], device=values.device), 3)
        sums = torch.stack(
            (
                (pairs[:, 0] * (groups == 0).to(values.dtype)).sum()
                + (pairs[:, 1] * (groups == 1).to(values.dtype)).sum(),
                (pairs[:, 1] * (groups == 0).to(values.dtype)).sum()
                + (pairs[:, 0] * (groups == 2).to(values.dtype)).sum(),
                (pairs[:, 0] * (groups == 1).to(values.dtype)).sum()
                + (pairs[:, 1] * (groups == 2).to(values.dtype)).sum(),
            )
        )
        selected = pairs.reshape(-1)
    codewords = device_tuple(
        (0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0),
        values.dtype,
        str(values.device),
    ).reshape(4, 3)
    costs = codewords @ sums
    choice = torch.argmin(costs)
    selected_codeword = codewords.index_select(0, choice.reshape(1))[0]
    bits = selected_codeword[:2].to(torch.uint8).reshape(-1)
    count = selected.numel()
    total = selected.square().sum()
    confidence = torch.where(
        total > 0,
        (torch.max(costs) - costs.index_select(0, choice.reshape(1))[0])
        / count
        / torch.sqrt(total / count)
        * 1.5,
        torch.zeros((), dtype=values.dtype, device=values.device),
    )
    return bits, confidence


def _decode_uci_simplex_batch(
    llrs: torch.Tensor,
    payload_length: int,
    modulation_order: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized one-/two-bit UCI simplex detector."""

    values = torch.as_tensor(llrs)
    if values.ndim != 2:
        raise ValueError("batched simplex UCI LLRs must be two-dimensional")
    batch, encoded = values.shape
    qam = int(modulation_order)
    if int(payload_length) == 1:
        indices = torch.arange(encoded, device=values.device)
        mask = torch.ones(encoded, dtype=torch.bool, device=values.device)
        if qam > 2:
            position = torch.remainder(indices + 1, qam)
            mask = (position == 1) | (position == 2)
        weights = mask.to(values.dtype)
        total = (values.square() * weights).sum(dim=1)
        count = (
            encoded
            if qam <= 2
            else sum(1 for index in range(encoded) if (index + 1) % qam in (1, 2))
        )
        summed = (values * weights).sum(dim=1)
        bits = (summed < 0).to(torch.uint8).reshape(batch, 1)
        confidence = torch.where(
            total > 0,
            (torch.abs(summed) / count) / torch.sqrt(total / count),
            torch.zeros_like(total),
        )
        return bits, confidence
    if int(payload_length) != 2:
        raise ValueError("simplex UCI payload length must be one or two")
    if qam == 1:
        positions = torch.remainder(torch.arange(encoded, device=values.device) + 1, 3)
        sums = torch.stack(
            tuple(
                (values * (positions == position).to(values.dtype)).sum(dim=1)
                for position in (1, 2, 0)
            ),
            dim=1,
        )
        selected = values
    else:
        pairs = values[:, : (encoded // qam) * qam].reshape(batch, -1, qam)[:, :, :2]
        groups = torch.remainder(torch.arange(pairs.shape[1], device=values.device), 3)
        sums = torch.stack(
            (
                (pairs[:, :, 0] * (groups == 0).to(values.dtype)).sum(dim=1)
                + (pairs[:, :, 1] * (groups == 1).to(values.dtype)).sum(dim=1),
                (pairs[:, :, 1] * (groups == 0).to(values.dtype)).sum(dim=1)
                + (pairs[:, :, 0] * (groups == 2).to(values.dtype)).sum(dim=1),
                (pairs[:, :, 0] * (groups == 1).to(values.dtype)).sum(dim=1)
                + (pairs[:, :, 1] * (groups == 2).to(values.dtype)).sum(dim=1),
            ),
            dim=1,
        )
        selected = pairs.reshape(batch, -1)
    codewords = device_tuple(
        (0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0),
        values.dtype,
        str(values.device),
    ).reshape(4, 3)
    costs = sums @ codewords.transpose(0, 1)
    choices = torch.argmin(costs, dim=1)
    selected_codewords = codewords.index_select(0, choices)
    bits = selected_codewords[:, :2].to(torch.uint8)
    count = selected.shape[1]
    total = selected.square().sum(dim=1)
    selected_costs = costs.gather(1, choices[:, None]).reshape(-1)
    confidence = torch.where(
        total > 0,
        (costs.max(dim=1).values - selected_costs)
        / count
        / torch.sqrt(total / count)
        * 1.5,
        torch.zeros_like(total),
    )
    return bits, confidence


def encode_uci(
    payload: torch.Tensor, output_length: int, modulation_order: int = 1
) -> torch.Tensor:
    if not output_length:
        return torch.empty((0, 1), dtype=torch.int16, device=payload.device)
    payload_length = int(torch.as_tensor(payload).numel())
    if payload_length <= 2:
        bits = torch.as_tensor(payload, dtype=torch.int16).reshape(-1)
        qam = int(modulation_order)
        period = qam if payload_length == 1 else 3 * qam
        codeword = torch.full((period,), -1, dtype=torch.int16, device=bits.device)
        if payload_length == 1:
            codeword.narrow(0, 0, 1).copy_(bits.narrow(0, 0, 1))
            if qam > 1:
                codeword.narrow(0, 1, 1).fill_(-2)
        else:
            parity = torch.remainder(bits[0] + bits[1], 2)
            codeword.narrow(0, 0, 2).copy_(bits.narrow(0, 0, 2))
            if qam == 1:
                codeword.narrow(0, 2, 1).copy_(parity.reshape(1))
            else:
                codeword.narrow(0, qam, 1).copy_(parity.reshape(1))
                codeword.narrow(0, 2 * qam + 1, 1).copy_(parity.reshape(1))
                codeword.narrow(0, qam + 1, 1).copy_(bits.narrow(0, 0, 1))
                codeword.narrow(0, 2 * qam, 1).copy_(bits.narrow(0, 1, 1))
        return codeword[
            torch.arange(output_length, device=bits.device) % period
        ].reshape(-1, 1)
    if payload_length <= 11:
        return encode_harq_rm(payload, output_length)
    from aerial_lls.fec.uci.polar import encode_uci_polar

    return encode_uci_polar(payload, output_length)


def apply_csi_rank_bits(payload: torch.Tensor, config: PuschCaseConfig) -> torch.Tensor:
    """Apply LLS's CSI-Part-1 fields that select CSI-Part-2 on device."""

    bits = torch.as_tensor(payload, dtype=torch.uint8).reshape(-1).clone()
    if not config.csi_part2_bit_length:
        return bits

    if config.csi2_fapi_v3_enabled:
        fields = zip(
            config.csi2_parameter_offsets,
            config.csi2_parameter_sizes,
            config.csi2_parameter_values,
            strict=True,
        )
    elif config.pdu_bitmap & (1 << 5):
        fields = (
            (
                config.rank_bit_offset,
                config.rank_bit_size,
                config.csi_rank - 1,
            ),
        )
    else:
        return bits

    for offset, size, value in fields:
        start = int(offset)
        width = int(size)
        if start + width > bits.numel():
            raise ValueError("CSI selector field exceeds the CSI-Part-1 payload")
        shifts = torch.arange(width - 1, -1, -1, device=bits.device)
        bits[start : start + width] = torch.bitwise_and(
            torch.bitwise_right_shift(
                torch.full((width,), int(value), dtype=torch.int64, device=bits.device),
                shifts,
            ),
            1,
        ).to(torch.uint8)
    return bits


def multiplex_uci_ulsch(
    harq: torch.Tensor,
    csi1: torch.Tensor,
    csi2: torch.Tensor,
    ulsch: torch.Tensor,
    route: PuschUciRoute,
) -> torch.Tensor:
    source = torch.cat(
        (
            torch.zeros(1, dtype=torch.int16, device=ulsch.device),
            harq.to(torch.int16).reshape(-1),
            csi1.to(torch.int16).reshape(-1),
            csi2.to(torch.int16).reshape(-1),
            ulsch.to(torch.int16).reshape(-1),
        )
    )
    return source[route.gather_indices].reshape(-1, 1)


def scramble_uci(bits: torch.Tensor, identity: int, rnti: int) -> torch.Tensor:
    values = torch.as_tensor(bits, dtype=torch.int16).reshape(-1)
    sequence = (
        build_gold_sequence(
            int(rnti) * 2**15 + int(identity), values.numel(), values.device
        )
        .reshape(-1)
        .to(torch.int16)
    )
    output = torch.remainder(values + sequence, 2).to(torch.uint8)
    output = torch.where(values == -1, torch.ones_like(output), output)
    # Always evaluate the fixed-shape placeholder propagation.  Branching on
    # ``torch.any`` would synchronize the host and invalidate CUDA capture.
    positions = torch.arange(values.numel(), device=values.device)
    source = torch.where(values != -2, positions, torch.zeros_like(positions))
    source = torch.cummax(source, dim=0).values
    output = torch.where(values == -2, output[source], output)
    return output.reshape(-1, 1)


__all__ = [
    "PuschUciRoute",
    "calculate_uci_lengths",
    "calculate_uci_segment_lengths",
    "apply_csi_rank_bits",
    "configured_receiver_csi2_bit_length",
    "decode_harq_rm",
    "decode_harq_rm_batch",
    "decode_uci",
    "decode_uci_batch",
    "encode_harq_rm",
    "encode_uci",
    "effective_harq_ack_bit_length",
    "multiplex_uci_ulsch",
    "prepare_uci_route",
    "uci_route_key",
    "scramble_uci",
]
