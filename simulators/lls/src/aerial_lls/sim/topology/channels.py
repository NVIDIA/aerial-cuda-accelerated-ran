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

"""Typed physical-channel authoring objects."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, Literal, TypeAlias


@dataclass(frozen=True, slots=True)
class Pusch:
    """Author-facing PUSCH allocation.

    The typed fields describe a PUSCH allocation. Resolution rejects invalid
    combinations before any GPU work begins.
    """

    direction: ClassVar[str] = "ul"
    channel: ClassVar[str] = "pusch"

    case_id: int | None = None
    rnti: int = 0
    mcs: int = 1
    prb: range = range(273)
    layers: int = 1
    mcs_table: int = 1
    transform_precoding: int = 0
    start_symbol_index: int = 0
    n_symbols: int = 14
    bwp_start: int = 0
    bwp_size: int = 273
    redundancy_version: int = 0
    scid: int = 0
    data_scrambling_id: int = 0
    dmrs_type_a_position: int = 2
    dmrs_max_length: int = 1
    dmrs_additional_position: int = 0
    dmrs_scrambling_id: int = 0
    dmrs_configuration_type: int = 0
    dmrs_cdm_groups_without_data: int = 2
    dmrs_port: int = 0
    dmrs_mapping_type: Literal["typeA", "typeB"] = "typeA"
    dmrs_symbol_indices: tuple[int, ...] | None = None
    modulation_order: int | None = None
    target_code_rate: float | None = None
    transport_block_size: int | None = None
    pi2_bpsk: bool = False
    harq_process_id: int = 0
    new_data_indicator: int = 1
    pdu_bitmap: int = 1
    harq_ack_bits: int = 0
    csi_part1_bits: int = 0
    csi_part2_bits: int = 255
    pusch_identity: int = 0
    ue_id: str = "ue-0"
    cell_id: str = "cell-0"
    radio_unit_id: str | None = None
    allocation_id: str = ""
    slot_offset: int = 0
    dmrs_port_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        self._validate_integer_fields()
        if not isinstance(self.prb, range):
            raise TypeError("prb must be a range")
        if self.prb.step <= 0 or len(self.prb) == 0:
            raise ValueError("prb must be a nonempty increasing range")
        if self.layers <= 0 or self.n_symbols <= 0:
            raise ValueError("layers and n_symbols must be positive")
        if self.bwp_start < 0 or self.bwp_size < 1:
            raise ValueError("PUSCH BWP allocation is invalid")
        if self.dmrs_max_length not in (1, 2):
            raise ValueError("PUSCH DMRS max length must be 1 or 2")
        if self.dmrs_configuration_type not in (0, 1):
            raise ValueError("PUSCH DMRS configuration type must be 0 or 1")
        if self.dmrs_mapping_type not in ("typeA", "typeB"):
            raise ValueError("PUSCH DMRS mapping type must be typeA or typeB")
        self._normalize_explicit_dmrs_symbols()
        self._normalize_explicit_dmrs_ports()
        self._validate_explicit_coding()
        if type(self.pi2_bpsk) is not bool:
            raise TypeError("PUSCH pi2_bpsk must be a Boolean")
        if self.new_data_indicator not in (0, 1):
            raise ValueError("PUSCH new-data indicator must be 0 or 1")
        if min(self.harq_ack_bits, self.csi_part1_bits, self.csi_part2_bits) < 0:
            raise ValueError("PUSCH UCI lengths must be nonnegative")
        if not self.ue_id or not self.cell_id:
            raise ValueError("PUSCH UE and cell identities must not be empty")
        if self.radio_unit_id is not None and not self.radio_unit_id:
            raise ValueError("PUSCH radio-unit identity must not be empty")
        if self.slot_offset < 0:
            raise ValueError("PUSCH slot_offset must be nonnegative")

    def _validate_integer_fields(self) -> None:
        """Validate the optional case ID and built-in integer control fields."""
        if self.case_id is not None and (
            type(self.case_id) is not int or self.case_id < 1
        ):
            raise ValueError("PUSCH case_id must be a positive integer or None")
        integer_fields = {
            "rnti": self.rnti,
            "mcs": self.mcs,
            "layers": self.layers,
            "mcs_table": self.mcs_table,
            "transform_precoding": self.transform_precoding,
            "start_symbol_index": self.start_symbol_index,
            "n_symbols": self.n_symbols,
            "bwp_start": self.bwp_start,
            "bwp_size": self.bwp_size,
            "redundancy_version": self.redundancy_version,
            "scid": self.scid,
            "data_scrambling_id": self.data_scrambling_id,
            "dmrs_type_a_position": self.dmrs_type_a_position,
            "dmrs_max_length": self.dmrs_max_length,
            "dmrs_additional_position": self.dmrs_additional_position,
            "dmrs_scrambling_id": self.dmrs_scrambling_id,
            "dmrs_configuration_type": self.dmrs_configuration_type,
            "dmrs_cdm_groups_without_data": self.dmrs_cdm_groups_without_data,
            "dmrs_port": self.dmrs_port,
            "harq_process_id": self.harq_process_id,
            "new_data_indicator": self.new_data_indicator,
            "pdu_bitmap": self.pdu_bitmap,
            "harq_ack_bits": self.harq_ack_bits,
            "csi_part1_bits": self.csi_part1_bits,
            "csi_part2_bits": self.csi_part2_bits,
            "pusch_identity": self.pusch_identity,
            "slot_offset": self.slot_offset,
        }
        for name, value in integer_fields.items():
            if type(value) is not int:
                raise TypeError(f"{name} must be a built-in integer")

    def _normalize_explicit_dmrs_symbols(self) -> None:
        """Normalize and validate the explicitly authored PUSCH DMRS symbol indices."""
        if self.dmrs_symbol_indices is not None:
            positions = tuple(self.dmrs_symbol_indices)
            if (
                not positions
                or len(positions) != len(set(positions))
                or any(
                    (
                        type(value) is not int or not 0 <= value < 14
                        for value in positions
                    )
                )
            ):
                raise ValueError(
                    "PUSCH explicit DMRS symbols must be unique indices in 0..13"
                )
            object.__setattr__(self, "dmrs_symbol_indices", positions)

    def _normalize_explicit_dmrs_ports(self) -> None:
        """Normalize and validate one unique DMRS port for each layer."""
        if self.dmrs_port_indices is not None:
            ports = tuple(self.dmrs_port_indices)
            if (
                len(ports) != self.layers
                or len(set(ports)) != len(ports)
                or any(type(port) is not int or not 0 <= port < 8 for port in ports)
            ):
                raise ValueError(
                    "PUSCH explicit DMRS ports must give one unique index in 0..7 per layer"
                )
            object.__setattr__(self, "dmrs_port_indices", ports)

    def _validate_explicit_coding(self) -> None:
        """Validate modulation, rate, and transport size as one specification."""
        if self.modulation_order is not None and (
            type(self.modulation_order) is not int or self.modulation_order < 1
        ):
            raise ValueError("PUSCH modulation order must be positive")
        if self.target_code_rate is not None and (
            type(self.target_code_rate) not in (int, float)
            or not math.isfinite(self.target_code_rate)
            or self.target_code_rate <= 0
        ):
            raise ValueError("PUSCH target code rate must be finite and positive")
        if self.transport_block_size is not None and (
            type(self.transport_block_size) is not int
            or self.transport_block_size < 1
            or self.transport_block_size % 8
        ):
            raise ValueError(
                "PUSCH transport-block size must be a positive multiple of 8 bits"
            )
        explicit_coding = (
            self.modulation_order,
            self.target_code_rate,
            self.transport_block_size,
        )
        if any((value is not None for value in explicit_coding)) and (
            not all((value is not None for value in explicit_coding))
        ):
            raise ValueError(
                "PUSCH explicit coding requires modulation order, target code rate, and transport-block size together"
            )


@dataclass(frozen=True, slots=True)
class Prach:
    """Author-facing PRACH allocation associated with one physical UE."""

    direction: ClassVar[str] = "ul"
    channel: ClassVar[str] = "prach"

    case_id: int = 5001
    configuration_index: int = 0
    restricted_set: int = 0
    root_sequence_index: int = 0
    zero_correlation_zone: int = 0
    preamble_index: int = 0
    n_ra_start: int = 0
    msg1_fdm: int = 1
    noncoherent_accumulations: int = 1
    start_symbol_index: int = 0
    ue_id: str = "ue-0"
    cell_id: str = "cell-0"
    radio_unit_id: str | None = None
    allocation_id: str = ""
    slot_offset: int = 0

    def __post_init__(self) -> None:
        for name in (
            "case_id",
            "configuration_index",
            "restricted_set",
            "root_sequence_index",
            "zero_correlation_zone",
            "preamble_index",
            "n_ra_start",
            "msg1_fdm",
            "noncoherent_accumulations",
            "start_symbol_index",
            "slot_offset",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be a built-in integer")
        if self.case_id < 1:
            raise ValueError("PRACH case_id must be positive")
        if self.slot_offset < 0 or self.start_symbol_index < 0:
            raise ValueError("PRACH slot and symbol offsets must be nonnegative")
        if self.msg1_fdm < 1 or self.noncoherent_accumulations < 1:
            raise ValueError("PRACH repetition counts must be positive")
        if not self.ue_id or not self.cell_id:
            raise ValueError("PRACH UE and cell identities must not be empty")
        if self.radio_unit_id is not None and not self.radio_unit_id:
            raise ValueError("PRACH radio-unit identity must not be empty")


@dataclass(frozen=True, slots=True)
class Pucch:
    """Author-facing PUCCH allocation associated with one physical UE."""

    direction: ClassVar[str] = "ul"
    channel: ClassVar[str] = "pucch"

    case_id: int = 6001
    format_type: int = 0
    rnti: int = 46
    prb: range = range(1)
    second_hop_prb: int = 0
    start_symbol_index: int = 13
    n_symbols: int = 1
    harq_bits: int = 1
    sr_bits: int = 0
    csi_part1_bits: int = 0
    ue_id: str = "ue-0"
    cell_id: str = "cell-0"
    radio_unit_id: str | None = None
    allocation_id: str = ""
    slot_offset: int = 0

    def __post_init__(self) -> None:
        for name in (
            "case_id",
            "format_type",
            "rnti",
            "second_hop_prb",
            "start_symbol_index",
            "n_symbols",
            "harq_bits",
            "sr_bits",
            "csi_part1_bits",
            "slot_offset",
        ):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be a built-in integer")
        if self.case_id < 1:
            raise ValueError("PUCCH case_id must be positive")
        if self.format_type not in (0, 1, 2, 3):
            raise ValueError("PUCCH format_type must be in 0..3")
        if not isinstance(self.prb, range) or self.prb.step <= 0 or not self.prb:
            raise ValueError("PUCCH prb must be a nonempty increasing range")
        if self.start_symbol_index < 0 or self.n_symbols < 1:
            raise ValueError("PUCCH symbol allocation is invalid")
        if self.start_symbol_index + self.n_symbols > 14:
            raise ValueError("PUCCH symbol allocation is outside the slot")
        if min(self.harq_bits, self.sr_bits, self.csi_part1_bits) < 0:
            raise ValueError("PUCCH UCI lengths must be nonnegative")
        if self.slot_offset < 0:
            raise ValueError("PUCCH slot_offset must be nonnegative")
        if not self.ue_id or not self.cell_id:
            raise ValueError("PUCCH UE and cell identities must not be empty")
        if self.radio_unit_id is not None and not self.radio_unit_id:
            raise ValueError("PUCCH radio-unit identity must not be empty")


@dataclass(frozen=True, slots=True)
class Srs:
    """Author-facing SRS allocation and estimate-buffer ownership."""

    direction: ClassVar[str] = "ul"
    channel: ClassVar[str] = "srs"

    case_id: int = 8001
    rnti: int = 1
    antenna_ports: int = 1
    n_symbols: int = 1
    repetitions: int = 1
    start_symbol_index: int = 9
    configuration_index: int = 0
    bandwidth_index: int = 0
    comb_size: int = 2
    comb_offset: int = 0
    cyclic_shift: int = 0
    sequence_id: int = 0
    frequency_position: int = 0
    frequency_shift: int = 0
    frequency_hopping: int = 0
    group_or_sequence_hopping: int = 0
    usage: int = 2
    prg_size: int = 2
    estimate_buffer_index: int = 0
    ue_id: str = "ue-0"
    cell_id: str = "cell-0"
    radio_unit_id: str | None = None
    allocation_id: str = ""
    slot_offset: int = 0

    def __post_init__(self) -> None:
        for field in (
            "case_id",
            "rnti",
            "antenna_ports",
            "n_symbols",
            "repetitions",
            "start_symbol_index",
            "configuration_index",
            "bandwidth_index",
            "comb_size",
            "comb_offset",
            "cyclic_shift",
            "sequence_id",
            "frequency_position",
            "frequency_shift",
            "frequency_hopping",
            "group_or_sequence_hopping",
            "usage",
            "prg_size",
            "estimate_buffer_index",
            "slot_offset",
        ):
            if type(getattr(self, field)) is not int:
                raise TypeError(f"{field} must be a built-in integer")
        if self.case_id < 1:
            raise ValueError("SRS case_id must be positive")
        if self.antenna_ports not in (1, 2, 4) or self.n_symbols not in (1, 2, 4):
            raise ValueError("SRS ports and symbols must be 1, 2, or 4")
        if self.repetitions not in (1, 2, 4) or self.repetitions > self.n_symbols:
            raise ValueError("invalid SRS repetitions")
        if self.comb_size not in (2, 4):
            raise ValueError("SRS comb size must be 2 or 4")
        if self.start_symbol_index < 0 or self.start_symbol_index + self.n_symbols > 14:
            raise ValueError("SRS symbol allocation is outside the slot")
        if self.slot_offset < 0 or not self.ue_id or not self.cell_id:
            raise ValueError("invalid SRS identity or slot")
        if self.radio_unit_id is not None and not self.radio_unit_id:
            raise ValueError("SRS radio-unit identity must not be empty")


@dataclass(frozen=True, slots=True)
class DownlinkAllocation:
    """Catalog-backed downlink allocation accepted by :class:`Scenario`.

    Downlink numerical configuration remains owned by the compact channel CFG
    tables.  The authoring value selects that immutable row while supplying the
    topology, allocation, and scheduling identities used by the common runtime.
    """

    direction: ClassVar[str] = "dl"
    channel: ClassVar[str] = ""

    case_id: int
    ue_id: str = "ue-0"
    cell_id: str = "cell-0"
    radio_unit_id: str | None = None
    allocation_id: str = ""
    slot_offset: int = 0

    def __post_init__(self) -> None:
        if not self.channel:
            raise TypeError("DownlinkAllocation is an abstract authoring value")
        if type(self.case_id) is not int or self.case_id < 1:
            raise ValueError(f"{self.channel.upper()} case_id must be positive")
        if type(self.slot_offset) is not int or self.slot_offset < 0:
            raise ValueError("downlink slot_offset must be a nonnegative integer")
        if not self.ue_id or not self.cell_id:
            raise ValueError("downlink UE and cell identities must not be empty")
        if self.radio_unit_id is not None and not self.radio_unit_id:
            raise ValueError("downlink radio-unit identity must not be empty")


@dataclass(frozen=True, slots=True)
class Ssb(DownlinkAllocation):
    channel: ClassVar[str] = "ssb"
    case_id: int = 1001


@dataclass(frozen=True, slots=True)
class Pdcch(DownlinkAllocation):
    channel: ClassVar[str] = "pdcch"
    case_id: int = 2001


@dataclass(frozen=True, slots=True)
class Pdsch(DownlinkAllocation):
    channel: ClassVar[str] = "pdsch"
    case_id: int = 3201


@dataclass(frozen=True, slots=True)
class Csirs(DownlinkAllocation):
    channel: ClassVar[str] = "csirs"
    case_id: int = 4001


@dataclass(frozen=True, slots=True)
class Bfw:
    """State-dependent beam-weight operation over accepted SRS estimates."""

    direction: ClassVar[str] = "control"
    channel: ClassVar[str] = "bfw"

    case_id: int = 9000
    dependency_tv_dir: str | None = None
    ue_id: str = "ue-0"
    cell_id: str = "cell-0"
    radio_unit_id: str | None = None
    allocation_id: str = ""
    slot_offset: int = 0

    def __post_init__(self) -> None:
        if type(self.case_id) is not int or self.case_id < 1:
            raise ValueError("BFW case_id must be positive")
        if type(self.slot_offset) is not int or self.slot_offset < 0:
            raise ValueError("BFW slot_offset must be a nonnegative integer")
        if self.dependency_tv_dir is not None and not self.dependency_tv_dir:
            raise ValueError("BFW dependency TV directory must not be empty")
        if not self.ue_id or not self.cell_id:
            raise ValueError("BFW UE and cell identities must not be empty")
        if self.radio_unit_id is not None and not self.radio_unit_id:
            raise ValueError("BFW radio-unit identity must not be empty")


UlAllocation: TypeAlias = Pusch | Prach | Pucch | Srs
DlAllocation: TypeAlias = Ssb | Pdcch | Pdsch | Csirs
PhysicalAllocation: TypeAlias = UlAllocation | DlAllocation | Bfw


__all__ = [
    "Bfw",
    "Csirs",
    "DlAllocation",
    "DownlinkAllocation",
    "Pdcch",
    "Pdsch",
    "PhysicalAllocation",
    "Prach",
    "Pucch",
    "Pusch",
    "Srs",
    "Ssb",
    "UlAllocation",
]
