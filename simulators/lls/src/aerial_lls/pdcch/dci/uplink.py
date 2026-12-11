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

"""Immutable semantic messages for uplink DCI formats 0_0 and 0_1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from .encode import bwp_riv_width
from .model import DciFormat, _choice, _range


@dataclass(frozen=True, slots=True)
class Dci00:
    """DCI 0_0 UL fallback grant, TS 38.212 section 7.3.1.1.1."""

    bwp_size_rb: int
    frequency_domain_resources: int = 0
    time_domain_resources: int = 0
    frequency_hopping_flag: int = 0
    modulation_coding: int = 0
    new_data_indicator: int = 0
    redundancy_version: int = 0
    harq_process_number: int = 0
    tpc_command: int = 0
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_0_0

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return (
            ("identifier", 1, 0),
            (
                "frequency_domain_resources",
                bwp_riv_width(self.bwp_size_rb),
                self.frequency_domain_resources,
            ),
            ("time_domain_resources", 4, self.time_domain_resources),
            ("frequency_hopping_flag", 1, self.frequency_hopping_flag),
            ("modulation_coding", 5, self.modulation_coding),
            ("new_data_indicator", 1, self.new_data_indicator),
            ("redundancy_version", 2, self.redundancy_version),
            ("harq_process_number", 4, self.harq_process_number),
            ("tpc_command", 2, self.tpc_command),
        )


@dataclass(frozen=True, slots=True)
class Dci01Widths:
    """Explicit RRC-derived field widths for DCI 0_1."""

    bwp_size_rb: int
    carrier_indicator_width: int = 0
    ul_sul_indicator_width: int = 0
    bwp_indicator_width: int = 0
    time_domain_resources_width: int = 4
    frequency_hopping_flag_width: int = 1
    harq_process_number_width: int = 4
    first_downlink_assignment_index_width: int = 1
    second_downlink_assignment_index_width: int = 0
    srs_resource_indicator_width: int = 0
    precoding_information_and_layers_width: int = 0
    antenna_ports_width: int = 2
    srs_request_width: int = 2
    csi_request_width: int = 0
    cbg_transmission_information_width: int = 0
    ptrs_dmrs_association_width: int = 0
    beta_offset_indicator_width: int = 0
    dmrs_sequence_initialization_width: int = 1

    def __post_init__(self) -> None:
        bwp_riv_width(self.bwp_size_rb)
        validators = {
            "carrier_indicator_width": _choice(
                self.carrier_indicator_width, {0, 3}, name="carrier_indicator"
            ),
            "ul_sul_indicator_width": _choice(
                self.ul_sul_indicator_width, {0, 1}, name="ul_sul_indicator"
            ),
            "bwp_indicator_width": _range(
                self.bwp_indicator_width, 0, 2, name="bwp_indicator"
            ),
            "time_domain_resources_width": _range(
                self.time_domain_resources_width, 0, 4, name="time_domain_resources"
            ),
            "frequency_hopping_flag_width": _choice(
                self.frequency_hopping_flag_width,
                {0, 1},
                name="frequency_hopping_flag",
            ),
            "harq_process_number_width": _choice(
                self.harq_process_number_width, {4}, name="harq_process_number"
            ),
            "first_downlink_assignment_index_width": _choice(
                self.first_downlink_assignment_index_width,
                {1, 2},
                name="first_downlink_assignment_index",
            ),
            "second_downlink_assignment_index_width": _choice(
                self.second_downlink_assignment_index_width,
                {0, 2},
                name="second_downlink_assignment_index",
            ),
            "srs_resource_indicator_width": _range(
                self.srs_resource_indicator_width, 0, 4, name="srs_resource_indicator"
            ),
            "precoding_information_and_layers_width": _range(
                self.precoding_information_and_layers_width,
                0,
                6,
                name="precoding_information_and_layers",
            ),
            "antenna_ports_width": _range(
                self.antenna_ports_width, 2, 5, name="antenna_ports"
            ),
            "srs_request_width": _choice(
                self.srs_request_width, {2, 3}, name="srs_request"
            ),
            "csi_request_width": _range(
                self.csi_request_width, 0, 6, name="csi_request"
            ),
            "cbg_transmission_information_width": _choice(
                self.cbg_transmission_information_width,
                {0, 2, 4, 6, 8},
                name="cbg_transmission_information",
            ),
            "ptrs_dmrs_association_width": _choice(
                self.ptrs_dmrs_association_width,
                {0, 2},
                name="ptrs_dmrs_association",
            ),
            "beta_offset_indicator_width": _choice(
                self.beta_offset_indicator_width,
                {0, 2},
                name="beta_offset_indicator",
            ),
            "dmrs_sequence_initialization_width": _choice(
                self.dmrs_sequence_initialization_width,
                {0, 1},
                name="dmrs_sequence_initialization",
            ),
        }
        for name, value in validators.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class Dci01:
    """DCI 0_1 UL non-fallback grant, TS 38.212 section 7.3.1.1.2."""

    widths: Dci01Widths
    carrier_indicator: int = 0
    ul_sul_indicator: int = 0
    bandwidth_part_indicator: int = 0
    frequency_domain_resources: int = 0
    time_domain_resources: int = 0
    frequency_hopping_flag: int = 0
    modulation_coding: int = 0
    new_data_indicator: int = 0
    redundancy_version: int = 0
    harq_process_number: int = 0
    first_downlink_assignment_index: int = 0
    second_downlink_assignment_index: int = 0
    tpc_command: int = 0
    srs_resource_indicator: int = 0
    precoding_information_and_layers: int = 0
    antenna_ports: int = 0
    srs_request: int = 0
    csi_request: int = 0
    cbg_transmission_information: int = 0
    ptrs_dmrs_association: int = 0
    beta_offset_indicator: int = 0
    dmrs_sequence_initialization: int = 0
    ul_sch_indicator: int = 0
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_0_1

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        widths = self.widths
        return (
            (
                "carrier_indicator",
                widths.carrier_indicator_width,
                self.carrier_indicator,
            ),
            ("ul_sul_indicator", widths.ul_sul_indicator_width, self.ul_sul_indicator),
            ("identifier", 1, 0),
            (
                "bandwidth_part_indicator",
                widths.bwp_indicator_width,
                self.bandwidth_part_indicator,
            ),
            (
                "frequency_domain_resources",
                bwp_riv_width(widths.bwp_size_rb),
                self.frequency_domain_resources,
            ),
            (
                "time_domain_resources",
                widths.time_domain_resources_width,
                self.time_domain_resources,
            ),
            (
                "frequency_hopping_flag",
                widths.frequency_hopping_flag_width,
                self.frequency_hopping_flag,
            ),
            ("modulation_coding", 5, self.modulation_coding),
            ("new_data_indicator", 1, self.new_data_indicator),
            ("redundancy_version", 2, self.redundancy_version),
            (
                "harq_process_number",
                widths.harq_process_number_width,
                self.harq_process_number,
            ),
            (
                "first_downlink_assignment_index",
                widths.first_downlink_assignment_index_width,
                self.first_downlink_assignment_index,
            ),
            (
                "second_downlink_assignment_index",
                widths.second_downlink_assignment_index_width,
                self.second_downlink_assignment_index,
            ),
            ("tpc_command", 2, self.tpc_command),
            (
                "srs_resource_indicator",
                widths.srs_resource_indicator_width,
                self.srs_resource_indicator,
            ),
            (
                "precoding_information_and_layers",
                widths.precoding_information_and_layers_width,
                self.precoding_information_and_layers,
            ),
            ("antenna_ports", widths.antenna_ports_width, self.antenna_ports),
            ("srs_request", widths.srs_request_width, self.srs_request),
            ("csi_request", widths.csi_request_width, self.csi_request),
            (
                "cbg_transmission_information",
                widths.cbg_transmission_information_width,
                self.cbg_transmission_information,
            ),
            (
                "ptrs_dmrs_association",
                widths.ptrs_dmrs_association_width,
                self.ptrs_dmrs_association,
            ),
            (
                "beta_offset_indicator",
                widths.beta_offset_indicator_width,
                self.beta_offset_indicator,
            ),
            (
                "dmrs_sequence_initialization",
                widths.dmrs_sequence_initialization_width,
                self.dmrs_sequence_initialization,
            ),
            ("ul_sch_indicator", 1, self.ul_sch_indicator),
        )


__all__ = ["Dci00", "Dci01", "Dci01Widths"]
