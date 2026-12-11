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

"""Immutable semantic messages for downlink DCI formats 1_0 and 1_1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from .encode import bwp_riv_width
from .model import DciFormat, _choice, _range


@dataclass(frozen=True, slots=True)
class Dci10Crnti:
    """DCI 1_0 C-/CS-/MCS-C-/TC-RNTI layout."""

    bwp_size_rb: int
    frequency_domain_resources: int = 0
    time_domain_resources: int = 0
    vrb_to_prb_mapping: int = 0
    modulation_coding: int = 0
    new_data_indicator: int = 0
    redundancy_version: int = 0
    harq_process_number: int = 0
    downlink_assignment_index: int = 0
    tpc_command: int = 0
    pucch_resource_indicator: int = 0
    pdsch_to_harq_feedback_indicator: int = 0
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_1_0

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return (
            ("identifier", 1, 1),
            (
                "frequency_domain_resources",
                bwp_riv_width(self.bwp_size_rb),
                self.frequency_domain_resources,
            ),
            ("time_domain_resources", 4, self.time_domain_resources),
            ("vrb_to_prb_mapping", 1, self.vrb_to_prb_mapping),
            ("modulation_coding", 5, self.modulation_coding),
            ("new_data_indicator", 1, self.new_data_indicator),
            ("redundancy_version", 2, self.redundancy_version),
            ("harq_process_number", 4, self.harq_process_number),
            ("downlink_assignment_index", 2, self.downlink_assignment_index),
            ("tpc_command", 2, self.tpc_command),
            ("pucch_resource_indicator", 3, self.pucch_resource_indicator),
            (
                "pdsch_to_harq_feedback_indicator",
                3,
                self.pdsch_to_harq_feedback_indicator,
            ),
        )


@dataclass(frozen=True, slots=True)
class Dci10SiRnti:
    """DCI 1_0 SI-RNTI system-information layout."""

    bwp_size_rb: int
    frequency_domain_resources: int = 0
    time_domain_resources: int = 0
    vrb_to_prb_mapping: int = 0
    modulation_coding: int = 0
    redundancy_version: int = 0
    system_information_indicator: int = 0
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_1_0

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return (
            (
                "frequency_domain_resources",
                bwp_riv_width(self.bwp_size_rb),
                self.frequency_domain_resources,
            ),
            ("time_domain_resources", 4, self.time_domain_resources),
            ("vrb_to_prb_mapping", 1, self.vrb_to_prb_mapping),
            ("modulation_coding", 5, self.modulation_coding),
            ("redundancy_version", 2, self.redundancy_version),
            ("system_information_indicator", 1, self.system_information_indicator),
            ("reserved", 15, 0),
        )


@dataclass(frozen=True, slots=True)
class Dci10RaRnti:
    """DCI 1_0 RA-RNTI random-access-response layout."""

    bwp_size_rb: int
    frequency_domain_resources: int = 0
    time_domain_resources: int = 0
    vrb_to_prb_mapping: int = 0
    modulation_coding: int = 0
    tb_scaling_factor: int = 0
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_1_0

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return (
            (
                "frequency_domain_resources",
                bwp_riv_width(self.bwp_size_rb),
                self.frequency_domain_resources,
            ),
            ("time_domain_resources", 4, self.time_domain_resources),
            ("vrb_to_prb_mapping", 1, self.vrb_to_prb_mapping),
            ("modulation_coding", 5, self.modulation_coding),
            ("tb_scaling_factor", 2, self.tb_scaling_factor),
            ("reserved", 16, 0),
        )


@dataclass(frozen=True, slots=True)
class Dci10PRnti:
    """DCI 1_0 P-RNTI paging and short-message layout."""

    bwp_size_rb: int
    short_message_indicator: int = 0
    short_messages: int = 0
    frequency_domain_resources: int = 0
    time_domain_resources: int = 0
    vrb_to_prb_mapping: int = 0
    modulation_coding: int = 0
    tb_scaling_factor: int = 0
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_1_0

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return (
            ("short_message_indicator", 2, self.short_message_indicator),
            ("short_messages", 8, self.short_messages),
            (
                "frequency_domain_resources",
                bwp_riv_width(self.bwp_size_rb),
                self.frequency_domain_resources,
            ),
            ("time_domain_resources", 4, self.time_domain_resources),
            ("vrb_to_prb_mapping", 1, self.vrb_to_prb_mapping),
            ("modulation_coding", 5, self.modulation_coding),
            ("tb_scaling_factor", 2, self.tb_scaling_factor),
            ("reserved", 6, 0),
        )


@dataclass(frozen=True, slots=True)
class Dci11Widths:
    """Explicit RRC-derived field widths for DCI 1_1."""

    bwp_size_rb: int
    carrier_indicator_width: int = 0
    bwp_indicator_width: int = 0
    time_domain_resources_width: int = 4
    vrb_to_prb_mapping_width: int = 1
    prb_bundling_size_indicator_width: int = 0
    rate_matching_indicator_width: int = 0
    zp_csi_rs_trigger_width: int = 0
    has_tb2: bool = False
    harq_process_number_width: int = 4
    downlink_assignment_index_width: int = 2
    pdsch_to_harq_feedback_indicator_width: int = 3
    antenna_ports_width: int = 4
    transmission_configuration_indication_width: int = 0
    srs_request_width: int = 2
    cbg_transmission_information_width: int = 0
    cbg_flushing_out_information_width: int = 0

    def __post_init__(self) -> None:
        bwp_riv_width(self.bwp_size_rb)
        if not isinstance(self.has_tb2, bool):
            raise TypeError("has_tb2 must be a bool")
        validators = {
            "carrier_indicator_width": _choice(
                self.carrier_indicator_width, {0, 3}, name="carrier_indicator"
            ),
            "bwp_indicator_width": _range(
                self.bwp_indicator_width, 0, 2, name="bwp_indicator"
            ),
            "time_domain_resources_width": _range(
                self.time_domain_resources_width, 0, 4, name="time_domain_resources"
            ),
            "vrb_to_prb_mapping_width": _choice(
                self.vrb_to_prb_mapping_width, {0, 1}, name="vrb_to_prb_mapping"
            ),
            "prb_bundling_size_indicator_width": _choice(
                self.prb_bundling_size_indicator_width,
                {0, 1},
                name="prb_bundling_size_indicator",
            ),
            "rate_matching_indicator_width": _range(
                self.rate_matching_indicator_width, 0, 2, name="rate_matching_indicator"
            ),
            "zp_csi_rs_trigger_width": _range(
                self.zp_csi_rs_trigger_width, 0, 2, name="zp_csi_rs_trigger"
            ),
            "harq_process_number_width": _choice(
                self.harq_process_number_width, {4}, name="harq_process_number"
            ),
            "downlink_assignment_index_width": _choice(
                self.downlink_assignment_index_width,
                {0, 2, 4},
                name="downlink_assignment_index",
            ),
            "pdsch_to_harq_feedback_indicator_width": _range(
                self.pdsch_to_harq_feedback_indicator_width,
                0,
                3,
                name="pdsch_to_harq_feedback_indicator",
            ),
            "antenna_ports_width": _range(
                self.antenna_ports_width, 4, 6, name="antenna_ports"
            ),
            "transmission_configuration_indication_width": _choice(
                self.transmission_configuration_indication_width,
                {0, 3},
                name="transmission_configuration_indication",
            ),
            "srs_request_width": _choice(
                self.srs_request_width, {2, 3}, name="srs_request"
            ),
            "cbg_transmission_information_width": _choice(
                self.cbg_transmission_information_width,
                {0, 2, 4, 6, 8},
                name="cbg_transmission_information",
            ),
            "cbg_flushing_out_information_width": _choice(
                self.cbg_flushing_out_information_width,
                {0, 1},
                name="cbg_flushing_out_information",
            ),
        }
        for name, value in validators.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class Dci11:
    """DCI 1_1 DL non-fallback grant, TS 38.212 section 7.3.1.2.2."""

    widths: Dci11Widths
    carrier_indicator: int = 0
    bandwidth_part_indicator: int = 0
    frequency_domain_resources: int = 0
    time_domain_resources: int = 0
    vrb_to_prb_mapping: int = 0
    prb_bundling_size_indicator: int = 0
    rate_matching_indicator: int = 0
    zp_csi_rs_trigger: int = 0
    modulation_coding: int = 0
    new_data_indicator: int = 0
    redundancy_version: int = 0
    modulation_coding_tb2: int = 0
    new_data_indicator_tb2: int = 0
    redundancy_version_tb2: int = 0
    harq_process_number: int = 0
    downlink_assignment_index: int = 0
    tpc_command: int = 0
    pucch_resource_indicator: int = 0
    pdsch_to_harq_feedback_indicator: int = 0
    antenna_ports: int = 0
    transmission_configuration_indication: int = 0
    srs_request: int = 0
    cbg_transmission_information: int = 0
    cbg_flushing_out_information: int = 0
    dmrs_sequence_initialization: int = 0
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_1_1

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        widths = self.widths
        tb2_width = 1 if widths.has_tb2 else 0
        return (
            (
                "carrier_indicator",
                widths.carrier_indicator_width,
                self.carrier_indicator,
            ),
            ("identifier", 1, 1),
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
                "vrb_to_prb_mapping",
                widths.vrb_to_prb_mapping_width,
                self.vrb_to_prb_mapping,
            ),
            (
                "prb_bundling_size_indicator",
                widths.prb_bundling_size_indicator_width,
                self.prb_bundling_size_indicator,
            ),
            (
                "rate_matching_indicator",
                widths.rate_matching_indicator_width,
                self.rate_matching_indicator,
            ),
            (
                "zp_csi_rs_trigger",
                widths.zp_csi_rs_trigger_width,
                self.zp_csi_rs_trigger,
            ),
            ("modulation_coding", 5, self.modulation_coding),
            ("new_data_indicator", 1, self.new_data_indicator),
            ("redundancy_version", 2, self.redundancy_version),
            ("modulation_coding_tb2", 5 * tb2_width, self.modulation_coding_tb2),
            ("new_data_indicator_tb2", tb2_width, self.new_data_indicator_tb2),
            ("redundancy_version_tb2", 2 * tb2_width, self.redundancy_version_tb2),
            (
                "harq_process_number",
                widths.harq_process_number_width,
                self.harq_process_number,
            ),
            (
                "downlink_assignment_index",
                widths.downlink_assignment_index_width,
                self.downlink_assignment_index,
            ),
            ("tpc_command", 2, self.tpc_command),
            ("pucch_resource_indicator", 3, self.pucch_resource_indicator),
            (
                "pdsch_to_harq_feedback_indicator",
                widths.pdsch_to_harq_feedback_indicator_width,
                self.pdsch_to_harq_feedback_indicator,
            ),
            ("antenna_ports", widths.antenna_ports_width, self.antenna_ports),
            (
                "transmission_configuration_indication",
                widths.transmission_configuration_indication_width,
                self.transmission_configuration_indication,
            ),
            ("srs_request", widths.srs_request_width, self.srs_request),
            (
                "cbg_transmission_information",
                widths.cbg_transmission_information_width,
                self.cbg_transmission_information,
            ),
            (
                "cbg_flushing_out_information",
                widths.cbg_flushing_out_information_width,
                self.cbg_flushing_out_information,
            ),
            ("dmrs_sequence_initialization", 1, self.dmrs_sequence_initialization),
        )


__all__ = [
    "Dci10Crnti",
    "Dci10PRnti",
    "Dci10RaRnti",
    "Dci10SiRnti",
    "Dci11",
    "Dci11Widths",
]
