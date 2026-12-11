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

"""Semantic downlink DCI layout and validation gates."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from aerial_lls.pdcch.dci.downlink import (
    Dci10Crnti,
    Dci10PRnti,
    Dci10RaRnti,
    Dci10SiRnti,
    Dci11,
    Dci11Widths,
)
from aerial_lls.pdcch.dci.encode import encode_dci

_RIV_WIDTH = 6
_LAYOUTS = {
    Dci10Crnti: [
        ("identifier", 1),
        ("frequency_domain_resources", _RIV_WIDTH),
        ("time_domain_resources", 4),
        ("vrb_to_prb_mapping", 1),
        ("modulation_coding", 5),
        ("new_data_indicator", 1),
        ("redundancy_version", 2),
        ("harq_process_number", 4),
        ("downlink_assignment_index", 2),
        ("tpc_command", 2),
        ("pucch_resource_indicator", 3),
        ("pdsch_to_harq_feedback_indicator", 3),
    ],
    Dci10SiRnti: [
        ("frequency_domain_resources", _RIV_WIDTH),
        ("time_domain_resources", 4),
        ("vrb_to_prb_mapping", 1),
        ("modulation_coding", 5),
        ("redundancy_version", 2),
        ("system_information_indicator", 1),
        ("reserved", 15),
    ],
    Dci10RaRnti: [
        ("frequency_domain_resources", _RIV_WIDTH),
        ("time_domain_resources", 4),
        ("vrb_to_prb_mapping", 1),
        ("modulation_coding", 5),
        ("tb_scaling_factor", 2),
        ("reserved", 16),
    ],
    Dci10PRnti: [
        ("short_message_indicator", 2),
        ("short_messages", 8),
        ("frequency_domain_resources", _RIV_WIDTH),
        ("time_domain_resources", 4),
        ("vrb_to_prb_mapping", 1),
        ("modulation_coding", 5),
        ("tb_scaling_factor", 2),
        ("reserved", 6),
    ],
}


@pytest.mark.parametrize("message_type", tuple(_LAYOUTS))
def test_dci10_rnti_layouts_match_literal_standard_order(message_type) -> None:
    payload = encode_dci(message_type(bwp_size_rb=10))

    assert [(field.name, field.width) for field in payload.fields] == _LAYOUTS[
        message_type
    ]
    assert payload.natural_width == payload.aligned_width == 28 + _RIV_WIDTH


def test_only_crnti_layout_contains_identifier() -> None:
    assert "identifier" in [
        field.name for field in encode_dci(Dci10Crnti(bwp_size_rb=10)).fields
    ]
    for message in (
        Dci10SiRnti(bwp_size_rb=10),
        Dci10RaRnti(bwp_size_rb=10),
        Dci10PRnti(bwp_size_rb=10),
    ):
        assert "identifier" not in [field.name for field in encode_dci(message).fields]


def test_dci10_crnti_encodes_literal_bits() -> None:
    payload = encode_dci(
        Dci10Crnti(
            bwp_size_rb=10,
            frequency_domain_resources=17,
            time_domain_resources=2,
            vrb_to_prb_mapping=1,
            modulation_coding=10,
            new_data_indicator=1,
            redundancy_version=2,
            harq_process_number=3,
            downlink_assignment_index=2,
            tpc_command=1,
            pucch_resource_indicator=5,
            pdsch_to_harq_feedback_indicator=3,
        )
    )
    assert payload.bits == (
        1,
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        1,
        1,
        0,
        1,
        0,
        1,
        1,
    )


def test_dci10_si_rnti_encodes_literal_bits() -> None:
    payload = encode_dci(
        Dci10SiRnti(
            bwp_size_rb=10,
            frequency_domain_resources=17,
            time_domain_resources=2,
            vrb_to_prb_mapping=1,
            modulation_coding=10,
            redundancy_version=2,
            system_information_indicator=1,
        )
    )
    assert payload.bits == (
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )


def test_dci10_ra_rnti_encodes_literal_bits() -> None:
    payload = encode_dci(
        Dci10RaRnti(
            bwp_size_rb=10,
            frequency_domain_resources=17,
            time_domain_resources=2,
            vrb_to_prb_mapping=1,
            modulation_coding=10,
            tb_scaling_factor=2,
        )
    )
    assert payload.bits == (
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )


def test_dci10_p_rnti_encodes_literal_bits() -> None:
    payload = encode_dci(
        Dci10PRnti(
            bwp_size_rb=10,
            short_message_indicator=2,
            short_messages=165,
            frequency_domain_resources=17,
            time_domain_resources=2,
            vrb_to_prb_mapping=1,
            modulation_coding=10,
            tb_scaling_factor=2,
        )
    )
    assert payload.bits == (
        1,
        0,
        1,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )


def test_dci10_layouts_are_distinct() -> None:
    layouts = {
        tuple(
            (field.name, field.width)
            for field in encode_dci(cls(bwp_size_rb=10)).fields
        )
        for cls in _LAYOUTS
    }
    assert len(layouts) == 4


@pytest.mark.parametrize("message_type", tuple(_LAYOUTS))
def test_dci10_alignment_and_overflow_validation(message_type) -> None:
    aligned = encode_dci(message_type(bwp_size_rb=10, aligned_width=40))
    assert len(aligned.bits) == aligned.aligned_width == 40
    assert aligned.bits[34:] == (0,) * 6

    with pytest.raises(ValueError, match="at least the natural width"):
        encode_dci(message_type(bwp_size_rb=10, aligned_width=33))
    with pytest.raises(ValueError, match="does not fit"):
        encode_dci(message_type(bwp_size_rb=10, frequency_domain_resources=64))


def test_dci11_default_and_tb2_field_order() -> None:
    without_tb2 = encode_dci(Dci11(widths=Dci11Widths(bwp_size_rb=10)))
    with_tb2 = encode_dci(Dci11(widths=Dci11Widths(bwp_size_rb=10, has_tb2=True)))

    expected_without = [
        "identifier",
        "frequency_domain_resources",
        "time_domain_resources",
        "vrb_to_prb_mapping",
        "modulation_coding",
        "new_data_indicator",
        "redundancy_version",
        "harq_process_number",
        "downlink_assignment_index",
        "tpc_command",
        "pucch_resource_indicator",
        "pdsch_to_harq_feedback_indicator",
        "antenna_ports",
        "srs_request",
        "dmrs_sequence_initialization",
    ]
    assert [field.name for field in without_tb2.fields] == expected_without
    assert [field.name for field in with_tb2.fields] == (
        expected_without[:7]
        + [
            "modulation_coding_tb2",
            "new_data_indicator_tb2",
            "redundancy_version_tb2",
        ]
        + expected_without[7:]
    )
    assert with_tb2.natural_width == without_tb2.natural_width + 8


def test_dci11_nonzero_tb2_field_requires_tb2_widths() -> None:
    with pytest.raises(ValueError, match="absent field modulation_coding_tb2"):
        encode_dci(
            Dci11(
                widths=Dci11Widths(bwp_size_rb=10, has_tb2=False),
                modulation_coding_tb2=1,
            )
        )


def test_dci11_explicit_optional_widths_preserve_spec_order() -> None:
    widths = Dci11Widths(
        bwp_size_rb=52,
        carrier_indicator_width=3,
        bwp_indicator_width=2,
        prb_bundling_size_indicator_width=1,
        rate_matching_indicator_width=2,
        zp_csi_rs_trigger_width=2,
        downlink_assignment_index_width=4,
        transmission_configuration_indication_width=3,
        cbg_transmission_information_width=8,
        cbg_flushing_out_information_width=1,
    )
    names = [field.name for field in encode_dci(Dci11(widths=widths)).fields]

    assert names == [
        "carrier_indicator",
        "identifier",
        "bandwidth_part_indicator",
        "frequency_domain_resources",
        "time_domain_resources",
        "vrb_to_prb_mapping",
        "prb_bundling_size_indicator",
        "rate_matching_indicator",
        "zp_csi_rs_trigger",
        "modulation_coding",
        "new_data_indicator",
        "redundancy_version",
        "harq_process_number",
        "downlink_assignment_index",
        "tpc_command",
        "pucch_resource_indicator",
        "pdsch_to_harq_feedback_indicator",
        "antenna_ports",
        "transmission_configuration_indication",
        "srs_request",
        "cbg_transmission_information",
        "cbg_flushing_out_information",
        "dmrs_sequence_initialization",
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"carrier_indicator_width": 2},
        {"bwp_indicator_width": 3},
        {"vrb_to_prb_mapping_width": 2},
        {"harq_process_number_width": 3},
        {"downlink_assignment_index_width": 1},
        {"antenna_ports_width": 3},
        {"srs_request_width": 1},
        {"cbg_flushing_out_information_width": 2},
    ],
)
def test_dci11_rejects_invalid_widths(changes: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="width"):
        Dci11Widths(bwp_size_rb=52, **changes)


def test_dci11_alignment_overflow_and_immutability() -> None:
    widths = Dci11Widths(bwp_size_rb=10)
    message = Dci11(widths=widths, modulation_coding=31, aligned_width=48)
    payload = encode_dci(message)

    assert payload.aligned_width == len(payload.bits) == 48
    with pytest.raises(ValueError, match="does not fit"):
        encode_dci(Dci11(widths=widths, modulation_coding=32))
    with pytest.raises(FrozenInstanceError):
        widths.has_tb2 = True  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        message.modulation_coding = 0  # type: ignore[misc]
