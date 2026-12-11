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

"""Semantic uplink DCI layout and validation gates."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from aerial_lls.pdcch.dci.encode import bwp_riv_width, encode_dci
from aerial_lls.pdcch.dci.model import DciFormat, DciPayload
from aerial_lls.pdcch.dci.uplink import Dci00, Dci01, Dci01Widths


def test_dci00_encodes_literal_msb_first_payload() -> None:
    payload = encode_dci(
        Dci00(
            bwp_size_rb=10,
            frequency_domain_resources=17,
            time_domain_resources=2,
            frequency_hopping_flag=1,
            modulation_coding=10,
            new_data_indicator=1,
            redundancy_version=2,
            harq_process_number=3,
            tpc_command=1,
        )
    )

    assert payload.bits == (
        0,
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
        0,
        1,
    )
    assert payload.dci_format is DciFormat.FORMAT_0_0
    assert payload.natural_width == 26
    assert payload.aligned_width == 26
    assert [(field.name, field.offset, field.width) for field in payload.fields] == [
        ("identifier", 0, 1),
        ("frequency_domain_resources", 1, 6),
        ("time_domain_resources", 7, 4),
        ("frequency_hopping_flag", 11, 1),
        ("modulation_coding", 12, 5),
        ("new_data_indicator", 17, 1),
        ("redundancy_version", 18, 2),
        ("harq_process_number", 20, 4),
        ("tpc_command", 24, 2),
    ]
    assert len(payload.fingerprint) == 64
    assert set(payload.fingerprint) <= set("0123456789abcdef")


@pytest.mark.parametrize(
    ("bwp_size_rb", "expected"),
    [(1, 0), (2, 2), (10, 6), (52, 11), (273, 16)],
)
def test_bwp_riv_width_uses_triangular_allocation_count(
    bwp_size_rb: int, expected: int
) -> None:
    assert bwp_riv_width(bwp_size_rb) == expected


@pytest.mark.parametrize("bwp_size_rb", [0, -1])
def test_bwp_riv_width_rejects_nonpositive_bandwidth(bwp_size_rb: int) -> None:
    with pytest.raises(ValueError, match="at least one"):
        bwp_riv_width(bwp_size_rb)


def test_alignment_appends_zeros_without_changing_natural_layout() -> None:
    natural = encode_dci(Dci00(bwp_size_rb=10, modulation_coding=31))
    aligned = encode_dci(Dci00(bwp_size_rb=10, modulation_coding=31, aligned_width=32))

    assert aligned.natural_width == natural.natural_width == 26
    assert aligned.aligned_width == len(aligned.bits) == 32
    assert aligned.bits[:26] == natural.bits
    assert aligned.bits[26:] == (0,) * 6


def test_alignment_shorter_than_natural_width_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least the natural width"):
        encode_dci(Dci00(bwp_size_rb=10, aligned_width=25))


@pytest.mark.parametrize(
    "message",
    [
        Dci00(bwp_size_rb=10, modulation_coding=-1),
        Dci00(bwp_size_rb=10, modulation_coding=32),
        Dci00(bwp_size_rb=10, frequency_domain_resources=64),
    ],
)
def test_dci00_rejects_negative_and_overflowing_fields(message: Dci00) -> None:
    with pytest.raises(ValueError, match="does not fit|non-negative"):
        encode_dci(message)


def test_dci01_default_field_order_and_literal_bits() -> None:
    payload = encode_dci(
        Dci01(
            widths=Dci01Widths(bwp_size_rb=10),
            frequency_domain_resources=17,
            time_domain_resources=2,
            frequency_hopping_flag=1,
            modulation_coding=10,
            new_data_indicator=1,
            redundancy_version=2,
            harq_process_number=3,
            first_downlink_assignment_index=1,
            tpc_command=2,
            antenna_ports=2,
            srs_request=1,
            dmrs_sequence_initialization=1,
            ul_sch_indicator=1,
        )
    )

    assert [(field.name, field.width) for field in payload.fields] == [
        ("identifier", 1),
        ("frequency_domain_resources", 6),
        ("time_domain_resources", 4),
        ("frequency_hopping_flag", 1),
        ("modulation_coding", 5),
        ("new_data_indicator", 1),
        ("redundancy_version", 2),
        ("harq_process_number", 4),
        ("first_downlink_assignment_index", 1),
        ("tpc_command", 2),
        ("antenna_ports", 2),
        ("srs_request", 2),
        ("dmrs_sequence_initialization", 1),
        ("ul_sch_indicator", 1),
    ]
    assert payload.bits == (
        0,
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
        1,
        0,
        1,
        0,
        0,
        1,
        1,
        1,
    )


def test_dci01_explicit_optional_widths_preserve_spec_order() -> None:
    widths = Dci01Widths(
        bwp_size_rb=52,
        carrier_indicator_width=3,
        ul_sul_indicator_width=1,
        bwp_indicator_width=2,
        second_downlink_assignment_index_width=2,
        srs_resource_indicator_width=4,
        precoding_information_and_layers_width=6,
        csi_request_width=6,
        cbg_transmission_information_width=4,
        ptrs_dmrs_association_width=2,
        beta_offset_indicator_width=2,
    )
    payload = encode_dci(Dci01(widths=widths))

    assert [field.name for field in payload.fields] == [
        "carrier_indicator",
        "ul_sul_indicator",
        "identifier",
        "bandwidth_part_indicator",
        "frequency_domain_resources",
        "time_domain_resources",
        "frequency_hopping_flag",
        "modulation_coding",
        "new_data_indicator",
        "redundancy_version",
        "harq_process_number",
        "first_downlink_assignment_index",
        "second_downlink_assignment_index",
        "tpc_command",
        "srs_resource_indicator",
        "precoding_information_and_layers",
        "antenna_ports",
        "srs_request",
        "csi_request",
        "cbg_transmission_information",
        "ptrs_dmrs_association",
        "beta_offset_indicator",
        "dmrs_sequence_initialization",
        "ul_sch_indicator",
    ]


def test_dci01_nonzero_absent_field_is_rejected() -> None:
    message = Dci01(
        widths=Dci01Widths(bwp_size_rb=52, csi_request_width=0),
        csi_request=1,
    )
    with pytest.raises(ValueError, match="absent field csi_request"):
        encode_dci(message)


@pytest.mark.parametrize(
    "changes",
    [
        {"carrier_indicator_width": 2},
        {"harq_process_number_width": 3},
        {"first_downlink_assignment_index_width": 0},
        {"antenna_ports_width": 1},
        {"srs_request_width": 1},
        {"cbg_transmission_information_width": 3},
    ],
)
def test_dci01_rejects_invalid_fixed_or_enumerated_widths(
    changes: dict[str, int],
) -> None:
    with pytest.raises(ValueError, match="width"):
        Dci01Widths(bwp_size_rb=52, **changes)


def test_payload_fingerprint_is_deterministic_and_payload_sensitive() -> None:
    first = encode_dci(Dci00(bwp_size_rb=10, modulation_coding=1))
    repeated = encode_dci(Dci00(bwp_size_rb=10, modulation_coding=1))
    changed = encode_dci(Dci00(bwp_size_rb=10, modulation_coding=2))

    assert first.fingerprint == repeated.fingerprint
    assert first.fingerprint != changed.fingerprint


def test_messages_widths_and_payloads_are_immutable() -> None:
    widths = Dci01Widths(bwp_size_rb=10)
    message = Dci01(widths=widths)
    payload = encode_dci(message)

    with pytest.raises(FrozenInstanceError):
        widths.csi_request_width = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        message.modulation_coding = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        payload.bits = (1,)  # type: ignore[misc]


def test_preencoded_payload_normalizes_sequence_members_to_immutable_tuples() -> None:
    encoded = encode_dci(Dci00(bwp_size_rb=10, modulation_coding=1))

    rebuilt = DciPayload(
        bits=list(encoded.bits),  # type: ignore[arg-type]
        dci_format=encoded.dci_format,
        natural_width=encoded.natural_width,
        aligned_width=encoded.aligned_width,
        fields=list(encoded.fields),  # type: ignore[arg-type]
        fingerprint=encoded.fingerprint,
    )

    assert isinstance(rebuilt.bits, tuple)
    assert isinstance(rebuilt.fields, tuple)
    assert rebuilt == encoded


def test_preencoded_payload_rejects_nonzero_alignment_padding() -> None:
    encoded = encode_dci(Dci00(bwp_size_rb=10, modulation_coding=1, aligned_width=32))
    changed = (
        encoded.bits[: encoded.natural_width]
        + (1,)
        + encoded.bits[encoded.natural_width + 1 :]
    )

    with pytest.raises(ValueError, match="padding bits must be zero"):
        replace(encoded, bits=changed)


def test_preencoded_payload_rejects_fingerprint_that_does_not_match_content() -> None:
    encoded = encode_dci(Dci00(bwp_size_rb=10, modulation_coding=1))
    changed = encoded.bits[:12] + (1 - encoded.bits[12],) + encoded.bits[13:]

    with pytest.raises(ValueError, match="fingerprint does not match"):
        replace(encoded, bits=changed)
