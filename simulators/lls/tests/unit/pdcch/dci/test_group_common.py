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

"""Semantic group-common DCI layout and per-block validation gates."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from aerial_lls.pdcch.dci.encode import encode_dci
from aerial_lls.pdcch.dci.group_common import (
    Dci20,
    Dci21,
    Dci22,
    Dci22Block,
    Dci23,
    Dci23Block,
    Dci24,
    Dci25,
)
from aerial_lls.pdcch.dci.model import DciFormat

_SIMPLE_FORMATS = [
    (Dci20, "slot_format_indicators", "slot_format_indicator", DciFormat.FORMAT_2_0),
    (Dci21, "preemption_indications", "preemption_indication", DciFormat.FORMAT_2_1),
    (
        Dci24,
        "cancellation_indications",
        "cancellation_indication",
        DciFormat.FORMAT_2_4,
    ),
    (Dci25, "availability_indicators", "availability_indicator", DciFormat.FORMAT_2_5),
]


@pytest.mark.parametrize(
    ("message_type", "value_name", "field_stem", "dci_format"),
    _SIMPLE_FORMATS,
)
def test_simple_group_common_formats_pack_literal_blocks_in_order(
    message_type, value_name: str, field_stem: str, dci_format: DciFormat
) -> None:
    message = message_type(block_widths=[3, 4], **{value_name: [5, 9]})
    payload = encode_dci(message)

    assert payload.bits == (1, 0, 1, 1, 0, 0, 1)
    assert payload.dci_format is dci_format
    assert payload.natural_width == payload.aligned_width == 7
    assert [(field.name, field.offset, field.width) for field in payload.fields] == [
        (f"{field_stem}_1", 0, 3),
        (f"{field_stem}_2", 3, 4),
    ]


@pytest.mark.parametrize(
    ("message_type", "value_name", "_field_stem", "_dci_format"),
    _SIMPLE_FORMATS,
)
def test_simple_group_common_defaults_and_normalizes_to_immutable_tuples(
    message_type, value_name: str, _field_stem: str, _dci_format: DciFormat
) -> None:
    message = message_type(block_widths=[3, 4])

    assert message.block_widths == (3, 4)
    assert getattr(message, value_name) == (0, 0)
    assert encode_dci(message).bits == (0,) * 7
    with pytest.raises(FrozenInstanceError):
        message.block_widths = (7,)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("message_type", "value_name", "_field_stem", "_dci_format"),
    _SIMPLE_FORMATS,
)
def test_simple_group_common_zero_width_block_does_not_shift_neighbour(
    message_type, value_name: str, _field_stem: str, _dci_format: DciFormat
) -> None:
    payload = encode_dci(message_type(block_widths=[0, 3], **{value_name: [0, 5]}))
    assert payload.bits == (1, 0, 1)
    assert [(field.name, field.offset) for field in payload.fields] == [
        (f"{_field_stem}_2", 0)
    ]


@pytest.mark.parametrize(
    ("message_type", "value_name", "_field_stem", "_dci_format"),
    _SIMPLE_FORMATS,
)
def test_simple_group_common_rejects_bad_block_shapes_and_values(
    message_type, value_name: str, _field_stem: str, _dci_format: DciFormat
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        message_type(block_widths=[])
    with pytest.raises(ValueError, match="non-negative"):
        message_type(block_widths=[3, -1])
    with pytest.raises(ValueError, match="must match"):
        message_type(block_widths=[3, 4], **{value_name: [1]})
    with pytest.raises(ValueError, match="does not fit"):
        encode_dci(message_type(block_widths=[3], **{value_name: [8]}))


def test_dci22_block_order_optional_field_and_multi_ue_concatenation() -> None:
    payload = encode_dci(
        Dci22(
            blocks=[
                Dci22Block(closed_loop_indicator=0, tpc_command=1),
                Dci22Block(closed_loop_indicator=1, tpc_command=2),
                Dci22Block(closed_loop_indicator=None, tpc_command=3),
            ]
        )
    )

    assert payload.bits == (0, 0, 1, 1, 1, 0, 1, 1)
    assert [(field.name, field.width) for field in payload.fields] == [
        ("closed_loop_indicator_1", 1),
        ("tpc_command_1", 2),
        ("closed_loop_indicator_2", 1),
        ("tpc_command_2", 2),
        ("tpc_command_3", 2),
    ]
    assert payload.dci_format is DciFormat.FORMAT_2_2


def test_dci23_block_order_optional_field_and_multi_ue_concatenation() -> None:
    payload = encode_dci(
        Dci23(
            blocks=[
                Dci23Block(srs_request=1, tpc_command=3),
                Dci23Block(srs_request=2, tpc_command=0),
                Dci23Block(srs_request=None, tpc_command=2),
            ]
        )
    )

    assert payload.bits == (0, 1, 1, 1, 1, 0, 0, 0, 1, 0)
    assert [(field.name, field.width) for field in payload.fields] == [
        ("srs_request_1", 2),
        ("tpc_command_1", 2),
        ("srs_request_2", 2),
        ("tpc_command_2", 2),
        ("tpc_command_3", 2),
    ]
    assert payload.dci_format is DciFormat.FORMAT_2_3


@pytest.mark.parametrize("message_type", [Dci22, Dci23])
def test_structured_group_common_formats_require_at_least_one_block(
    message_type,
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        message_type(blocks=[])


def test_dci22_and_dci23_reject_per_block_overflow() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        encode_dci(Dci22(blocks=[Dci22Block(closed_loop_indicator=2)]))
    with pytest.raises(ValueError, match="does not fit"):
        encode_dci(Dci22(blocks=[Dci22Block(tpc_command=4)]))
    with pytest.raises(ValueError, match="does not fit"):
        encode_dci(Dci23(blocks=[Dci23Block(srs_request=4)]))
    with pytest.raises(ValueError, match="does not fit"):
        encode_dci(Dci23(blocks=[Dci23Block(tpc_command=4)]))


def test_group_common_alignment_and_declared_width_agree() -> None:
    messages = [
        Dci20(block_widths=[3], slot_format_indicators=[5], aligned_width=8),
        Dci21(block_widths=[3], preemption_indications=[5], aligned_width=8),
        Dci22(blocks=[Dci22Block(tpc_command=1)], aligned_width=8),
        Dci23(blocks=[Dci23Block(tpc_command=1)], aligned_width=8),
        Dci24(block_widths=[3], cancellation_indications=[5], aligned_width=8),
        Dci25(block_widths=[3], availability_indicators=[5], aligned_width=8),
    ]

    for message in messages:
        payload = encode_dci(message)
        assert len(payload.bits) == payload.aligned_width == 8
        assert payload.bits[payload.natural_width :] == (0,) * (
            8 - payload.natural_width
        )


def test_structured_blocks_and_messages_are_immutable_tuples() -> None:
    block = Dci22Block(tpc_command=1)
    message = Dci22(blocks=[block])

    assert message.blocks == (block,)
    with pytest.raises(FrozenInstanceError):
        block.tpc_command = 2  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        message.blocks = ()  # type: ignore[misc]
