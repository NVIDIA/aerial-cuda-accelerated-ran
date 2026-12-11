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

"""Immutable semantic messages for group-common DCI formats 2_0--2_5."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import ClassVar

from .model import DciFormat


def _normalize_widths(values: object) -> tuple[int, ...]:
    try:
        widths = tuple(operator.index(value) for value in values)  # type: ignore[union-attr]
    except TypeError as exc:
        raise TypeError("block_widths must be an iterable of integers") from exc
    if not widths:
        raise ValueError("block_widths must be non-empty")
    if any(width < 0 for width in widths):
        raise ValueError("block_widths must be non-negative")
    return widths


def _normalize_values(
    values: object, *, block_count: int, name: str
) -> tuple[int, ...]:
    try:
        normalized = tuple(operator.index(value) for value in values)  # type: ignore[union-attr]
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of integers") from exc
    if not normalized:
        return (0,) * block_count
    if len(normalized) != block_count:
        raise ValueError(f"{name} length must match block_widths length")
    return normalized


def _simple_fields(
    *, widths: tuple[int, ...], values: tuple[int, ...], stem: str
) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (f"{stem}_{index}", width, value)
        for index, (width, value) in enumerate(zip(widths, values, strict=True), 1)
    )


@dataclass(frozen=True, slots=True)
class Dci20:
    """DCI 2_0 slot-format indications."""

    block_widths: tuple[int, ...]
    slot_format_indicators: tuple[int, ...] = ()
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_2_0

    def __post_init__(self) -> None:
        widths = _normalize_widths(self.block_widths)
        values = _normalize_values(
            self.slot_format_indicators,
            block_count=len(widths),
            name="slot_format_indicators",
        )
        object.__setattr__(self, "block_widths", widths)
        object.__setattr__(self, "slot_format_indicators", values)

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return _simple_fields(
            widths=self.block_widths,
            values=self.slot_format_indicators,
            stem="slot_format_indicator",
        )


@dataclass(frozen=True, slots=True)
class Dci21:
    """DCI 2_1 downlink pre-emption indications."""

    block_widths: tuple[int, ...]
    preemption_indications: tuple[int, ...] = ()
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_2_1

    def __post_init__(self) -> None:
        widths = _normalize_widths(self.block_widths)
        values = _normalize_values(
            self.preemption_indications,
            block_count=len(widths),
            name="preemption_indications",
        )
        object.__setattr__(self, "block_widths", widths)
        object.__setattr__(self, "preemption_indications", values)

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return _simple_fields(
            widths=self.block_widths,
            values=self.preemption_indications,
            stem="preemption_indication",
        )


@dataclass(frozen=True, slots=True)
class Dci22Block:
    """One UE power-control block in DCI 2_2."""

    closed_loop_indicator: int | None = None
    tpc_command: int = 0


@dataclass(frozen=True, slots=True)
class Dci22:
    """DCI 2_2 group power-control commands."""

    blocks: tuple[Dci22Block, ...]
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_2_2

    def __post_init__(self) -> None:
        blocks = tuple(self.blocks)
        if not blocks:
            raise ValueError("blocks must be non-empty")
        if any(not isinstance(block, Dci22Block) for block in blocks):
            raise TypeError("blocks must contain only Dci22Block values")
        object.__setattr__(self, "blocks", blocks)

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        fields: list[tuple[str, int, int]] = []
        for index, block in enumerate(self.blocks, 1):
            fields.append(
                (
                    f"closed_loop_indicator_{index}",
                    0 if block.closed_loop_indicator is None else 1,
                    0
                    if block.closed_loop_indicator is None
                    else block.closed_loop_indicator,
                )
            )
            fields.append((f"tpc_command_{index}", 2, block.tpc_command))
        return tuple(fields)


@dataclass(frozen=True, slots=True)
class Dci23Block:
    """One UE SRS request and power-control block in DCI 2_3."""

    srs_request: int | None = None
    tpc_command: int = 0


@dataclass(frozen=True, slots=True)
class Dci23:
    """DCI 2_3 group SRS requests and power-control commands."""

    blocks: tuple[Dci23Block, ...]
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_2_3

    def __post_init__(self) -> None:
        blocks = tuple(self.blocks)
        if not blocks:
            raise ValueError("blocks must be non-empty")
        if any(not isinstance(block, Dci23Block) for block in blocks):
            raise TypeError("blocks must contain only Dci23Block values")
        object.__setattr__(self, "blocks", blocks)

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        fields: list[tuple[str, int, int]] = []
        for index, block in enumerate(self.blocks, 1):
            fields.append(
                (
                    f"srs_request_{index}",
                    0 if block.srs_request is None else 2,
                    0 if block.srs_request is None else block.srs_request,
                )
            )
            fields.append((f"tpc_command_{index}", 2, block.tpc_command))
        return tuple(fields)


@dataclass(frozen=True, slots=True)
class Dci24:
    """DCI 2_4 uplink cancellation indications."""

    block_widths: tuple[int, ...]
    cancellation_indications: tuple[int, ...] = ()
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_2_4

    def __post_init__(self) -> None:
        widths = _normalize_widths(self.block_widths)
        values = _normalize_values(
            self.cancellation_indications,
            block_count=len(widths),
            name="cancellation_indications",
        )
        object.__setattr__(self, "block_widths", widths)
        object.__setattr__(self, "cancellation_indications", values)

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return _simple_fields(
            widths=self.block_widths,
            values=self.cancellation_indications,
            stem="cancellation_indication",
        )


@dataclass(frozen=True, slots=True)
class Dci25:
    """DCI 2_5 IAB availability indications."""

    block_widths: tuple[int, ...]
    availability_indicators: tuple[int, ...] = ()
    aligned_width: int | None = None

    dci_format: ClassVar[DciFormat] = DciFormat.FORMAT_2_5

    def __post_init__(self) -> None:
        widths = _normalize_widths(self.block_widths)
        values = _normalize_values(
            self.availability_indicators,
            block_count=len(widths),
            name="availability_indicators",
        )
        object.__setattr__(self, "block_widths", widths)
        object.__setattr__(self, "availability_indicators", values)

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]:
        return _simple_fields(
            widths=self.block_widths,
            values=self.availability_indicators,
            stem="availability_indicator",
        )


__all__ = [
    "Dci20",
    "Dci21",
    "Dci22",
    "Dci22Block",
    "Dci23",
    "Dci23Block",
    "Dci24",
    "Dci25",
]
