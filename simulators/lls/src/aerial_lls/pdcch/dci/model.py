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

"""Immutable semantic DCI payload contracts."""

from __future__ import annotations

import hashlib
import json
import operator
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, SupportsIndex, cast, runtime_checkable


def _width(value: object, *, name: str) -> int:
    try:
        normalized = operator.index(cast(SupportsIndex, value))
    except TypeError as exc:
        raise TypeError(f"{name} width must be an integer") from exc
    if normalized < 0:
        raise ValueError(f"{name} width must be non-negative")
    return normalized


def _choice(value: object, choices: set[int], *, name: str) -> int:
    normalized = _width(value, name=name)
    if normalized not in choices:
        allowed = ", ".join(str(item) for item in sorted(choices))
        raise ValueError(f"{name} width must be one of {{{allowed}}}")
    return normalized


def _range(value: object, lower: int, upper: int, *, name: str) -> int:
    normalized = _width(value, name=name)
    if not lower <= normalized <= upper:
        raise ValueError(f"{name} width must be in [{lower}, {upper}]")
    return normalized


class DciFormat(str, Enum):
    """Supported TS 38.212 DCI formats."""

    FORMAT_0_0 = "0_0"
    FORMAT_0_1 = "0_1"
    FORMAT_1_0 = "1_0"
    FORMAT_1_1 = "1_1"
    FORMAT_2_0 = "2_0"
    FORMAT_2_1 = "2_1"
    FORMAT_2_2 = "2_2"
    FORMAT_2_3 = "2_3"
    FORMAT_2_4 = "2_4"
    FORMAT_2_5 = "2_5"


def _payload_fingerprint(
    *,
    bits: tuple[int, ...],
    dci_format: DciFormat,
    natural_width: int,
    aligned_width: int,
    fields: tuple[DciField, ...],
) -> str:
    identity = {
        "schema": 1,
        "format": dci_format.value,
        "natural_width": natural_width,
        "aligned_width": aligned_width,
        "fields": [
            {"name": item.name, "offset": item.offset, "width": item.width}
            for item in fields
        ],
        "bits": bits,
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class DciField:
    """One present field's location in an encoded DCI payload."""

    name: str
    offset: int
    width: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("DCI field name must be non-empty")
        if self.offset < 0:
            raise ValueError("DCI field offset must be non-negative")
        if self.width <= 0:
            raise ValueError("present DCI field width must be positive")


@dataclass(frozen=True, slots=True)
class DciPayload:
    """A validated encoded DCI payload and its deterministic identity."""

    bits: tuple[int, ...]
    dci_format: DciFormat
    natural_width: int
    aligned_width: int
    fields: tuple[DciField, ...]
    fingerprint: str

    def __post_init__(self) -> None:
        try:
            bits = tuple(operator.index(bit) for bit in self.bits)
        except TypeError as exc:
            raise TypeError("DCI payload bits must be an iterable of integers") from exc
        try:
            fields = tuple(self.fields)
        except TypeError as exc:
            raise TypeError(
                "DCI fields must be an iterable of DciField values"
            ) from exc
        if any(not isinstance(item, DciField) for item in fields):
            raise TypeError("DCI fields must contain only DciField values")
        try:
            natural_width = operator.index(self.natural_width)
            aligned_width = operator.index(self.aligned_width)
        except TypeError as exc:
            raise TypeError("DCI widths must be integers") from exc
        dci_format = DciFormat(self.dci_format)

        object.__setattr__(self, "bits", bits)
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "natural_width", natural_width)
        object.__setattr__(self, "aligned_width", aligned_width)
        object.__setattr__(self, "dci_format", dci_format)

        if len(bits) != aligned_width:
            raise ValueError("DCI bits length must equal aligned width")
        if natural_width < 0:
            raise ValueError("DCI natural width must be non-negative")
        if aligned_width < natural_width:
            raise ValueError("DCI aligned width must be at least the natural width")
        if any(bit not in (0, 1) for bit in bits):
            raise ValueError("DCI payload bits must contain only zero or one")
        if any(bits[natural_width:]):
            raise ValueError("DCI alignment padding bits must be zero")
        expected_offset = 0
        for item in fields:
            if item.offset != expected_offset:
                raise ValueError("DCI field offsets must be contiguous and ordered")
            expected_offset += item.width
        if expected_offset != natural_width:
            raise ValueError("DCI field widths must equal the natural width")
        if (
            not isinstance(self.fingerprint, str)
            or len(self.fingerprint) != 64
            or any(digit not in "0123456789abcdef" for digit in self.fingerprint)
        ):
            raise ValueError("DCI fingerprint must be a lowercase SHA-256 digest")
        if self.fingerprint != _payload_fingerprint(
            bits=bits,
            dci_format=dci_format,
            natural_width=natural_width,
            aligned_width=aligned_width,
            fields=fields,
        ):
            raise ValueError("DCI fingerprint does not match payload content")


@runtime_checkable
class DciMessage(Protocol):
    """Structural protocol implemented by supported semantic DCI messages."""

    @property
    def dci_format(self) -> DciFormat: ...

    @property
    def aligned_width(self) -> int | None: ...

    def _dci_fields(self) -> tuple[tuple[str, int, int], ...]: ...


__all__ = ["DciField", "DciFormat", "DciMessage", "DciPayload"]
