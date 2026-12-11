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

"""Shared semantic DCI packing and alignment."""

from __future__ import annotations

import operator

from .model import (
    DciField,
    DciFormat,
    DciMessage,
    DciPayload,
    _payload_fingerprint,
)


def _integer(value: object, *, label: str) -> int:
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{label} must be an integer") from exc


def _pack_unsigned(value: object, width: object, *, name: str) -> tuple[int, ...]:
    normalized_width = _integer(width, label=f"{name} width")
    normalized_value = _integer(value, label=name)
    if normalized_width < 0:
        raise ValueError(f"{name} width must be non-negative")
    if normalized_value < 0:
        raise ValueError(f"{name} must be non-negative")
    if normalized_width == 0:
        if normalized_value != 0:
            raise ValueError(f"absent field {name} must be zero")
        return ()
    if normalized_value >= 1 << normalized_width:
        raise ValueError(
            f"{name} value {normalized_value} does not fit in {normalized_width} bits"
        )
    return tuple(
        (normalized_value >> shift) & 1 for shift in range(normalized_width - 1, -1, -1)
    )


def bwp_riv_width(bwp_size_rb: object) -> int:
    """Return the TS 38.212 type-1 RIV field width for a BWP size.

    Args:
        bwp_size_rb: Number of resource blocks in the bandwidth part.

    Returns:
        Number of bits required to encode every valid type-1 RIV.

    Raises:
        TypeError: If ``bwp_size_rb`` is not an integer.
        ValueError: If ``bwp_size_rb`` is less than one.

    Examples:
        >>> bwp_riv_width(52)
        11
    """

    size = _integer(bwp_size_rb, label="bwp_size_rb")
    if size < 1:
        raise ValueError("bwp_size_rb must contain at least one resource block")
    allocation_count = size * (size + 1) // 2
    return (allocation_count - 1).bit_length()


def encode_dci(message: DciMessage) -> DciPayload:
    """Validate and encode a supported semantic DCI message MSB-first.

    Args:
        message: A supported semantic DCI message.

    Returns:
        Immutable encoded bits, field metadata, widths, and cache identity.

    Raises:
        TypeError: If ``message`` does not implement :class:`DciMessage` or a
            field value is not an integer.
        ValueError: If the format, field layout, value range, or requested
            alignment is invalid.

    Examples:
        >>> payload = encode_dci(message)  # doctest: +SKIP
        >>> payload.dci_format.value  # doctest: +SKIP
        '0_0'
    """

    if not isinstance(message, DciMessage):
        raise TypeError("message must implement the DciMessage protocol")

    try:
        dci_format = DciFormat(message.dci_format)
    except ValueError as exc:
        raise ValueError(f"unsupported DCI format {message.dci_format!r}") from exc

    bits: list[int] = []
    fields: list[DciField] = []
    seen_names: set[str] = set()
    for name, width, value in message._dci_fields():
        if not name or name in seen_names:
            raise ValueError(f"DCI field name must be unique and non-empty: {name!r}")
        seen_names.add(name)
        packed = _pack_unsigned(value, width, name=name)
        if packed:
            fields.append(DciField(name=name, offset=len(bits), width=len(packed)))
            bits.extend(packed)

    natural_width = len(bits)
    requested_width = message.aligned_width
    if requested_width is None:
        aligned_width = natural_width
    else:
        aligned_width = _integer(requested_width, label="aligned_width")
        if aligned_width < natural_width:
            raise ValueError("aligned_width must be at least the natural width")
        bits.extend([0] * (aligned_width - natural_width))

    immutable_bits = tuple(bits)
    immutable_fields = tuple(fields)
    fingerprint = _payload_fingerprint(
        bits=immutable_bits,
        dci_format=dci_format,
        natural_width=natural_width,
        aligned_width=aligned_width,
        fields=immutable_fields,
    )
    return DciPayload(
        bits=immutable_bits,
        dci_format=dci_format,
        natural_width=natural_width,
        aligned_width=aligned_width,
        fields=immutable_fields,
        fingerprint=fingerprint,
    )


__all__ = ["bwp_riv_width", "encode_dci"]
