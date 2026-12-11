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

"""Channel-neutral contracts for every modeled DU/RU signal crossing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import torch

from aerial_lls.runtime import PlanSignature, ResultLease


class TransferMode(str, Enum):
    TRANSPORTED = "transported"
    LOGICAL_IDENTITY = "logical_identity"
    FREQUENCY_DOMAIN_BYPASS = "frequency_domain_bypass"


class PlaneKind(str, Enum):
    LAYER = "layer"
    DU_PORT = "du_port"
    RU_PORT = "ru_port"


class ContentKind(str, Enum):
    USER = "user"
    CONTROL = "control"
    REFERENCE = "reference"
    BEAMFORMING = "beamforming"
    PRACH = "prach"


@dataclass(frozen=True, slots=True)
class CompressionProfile:
    method: Literal["none", "bfp", "modulation", "fixed_point"] = "none"
    algorithm_version: int = 1
    bit_width: int | None = None
    grouping: Literal["none", "block", "prb"] = "none"
    exponent_representation: str = "none"
    scale_representation: str = "none"
    rounding: str = "none"
    saturation: str = "none"
    original_dtype: str | None = None

    def __post_init__(self) -> None:
        if self.method == "none" and self.bit_width is not None:
            raise ValueError("uncompressed transfer cannot declare a bit width")
        if self.method != "none" and (self.bit_width is None or self.bit_width < 1):
            raise ValueError("compressed transfer requires a positive bit width")
        if self.algorithm_version < 1:
            raise ValueError("compression algorithm version must be positive")
        if self.method == "none" and self.grouping != "none":
            raise ValueError("uncompressed transfer cannot declare grouping")


@dataclass(frozen=True, slots=True)
class BeamformingMetadata:
    weight_set_id: str
    version: int
    prg_size: int
    layer_count: int
    port_count: int
    normalization: str
    application_owner: Literal["phy_du", "phy_ru"]

    def __post_init__(self) -> None:
        if not self.weight_set_id or not self.normalization:
            raise ValueError("beamforming identity and normalization are required")
        if min(self.version, self.prg_size, self.layer_count, self.port_count) < 1:
            raise ValueError("beamforming dimensions and version must be positive")


@dataclass(frozen=True, slots=True)
class FronthaulSection:
    section_id: int
    start_prb: int
    prb_count: int
    start_symbol: int = 0
    symbol_count: int = 1

    def __post_init__(self) -> None:
        if min(self.section_id, self.start_prb, self.start_symbol) < 0:
            raise ValueError("fronthaul section indices must be nonnegative")
        if self.prb_count < 1 or self.symbol_count < 1:
            raise ValueError("fronthaul section extents must be positive")


@dataclass(frozen=True, slots=True)
class FronthaulEndpointBinding:
    """Resolved DU/RU endpoint route accepted by a transfer consumer."""

    association_id: str
    du_endpoint_id: str
    ru_endpoint_id: str
    cell_id: str
    split_profile_name: str = "logical_fd_du_port"
    split_profile_version: int = 1

    def __post_init__(self) -> None:
        if not all(
            (
                self.association_id,
                self.du_endpoint_id,
                self.ru_endpoint_id,
                self.cell_id,
                self.split_profile_name,
            )
        ):
            raise ValueError("fronthaul endpoint binding identities must not be empty")
        if self.split_profile_version < 1:
            raise ValueError("fronthaul endpoint binding version must be positive")


def _validate_fronthaul_payload_layout(transfer: FronthaulTransfer) -> None:
    """Validate tensor axes, representation and the compressed payload dtype."""
    if not transfer.axes or len(transfer.axes) != transfer.tensor.ndim:
        raise ValueError("fronthaul axes do not match tensor rank")
    if len(set(transfer.axes)) != len(transfer.axes) or any(
        (not value for value in transfer.axes)
    ):
        raise ValueError("fronthaul axes must be unique and nonempty")
    if transfer.representation == "complex" and (not transfer.tensor.is_complex()):
        raise ValueError("complex fronthaul representation requires a complex tensor")
    if transfer.representation == "packed" and transfer.tensor.is_complex():
        raise ValueError(
            "packed fronthaul representation requires a non-complex tensor"
        )
    if (
        transfer.compression.method != "none"
        and transfer.compression.original_dtype is None
    ):
        raise ValueError("compressed transfer requires its original dtype")


@dataclass(frozen=True, slots=True)
class FronthaulTransfer:
    """Immutable zero-copy envelope for one DU/RU signal product.

    The tensor remains owned by its prepared plan or result lease.  The
    envelope records transport semantics and provenance without copying or
    changing the numerical payload.
    """

    tensor: torch.Tensor
    association_id: str
    source_endpoint_id: str
    destination_endpoint_id: str
    direction: Literal["ul", "dl"]
    mode: TransferMode
    plane: PlaneKind
    axes: tuple[str, ...]
    session_id: str = "session-0"
    cell_id: str = "cell-0"
    carrier_id: str = "carrier-0"
    numerology: int = 0
    frame: int = 0
    absolute_slot: int = 0
    symbol: int | None = None
    representation: Literal["complex", "packed"] = "complex"
    content: ContentKind = ContentKind.USER
    sections: tuple[FronthaulSection, ...] = ()
    compression: CompressionProfile = CompressionProfile()
    beamforming: BeamformingMetadata | None = None
    sequence_id: int = 0
    fragment_index: int = 0
    fragment_count: int = 1
    missing_section_policy: Literal["error", "zero_fill"] = "error"
    split_profile_name: str = "logical_fd_du_port"
    split_profile_version: int = 1
    source_signature: PlanSignature | None = None
    lease: ResultLease | None = None
    schema: str = "lls.fronthaul-transfer.v2"

    def __post_init__(self) -> None:
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError("fronthaul transfer requires a tensor payload")
        if not all(
            (
                self.association_id,
                self.source_endpoint_id,
                self.destination_endpoint_id,
                self.split_profile_name,
                self.session_id,
                self.cell_id,
                self.carrier_id,
            )
        ):
            raise ValueError("fronthaul transfer identities must not be empty")
        if self.direction not in ("ul", "dl"):
            raise ValueError("fronthaul direction must be 'ul' or 'dl'")
        if (
            self.numerology < 0
            or self.frame < 0
            or self.absolute_slot < 0
            or (self.symbol is not None and self.symbol < 0)
        ):
            raise ValueError("fronthaul time indices must be nonnegative")
        if (
            self.fragment_count < 1
            or not 0 <= self.fragment_index < self.fragment_count
        ):
            raise ValueError("fronthaul fragment identity is invalid")
        if self.split_profile_version < 1:
            raise ValueError("fronthaul split-profile version must be positive")
        _validate_fronthaul_payload_layout(self)
        if self.mode != TransferMode.TRANSPORTED and self.fragment_count != 1:
            raise ValueError("logical/bypass transfers cannot be fragmented")

    @property
    def receive_grid(self) -> torch.Tensor:
        """Compatibility spelling used by existing channel stage views."""

        return self.tensor

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.tensor.shape)

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(self.tensor.stride())

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor.dtype

    @property
    def slot(self) -> int:
        """Compatibility spelling for the absolute slot identifier."""

        return self.absolute_slot

    @property
    def source_signature_sha256(self) -> str | None:
        return self.source_signature.cache_key if self.source_signature else None

    def assert_valid(self) -> None:
        if self.lease is not None:
            self.lease.assert_valid()

    def validate_for(self, binding: FronthaulEndpointBinding) -> None:
        """Fail closed at the consuming endpoint before tensor access."""

        self.assert_valid()
        source, destination = (
            (binding.ru_endpoint_id, binding.du_endpoint_id)
            if self.direction == "ul"
            else (binding.du_endpoint_id, binding.ru_endpoint_id)
        )
        if (
            self.association_id != binding.association_id
            or self.source_endpoint_id != source
            or self.destination_endpoint_id != destination
            or self.cell_id != binding.cell_id
        ):
            raise ValueError("fronthaul transfer does not match its resolved endpoints")
        if (
            self.split_profile_name != binding.split_profile_name
            or self.split_profile_version != binding.split_profile_version
        ):
            raise ValueError("fronthaul transfer split profile does not match endpoint")
        axis_sizes = dict(zip(self.axes, self.shape, strict=True))
        for section in self.sections:
            if "subcarrier" in axis_sizes and (
                (section.start_prb + section.prb_count) * 12 > axis_sizes["subcarrier"]
            ):
                raise ValueError("fronthaul section exceeds the subcarrier plane")
            if "symbol" in axis_sizes and (
                section.start_symbol + section.symbol_count > axis_sizes["symbol"]
            ):
                raise ValueError("fronthaul section exceeds the symbol plane")

    @classmethod
    def logical_identity(
        cls,
        tensor: torch.Tensor,
        *,
        direction: Literal["ul", "dl"],
        association_id: str = "fh-du-0-ru-0",
        source_endpoint_id: str | None = None,
        destination_endpoint_id: str | None = None,
        plane: PlaneKind | None = None,
        content: ContentKind = ContentKind.USER,
        axes: tuple[str, ...],
        slot: int = 0,
        mode: TransferMode = TransferMode.LOGICAL_IDENTITY,
        source_signature: PlanSignature | None = None,
        lease: ResultLease | None = None,
    ) -> "FronthaulTransfer":
        source = source_endpoint_id or ("ru-0" if direction == "ul" else "du-0")
        destination = destination_endpoint_id or (
            "du-0" if direction == "ul" else "ru-0"
        )
        return cls(
            tensor=tensor,
            association_id=association_id,
            source_endpoint_id=source,
            destination_endpoint_id=destination,
            direction=direction,
            mode=mode,
            plane=plane
            or (PlaneKind.RU_PORT if direction == "ul" else PlaneKind.DU_PORT),
            axes=axes,
            content=content,
            absolute_slot=slot,
            source_signature=source_signature,
            lease=lease,
        )


__all__ = [
    "BeamformingMetadata",
    "CompressionProfile",
    "ContentKind",
    "FronthaulSection",
    "FronthaulEndpointBinding",
    "FronthaulTransfer",
    "PlaneKind",
    "TransferMode",
]
