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

"""Channel-neutral simulation topology and radio-link authoring objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _positive(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive built-in integer")
    return value


@dataclass(frozen=True, slots=True)
class Ue:
    id: str
    antennas: int

    def __post_init__(self) -> None:
        _identifier(self.id, "UE id")
        _positive(self.antennas, "UE antennas")


@dataclass(frozen=True, slots=True)
class Cell:
    id: str
    numerology: int
    physical_cell_id: int
    grid_size_rb: int

    def __post_init__(self) -> None:
        _identifier(self.id, "cell id")
        if type(self.numerology) is not int or self.numerology < 0:
            raise ValueError("cell numerology must be a nonnegative integer")
        if (
            type(self.physical_cell_id) is not int
            or not 0 <= self.physical_cell_id <= 1007
        ):
            raise ValueError("physical_cell_id must be in 0..1007")
        _positive(self.grid_size_rb, "cell grid_size_rb")


@dataclass(frozen=True, slots=True)
class Gnb:
    id: str
    antennas: int
    cells: tuple[Cell, ...]

    def __post_init__(self) -> None:
        _identifier(self.id, "gNB id")
        _positive(self.antennas, "gNB antennas")
        cells = tuple(self.cells)
        if not cells or len({cell.id for cell in cells}) != len(cells):
            raise ValueError("gNB requires uniquely identified cells")
        object.__setattr__(self, "cells", cells)


@dataclass(frozen=True, slots=True)
class Du:
    """Authoring identity for one DU control and slot-orchestration scope.

    The DU owns the listed cells and their scheduling/FAPI result boundary.  It
    intentionally does not own antenna ports, propagation, or PHY tensors.
    Those remain with :class:`RadioUnit`, radio-link, and numerical stage
    objects respectively.
    """

    id: str
    gnb_id: str
    cell_ids: tuple[str, ...]
    radio_unit_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.id, "DU id")
        _identifier(self.gnb_id, "DU gNB id")
        cell_ids = tuple(self.cell_ids)
        radio_unit_ids = tuple(self.radio_unit_ids)
        if not cell_ids or len(set(cell_ids)) != len(cell_ids):
            raise ValueError("DU requires unique cell identities")
        if len(set(radio_unit_ids)) != len(radio_unit_ids):
            raise ValueError("DU requires unique radio-unit identities")
        for cell_id in cell_ids:
            _identifier(cell_id, "DU cell id")
        for radio_unit_id in radio_unit_ids:
            _identifier(radio_unit_id, "DU radio-unit id")
        object.__setattr__(self, "cell_ids", cell_ids)
        object.__setattr__(self, "radio_unit_ids", radio_unit_ids)


@dataclass(frozen=True, slots=True)
class RadioUnit:
    id: str
    antennas: int
    cell_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier(self.id, "radio-unit id")
        _positive(self.antennas, "radio-unit antennas")
        cell_ids = tuple(self.cell_ids)
        if not cell_ids or len(set(cell_ids)) != len(cell_ids):
            raise ValueError("radio unit requires unique cell identities")
        for cell_id in cell_ids:
            _identifier(cell_id, "radio-unit cell id")
        object.__setattr__(self, "cell_ids", cell_ids)


def _link_identifier(value: str, ue_id: str, cell_id: str, radio_unit_id: str) -> str:
    if value:
        return _identifier(value, "radio-link id")
    return f"link-{ue_id}-{cell_id}-{radio_unit_id}"


@dataclass(frozen=True, slots=True)
class AwgnRadioLink:
    ue_id: str
    cell_id: str
    snr_db: float
    seed: int
    gain: float = 1.0
    cfo_hz: float = 0.0
    delay_seconds: float = 0.0
    id: str = ""
    radio_unit_id: str = "ru-0"
    model: Literal["awgn"] = "awgn"

    def __post_init__(self) -> None:
        _identifier(self.ue_id, "radio-link UE id")
        _identifier(self.cell_id, "radio-link cell id")
        _identifier(self.radio_unit_id, "radio-link radio-unit id")
        object.__setattr__(
            self,
            "id",
            _link_identifier(
                value=self.id,
                ue_id=self.ue_id,
                cell_id=self.cell_id,
                radio_unit_id=self.radio_unit_id,
            ),
        )
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("radio-link seed must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class TdlRadioLink:
    ue_id: str
    cell_id: str
    profile: str
    snr_db: float
    seed: int
    doppler_hz: float
    gain: float = 1.0
    cfo_hz: float = 0.0
    delay_seconds: float = 0.0
    id: str = ""
    radio_unit_id: str = "ru-0"
    model: Literal["tdl"] = "tdl"

    def __post_init__(self) -> None:
        _identifier(self.ue_id, "radio-link UE id")
        _identifier(self.cell_id, "radio-link cell id")
        _identifier(self.profile, "TDL profile")
        _identifier(self.radio_unit_id, "radio-link radio-unit id")
        object.__setattr__(
            self,
            "id",
            _link_identifier(
                value=self.id,
                ue_id=self.ue_id,
                cell_id=self.cell_id,
                radio_unit_id=self.radio_unit_id,
            ),
        )
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("radio-link seed must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class CdlRadioLink:
    ue_id: str
    cell_id: str
    profile: str
    snr_db: float
    seed: int
    doppler_hz: float
    delay_spread_seconds: float
    gain: float = 1.0
    cfo_hz: float = 0.0
    delay_seconds: float = 0.0
    id: str = ""
    radio_unit_id: str = "ru-0"
    model: Literal["cdl"] = "cdl"

    def __post_init__(self) -> None:
        _identifier(self.ue_id, "radio-link UE id")
        _identifier(self.cell_id, "radio-link cell id")
        _identifier(self.profile, "CDL profile")
        _identifier(self.radio_unit_id, "radio-link radio-unit id")
        object.__setattr__(
            self,
            "id",
            _link_identifier(
                value=self.id,
                ue_id=self.ue_id,
                cell_id=self.cell_id,
                radio_unit_id=self.radio_unit_id,
            ),
        )
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("radio-link seed must be a nonnegative integer")


RadioLink: TypeAlias = AwgnRadioLink | TdlRadioLink | CdlRadioLink


__all__ = [
    "AwgnRadioLink",
    "CdlRadioLink",
    "Cell",
    "Du",
    "Gnb",
    "RadioLink",
    "RadioUnit",
    "TdlRadioLink",
    "Ue",
]
