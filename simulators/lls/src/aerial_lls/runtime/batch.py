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

"""First-class, named batch axes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from itertools import product
from operator import mul
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class BatchAxes:
    """Ordered names and sizes for case/frame/slot/SNR-style dimensions."""

    axes: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        names: set[str] = set()
        for name, size in self.axes:
            if not name:
                raise ValueError("batch axis names must not be empty")
            if name in names:
                raise ValueError(f"duplicate batch axis: {name!r}")
            if int(size) < 1:
                raise ValueError(f"batch axis {name!r} must have positive size")
            names.add(name)

    @classmethod
    def from_mapping(cls, axes: Mapping[str, int]) -> BatchAxes:
        return cls(tuple((name, int(size)) for name, size in axes.items()))

    @classmethod
    def from_pairs(cls, axes: Iterable[tuple[str, int]]) -> BatchAxes:
        return cls(tuple((name, int(size)) for name, size in axes))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.axes)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(size for _, size in self.axes)

    @property
    def numel(self) -> int:
        return reduce(mul, self.shape, 1)

    def size(self, name: str) -> int:
        for axis_name, size in self.axes:
            if axis_name == name:
                return size
        raise KeyError(name)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def to_dict(self) -> dict[str, int]:
        return dict(self.axes)


@dataclass(frozen=True, slots=True)
class BatchSpec:
    """Immutable named values for serial-equivalent sweep expansion."""

    values: tuple[tuple[str, tuple[object, ...]], ...] = ()

    def __post_init__(self) -> None:
        names: set[str] = set()
        for name, values in self.values:
            if not name or name in names:
                raise ValueError("batch dimensions require unique non-empty names")
            if not values:
                raise ValueError(f"batch dimension {name!r} must not be empty")
            names.add(name)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Sequence[object]]) -> "BatchSpec":
        return cls(tuple((name, tuple(items)) for name, items in values.items()))

    @property
    def axes(self) -> BatchAxes:
        return BatchAxes(tuple((name, len(values)) for name, values in self.values))


@dataclass(frozen=True, slots=True)
class BatchLane:
    serial_index: int
    coordinates: tuple[int, ...]
    values: tuple[tuple[str, object], ...]

    def value(self, name: str) -> object:
        return dict(self.values)[name]


@dataclass(frozen=True, slots=True)
class BatchLayout:
    axes: BatchAxes
    lanes: tuple[BatchLane, ...]

    @classmethod
    def serial(cls) -> "BatchLayout":
        return cls(BatchAxes(), (BatchLane(0, (), ()),))

    @classmethod
    def expand(cls, spec: BatchSpec) -> "BatchLayout":
        names = tuple(name for name, _ in spec.values)
        dimensions = tuple(values for _, values in spec.values)
        if not dimensions:
            return cls.serial()
        lanes = tuple(
            BatchLane(
                serial_index=index,
                coordinates=coordinates,
                values=tuple(
                    (name, dimensions[axis][coordinate])
                    for axis, (name, coordinate) in enumerate(
                        zip(names, coordinates, strict=True)
                    )
                ),
            )
            for index, coordinates in enumerate(
                product(*(range(len(values)) for values in dimensions))
            )
        )
        return cls(spec.axes, lanes)

    def to_dict(self) -> dict[str, object]:
        return {
            "axes": self.axes.to_dict(),
            "lanes": [
                {
                    "serial_index": lane.serial_index,
                    "coordinates": lane.coordinates,
                    "values": dict(lane.values),
                }
                for lane in self.lanes
            ],
        }
