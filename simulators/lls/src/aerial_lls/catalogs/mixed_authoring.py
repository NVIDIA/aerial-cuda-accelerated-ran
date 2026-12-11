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

"""Compact authored mixed-case identity and isolated base resolution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, TypeVar

from aerial_lls.runtime import (
    AuthoredGentvConfiguration,
    ConfigurationOverride,
    ResolvedGentvConfiguration,
)

RowT = TypeVar("RowT")


@dataclass(frozen=True, slots=True)
class MixedAuthoredCase(Generic[RowT]):
    """Compact row/base/override description independent of numerical leaves."""

    direction: str
    case_id: int
    row: RowT
    configuration_base: str
    ordered_overrides: tuple[ConfigurationOverride, ...] = ()
    resolver_version: int = 1
    schema: str = "lls.mixed-authored-case.v1"

    def __post_init__(self) -> None:
        if self.direction not in {"dlmix", "ulmix"}:
            raise ValueError("mixed authored direction must be dlmix or ulmix")
        if self.case_id < 0 or not self.configuration_base:
            raise ValueError("mixed authored case identity is invalid")

    @property
    def resolved(self) -> ResolvedGentvConfiguration[object]:
        """Resolve the MATLAB-derived Python configuration branches live."""

        # Reuse only a current-process, runtime-derived base. Every consumer
        # receives an isolated copy so workflow overlays cannot mutate it.
        system = deepcopy(_live_system(self.direction, self.case_id))
        _apply_ordered_overrides(system, self.ordered_overrides)
        authored = AuthoredGentvConfiguration(
            family=self.direction,
            case_id=self.case_id,
            value=self.row,
            authored_source="mixed-cfg-row",
            authored_identity=self.configuration_base,
            ordered_overrides=self.ordered_overrides,
        )
        return authored.resolve(
            system,
            resolver=f"lls.catalogs.{self.direction}.resolve_authored_case",
            resolver_version=self.resolver_version,
        )


def mixed_authored_case(
    direction: str,
    case_id: int,
    row: RowT,
    *,
    ordered_overrides: tuple[ConfigurationOverride, ...] = (),
) -> MixedAuthoredCase[RowT]:
    """Construct the compact runtime catalog record for one CFG row."""

    name = str(direction).lower()
    return MixedAuthoredCase(
        name,
        int(case_id),
        row,
        configuration_base=f"lls.{name}.matlab-live.v1:{int(case_id)}",
        ordered_overrides=tuple(ordered_overrides),
    )


@lru_cache(maxsize=512)
def _live_system(direction: str, case_id: int) -> object:
    if direction == "dlmix":
        from aerial_lls.catalogs.mixed_downlink.config_catalog import build_system

        return build_system(case_id)
    from aerial_lls.catalogs.mixed_uplink.config_catalog import build_system

    return build_system(case_id)


def clear_mixed_resolution_cache() -> None:
    """Drop current-process live bases; primarily useful to isolation tests."""

    _live_system.cache_clear()


def _apply_ordered_overrides(
    root: object, overrides: tuple[ConfigurationOverride, ...]
) -> None:
    for override in overrides:
        target = root
        segments = override.path.split(".")
        for segment in segments[:-1]:
            target = (
                target[int(segment)] if segment.isdigit() else getattr(target, segment)
            )
        leaf = segments[-1]
        if leaf.isdigit():
            target[int(leaf)] = override.value
        else:
            setattr(target, leaf, override.value)


__all__ = [
    "MixedAuthoredCase",
    "clear_mixed_resolution_cache",
    "mixed_authored_case",
]
