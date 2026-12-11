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

"""Resolve shared configuration and the selected scheduler's parameters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Literal

from ..shared._validation import require_int_at_least
from .baseline.config import BaselineParameters
from .greedy.config import GreedyParameters

__all__ = ["SCHEDULER_ALGORITHMS", "Scheduler", "resolve_scheduler"]

_REPORT_SOURCES = {"csirs", "srs", "perfect"}
_DIRECTIONS = {"dl", "ul"}
_PARAMETER_TYPES = {"greedy": GreedyParameters, "baseline": BaselineParameters}
SCHEDULER_ALGORITHMS = tuple(_PARAMETER_TYPES)
type SchedulerParameters = BaselineParameters | GreedyParameters


def _resolve_parameters(
    algorithm: str, values: Mapping[str, object] | SchedulerParameters | None
) -> SchedulerParameters:
    """Validate and freeze only the selected policy's tuning values."""
    if algorithm not in _PARAMETER_TYPES:
        raise ValueError(
            f"unsupported scheduler algorithm {algorithm!r}; "
            f"expected one of {list(SCHEDULER_ALGORITHMS)}"
        )
    parameter_type = _PARAMETER_TYPES[algorithm]
    if isinstance(values, parameter_type):
        return values
    if values is None:
        return parameter_type()
    if not isinstance(values, Mapping):
        raise TypeError(f"parameters for scheduler {algorithm!r} must be a mapping")
    return replace(parameter_type(), **values)


@dataclass(frozen=True, init=False)
class Scheduler:
    """Shared scheduler settings and one resolved, immutable policy record.

    Python callers supply ``parameters`` as a mapping of the selected policy's
    tuning values. Construction validates and copies those values into its
    owning schema. Omitting them selects that policy's defaults. See the
    scheduler guide for supported settings.

    Args:
        algorithm: ``"greedy"`` or ``"baseline"``.
        allocation_size_rbs: Positive physical PRBs per nominal allocation.
        max_mu_ues: Maximum UEs sharing one frequency allocation.
        num_threads: Per-cell worker count; zero selects the runtime default.
        dl_report_source: Downlink feedback source, or ``None`` for automatic
            selection from the available reports.
        ul_report_source: Uplink feedback source, or ``None`` for automatic selection.
        parameters: Selected policy's settings as a mapping or its immutable
            parameter record; ``None`` uses that policy's defaults.
        max_total_ues: Positive candidate target per cell and slot; due
            retransmissions are retained even when they exceed the target.

    Raises:
        TypeError: Parameters have an unsupported type or contain unknown keys.
        ValueError: The algorithm, shared settings or policy values are invalid.
    """

    algorithm: str = "greedy"
    """Scheduling policy name: ``"greedy"`` or ``"baseline"``."""
    allocation_size_rbs: int = 16
    """Physical PRBs per fixed scheduler PRBG; baseline scheduler groups store their own widths."""
    max_mu_ues: int = 64
    """Maximum UEs placed in one MU group on one frequency allocation."""
    max_total_ues: int = 16
    """Candidate target per cell and slot; due retransmissions are always retained."""
    num_threads: int = 0
    """Per-cell worker count; ``0`` selects the runtime default."""
    dl_report_source: Literal["csirs", "srs", "perfect"] | None = None
    """Downlink feedback source, or ``None`` for automatic selection."""
    ul_report_source: Literal["csirs", "srs", "perfect"] | None = None
    """Uplink feedback source, or ``None`` for automatic selection."""
    parameters: SchedulerParameters
    """Validated immutable parameters owned by the selected policy."""

    def __init__(
        self,
        algorithm: str = algorithm,
        allocation_size_rbs: int = allocation_size_rbs,
        max_mu_ues: int = max_mu_ues,
        num_threads: int = num_threads,
        dl_report_source: str | None = dl_report_source,
        ul_report_source: str | None = ul_report_source,
        parameters: Mapping[str, object] | SchedulerParameters | None = None,
        max_total_ues: int = max_total_ues,
    ) -> None:
        """Resolve inputs documented on :class:`Scheduler` into immutable settings."""
        resolved = _resolve_parameters(algorithm, parameters)
        require_int_at_least("allocation_size_rbs", allocation_size_rbs, 1)
        if type(max_total_ues) is not int or max_total_ues < 1:
            raise ValueError(f"max_total_ues must be a positive integer, got {max_total_ues!r}")
        if max_mu_ues < 1:
            raise ValueError(f"max_mu_ues must be >= 1, got {max_mu_ues!r}")
        if num_threads < 0:
            raise ValueError(f"num_threads must be >= 0, got {num_threads!r}")
        for source in (dl_report_source, ul_report_source):
            if source is not None and source not in _REPORT_SOURCES:
                raise ValueError(f"unsupported scheduler report source {source!r}")
        object.__setattr__(self, "algorithm", algorithm)
        object.__setattr__(self, "allocation_size_rbs", allocation_size_rbs)
        object.__setattr__(self, "max_total_ues", max_total_ues)
        object.__setattr__(self, "max_mu_ues", max_mu_ues)
        object.__setattr__(self, "num_threads", num_threads)
        object.__setattr__(self, "dl_report_source", dl_report_source)
        object.__setattr__(self, "ul_report_source", ul_report_source)
        object.__setattr__(self, "parameters", resolved)

    def resolve_report_source(
        self, direction: str, reports: Mapping[str, object]
    ) -> Literal["csirs", "srs", "perfect"]:
        """Choose the configured report source for one link direction.

        Args:
            direction: ``"dl"`` or ``"ul"``.
            reports: Available reports keyed by source name.

        Returns:
            The configured source, or the first available source in the
            direction's preference order when no source was configured.

        Raises:
            ValueError: The direction is invalid or no suitable report is available.
        """
        if direction not in _DIRECTIONS:
            raise ValueError(f"unsupported scheduler direction {direction!r}")
        explicit = self.dl_report_source if direction == "dl" else self.ul_report_source
        if explicit is not None:
            if explicit not in reports:
                raise ValueError(
                    f"configured {direction} report source {explicit!r} is unavailable"
                )
            return explicit
        preference: tuple[Literal["csirs", "srs", "perfect"], ...] = (
            ("csirs", "srs", "perfect") if direction == "dl" else ("srs", "csirs", "perfect")
        )
        for source in preference:
            if source in reports:
                return source
        raise ValueError(f"no feedback report can supply {direction}")


def _scheduler_parameter_owners() -> dict[str, set[str]]:
    """Map tuning fields to their policy subsections for configuration errors."""
    owners: dict[str, set[str]] = {}
    for name, schema in _PARAMETER_TYPES.items():
        for item in fields(schema):
            owners.setdefault(item.name, set()).add(name)
    return owners


def _validate_shared_scheduler_fields(shared: Mapping[str, object]) -> None:
    """Reject unknown shared keys and identify misplaced policy tuning fields."""
    shared_names = {field.name for field in fields(Scheduler)} - {"parameters"}
    unknown = set(shared) - shared_names
    if not unknown:
        return
    owners = _scheduler_parameter_owners()
    misplaced = unknown & owners.keys()
    if misplaced:
        locations = sorted({f"scheduler.{owner}" for name in misplaced for owner in owners[name]})
        raise ValueError(f"[scheduler] key(s) {sorted(misplaced)} belong under {locations}")
    raise ValueError(f"unknown [scheduler] key(s) or subsection(s): {sorted(unknown)}")


def resolve_scheduler(section: Mapping[str, object]) -> Scheduler:
    """Resolve shared TOML fields and the selected policy's named subsection.

    Args:
        section: Contents of the ``[scheduler]`` table, including any policy
            subtables. Only the selected policy's parameter values are resolved.

    Returns:
        Validated configuration with one immutable parameter record for the
        selected algorithm.

    Raises:
        TypeError: A known policy subsection is not a table or has invalid types.
        ValueError: The configuration has unknown keys or invalid values.
    """
    policy_sections = {name: section[name] for name in _PARAMETER_TYPES if name in section}
    for name, values in policy_sections.items():
        if not isinstance(values, Mapping):
            raise TypeError(f"[scheduler.{name}] must be a table")

    shared = {name: value for name, value in section.items() if name not in policy_sections}
    _validate_shared_scheduler_fields(shared)

    algorithm = shared.get("algorithm", Scheduler.algorithm)
    return replace(Scheduler(), **shared, parameters=policy_sections.get(algorithm))
