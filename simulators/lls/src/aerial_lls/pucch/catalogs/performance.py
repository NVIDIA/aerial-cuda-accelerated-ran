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

"""Typed PUCCH performance catalog and SNR-sweep execution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import torch

from aerial_lls.catalogs.model import CaseProvenance, CaseStatus
from aerial_lls.pucch import (
    PucchPerformancePlan,
    PucchPerformanceRow,
    performance_cfg_row,
    performance_selection,
    resolve_performance_case,
)
from aerial_lls.pucch import (
    PucchPerformanceResult as PucchPerformanceExecutionResult,
)
from aerial_lls.runtime import (
    ConfigurationOverride,
    ExecutionPolicy,
    PerformanceExecutionPoint,
)

PUCCH_PERFORMANCE_SOURCE_SHA256 = (
    "b68bc0ccde95f7785d690bb9371f6164d633def6ddfb83c88958db4d0e30850a"
)
PUCCH_PERFORMANCE_CATALOG_SHA256 = (
    "33ccfa81ec9f9f2d728e3ba32ff2547977570b382ec6b3059d00031b780cb619"
)


@dataclass(frozen=True, slots=True)
class PucchPerformancePoint:
    case_id: int
    snr_offset_db: float
    snr_db: float
    accepted: PucchPerformanceExecutionResult

    @property
    def error_rate(self) -> float:
        return self.accepted.error_rate

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="pucch")


@dataclass(frozen=True, slots=True)
class PucchPerformanceSweep:
    case: "PucchPerformanceCase"
    frames: int
    points: tuple[PucchPerformancePoint, ...]

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_snr_sweep

        return analyze_snr_sweep(self.points, channel="pucch")


@dataclass(frozen=True)
class PucchPerformanceCase:
    case_id: int
    format_type: int
    test_mode: int
    version: str = "38.104.v16.4"

    def __post_init__(self) -> None:
        selected = performance_selection(self.format_type, self.test_mode, self.version)
        if self.case_id not in selected:
            raise ValueError(
                f"PUCCH performance case {self.case_id} is not selected for "
                f"format {self.format_type}, mode {self.test_mode}"
            )

    @cached_property
    def spec(self) -> PucchPerformanceRow:
        return performance_cfg_row(self.case_id, self.version)

    @property
    def provenance(self) -> CaseProvenance:
        return CaseProvenance(
            source_model="LLS",
            source_revision=PUCCH_PERFORMANCE_SOURCE_SHA256,
            catalog_sha256=PUCCH_PERFORMANCE_CATALOG_SHA256,
            builder="resolve_performance_case",
        )

    @property
    def status(self) -> CaseStatus:
        return CaseStatus("accepted")

    @cached_property
    def resolved_test_case(self):
        from .cases import pucch_performance_family

        return pucch_performance_family(
            self.format_type, self.test_mode, self.version
        ).resolve(self.case_id)

    def performance_point(self, *, frames: int = 1, snr_offset_db: float = 0.0):
        return PerformanceExecutionPoint(
            self.resolved_test_case,
            f"frames={frames}:snr={snr_offset_db}",
            (
                ConfigurationOverride(
                    "workload.frames", int(frames), "performance-request"
                ),
                ConfigurationOverride(
                    "workload.snr_offset_db",
                    float(snr_offset_db),
                    "performance-request",
                ),
            ),
        )

    def config(self, *, frames: int = 1, snr_offset_db: float = 0.0):
        return resolve_performance_case(
            self.case_id,
            format_type=self.format_type,
            test_mode=self.test_mode,
            frames=frames,
            snr_offset_db=snr_offset_db,
            version=self.version,
        )

    def run(
        self,
        *,
        frames: int = 1,
        snr_offsets_db: tuple[float, ...] | list[float] = (0.0,),
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
    ) -> PucchPerformanceSweep:
        offsets = tuple(float(value) for value in snr_offsets_db)
        if not offsets:
            raise ValueError("performance execution requires at least one SNR point")
        selected = policy or ExecutionPolicy(
            device=device,
            fidelity="fast",
            precision="fp32",
            noise_backend="torch",
        )
        torch.set_num_threads(selected.torch_threads)
        points = []
        for offset in offsets:
            config = self.config(frames=frames, snr_offset_db=offset)
            plan = PucchPerformancePlan(config, selected)
            try:
                accepted = plan.run(None)
            finally:
                plan.close()
            points.append(
                PucchPerformancePoint(
                    case_id=self.case_id,
                    snr_offset_db=offset,
                    snr_db=config.channel.snr_db,
                    accepted=accepted,
                )
            )
        return PucchPerformanceSweep(self, int(frames), tuple(points))


@lru_cache(maxsize=None)
def pucch_performance_case(
    case_id: int,
    *,
    format_type: int,
    test_mode: int,
    version: str = "38.104.v16.4",
) -> PucchPerformanceCase:
    return PucchPerformanceCase(
        case_id=int(case_id),
        format_type=int(format_type),
        test_mode=int(test_mode),
        version=str(version),
    )


def pucch_performance_cases(
    format_type: int,
    test_mode: int,
    version: str = "38.104.v16.4",
) -> tuple[PucchPerformanceCase, ...]:
    return tuple(
        pucch_performance_case(
            case_id,
            format_type=format_type,
            test_mode=test_mode,
            version=version,
        )
        for case_id in performance_selection(format_type, test_mode, version)
    )


__all__ = [
    "PucchPerformanceCase",
    "PucchPerformancePoint",
    "PucchPerformanceSweep",
    "pucch_performance_case",
    "pucch_performance_cases",
]
