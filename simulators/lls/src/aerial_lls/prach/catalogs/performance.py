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

"""Typed PRACH performance catalog and SNR-sweep execution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import torch

from aerial_lls.catalogs.model import CaseProvenance, CaseStatus
from aerial_lls.prach import (
    PrachPerformancePlan,
    PrachPerformanceRow,
    performance_case_ids,
    performance_cfg_row,
    resolve_performance_case,
)
from aerial_lls.prach import (
    PrachPerformanceResult as PrachPerformanceExecutionResult,
)
from aerial_lls.runtime import (
    ConfigurationOverride,
    ExecutionPolicy,
    PerformanceExecutionPoint,
)

PRACH_PERFORMANCE_SOURCE_SHA256 = (
    "659e85e87588ea8c9af01b269e15dec1153c16614efe28f452730f27914c829e"
)
PRACH_PERFORMANCE_CATALOG_SHA256 = (
    "48433f196b8aee7245fe509020a719aad5f4e87fb4e0467fa86c91e90eb0b853"
)


@dataclass(frozen=True, slots=True)
class PrachPerformancePoint:
    case_id: int
    snr_offset_db: float
    snr_db: float
    accepted: PrachPerformanceExecutionResult

    @property
    def total_count(self) -> torch.Tensor:
        return self.accepted.total_count

    @property
    def false_count(self) -> torch.Tensor:
        return self.accepted.false_count

    @property
    def miss_count(self) -> torch.Tensor:
        return self.accepted.miss_count

    @property
    def pfd(self) -> torch.Tensor:
        return self.accepted.false_detection_rate

    @property
    def pmd(self) -> torch.Tensor:
        return self.accepted.miss_detection_rate

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="prach")


@dataclass(frozen=True, slots=True)
class PrachPerformanceResult:
    case: "PrachPerformanceCase"
    frames: int
    false_detection: bool
    points: tuple[PrachPerformancePoint, ...]

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_snr_sweep

        return analyze_snr_sweep(self.points, channel="prach")


@dataclass(frozen=True)
class PrachPerformanceCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in set(performance_case_ids()):
            raise ValueError(
                f"PRACH performance case {self.case_id} is not in the catalog"
            )

    @cached_property
    def spec(self) -> PrachPerformanceRow:
        return performance_cfg_row(self.case_id)

    @property
    def provenance(self) -> CaseProvenance:
        return CaseProvenance(
            source_model="LLS",
            source_revision=PRACH_PERFORMANCE_SOURCE_SHA256,
            catalog_sha256=PRACH_PERFORMANCE_CATALOG_SHA256,
            builder="resolve_performance_case",
        )

    @property
    def status(self) -> CaseStatus:
        return CaseStatus("accepted")

    @cached_property
    def resolved_test_case(self):
        from .cases import PRACH_PERFORMANCE_FAMILY

        return PRACH_PERFORMANCE_FAMILY.resolve(self.case_id)

    def performance_point(
        self,
        *,
        frames: int = 1,
        snr_offset_db: float = 0.0,
        false_detection: bool = False,
    ):
        return PerformanceExecutionPoint(
            self.resolved_test_case,
            f"frames={frames}:snr={snr_offset_db}:false={int(false_detection)}",
            (
                ConfigurationOverride(
                    "workload.frames", int(frames), "performance-request"
                ),
                ConfigurationOverride(
                    "workload.snr_offset_db",
                    float(snr_offset_db),
                    "performance-request",
                ),
                ConfigurationOverride(
                    "workload.false_detection",
                    bool(false_detection),
                    "performance-request",
                ),
            ),
        )

    def config(
        self,
        *,
        frames: int = 1,
        snr_offset_db: float = 0.0,
        false_detection: bool = False,
    ):
        return resolve_performance_case(
            self.case_id,
            frames=frames,
            snr_offset_db=snr_offset_db,
            false_detection=false_detection,
        )

    def run(
        self,
        *,
        frames: int = 1,
        snr_offsets_db: tuple[float, ...] | list[float] = (0.0,),
        false_detection: bool = False,
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
    ) -> PrachPerformanceResult:
        offsets = tuple(float(value) for value in snr_offsets_db)
        if not offsets:
            raise ValueError("performance execution requires at least one SNR point")
        selected = policy or ExecutionPolicy(
            device=device,
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        )
        torch.set_num_threads(selected.torch_threads)
        points = []
        for offset in offsets:
            config = self.config(
                frames=frames,
                snr_offset_db=offset,
                false_detection=false_detection,
            )
            plan = PrachPerformancePlan(config, selected)
            try:
                accepted = plan.run(None)
            finally:
                plan.close()
            points.append(
                PrachPerformancePoint(
                    case_id=self.case_id,
                    snr_offset_db=offset,
                    snr_db=config.channel.snr_db,
                    accepted=accepted,
                )
            )
        return PrachPerformanceResult(
            case=self,
            frames=int(frames),
            false_detection=bool(false_detection),
            points=tuple(points),
        )


@lru_cache(maxsize=None)
def prach_performance_case(case_id: int) -> PrachPerformanceCase:
    return PrachPerformanceCase(int(case_id))


def prach_performance_cases() -> tuple[PrachPerformanceCase, ...]:
    return tuple(prach_performance_case(case_id) for case_id in performance_case_ids())


__all__ = [
    "PrachPerformanceCase",
    "PrachPerformancePoint",
    "PrachPerformanceResult",
    "prach_performance_case",
    "prach_performance_cases",
]
