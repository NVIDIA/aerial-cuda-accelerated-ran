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

"""Typed SRS performance catalog over the channel-owned sweep engine."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.srs import performance_case_ids, resolve_performance_case
from aerial_lls.srs.performance import SrsPerformancePoint, run_srs_performance_sweep

from .gentv import CaseProvenance, CaseStatus


@dataclass(frozen=True, slots=True)
class SrsPerformanceResult:
    case: "SrsPerformanceCase"
    frames: int
    points: tuple[SrsPerformancePoint, ...]

    @property
    def passed(self) -> bool:
        return all(value.detected for value in self.points)


@dataclass(frozen=True)
class SrsPerformanceCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in set(performance_case_ids()):
            raise ValueError(f"SRS performance case {self.case_id} is not in catalog")

    @cached_property
    def config(self):
        return resolve_performance_case(self.case_id)

    @property
    def provenance(self) -> CaseProvenance:
        return CaseProvenance(
            source_model="LLS",
            source_revision="81d779254489cfa12cb0d18a2ab96023e1e09f240b5e7b903b076dbaf49d96ca",
            catalog_sha256="90d5ec5b30420b009b993b0f9aef415e9f213eea47cdb4c3bad7b5579e8a4956",
            builder="resolve_performance_case",
        )

    @property
    def status(self) -> CaseStatus:
        return CaseStatus("accepted")

    def run(
        self,
        *,
        frames: int = 1,
        snr_offsets_db: tuple[float, ...] | list[float] = (0.0,),
        channel_type: str = "AWGN",
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
    ) -> SrsPerformanceResult:
        if frames < 1:
            raise ValueError("SRS performance frames must be positive")
        offsets = tuple(float(value) for value in snr_offsets_db)
        if not offsets:
            raise ValueError("SRS performance requires at least one SNR point")
        selected = policy or ExecutionPolicy(
            device=device,
            fidelity="fast",
            precision="fp32",
            noise_backend="torch",
        )
        points = run_srs_performance_sweep(
            self.case_id,
            offsets,
            frames=int(frames),
            channel_type=channel_type,
            policy=selected,
        )
        return SrsPerformanceResult(self, int(frames), tuple(points))


@lru_cache(maxsize=None)
def srs_performance_case(case_id: int) -> SrsPerformanceCase:
    return SrsPerformanceCase(int(case_id))


def srs_performance_cases() -> tuple[SrsPerformanceCase, ...]:
    return tuple(srs_performance_case(value) for value in performance_case_ids())


__all__ = [
    "SrsPerformanceCase",
    "SrsPerformanceResult",
    "srs_performance_case",
    "srs_performance_cases",
]
