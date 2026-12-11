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

"""Typed PDSCH performance catalog and runtime semantic resolution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Callable, Mapping

from aerial_lls.pdsch.performance import (
    PdschPerformanceSweepPoint,
    run_pdsch_performance_sweep,
)
from aerial_lls.pdsch.performance_config import (
    PdschPerformanceRow,
    build_performance_system,
    performance_case_ids,
    performance_row,
    performance_rows,
)
from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import ExecutionPolicy, NamedResolutionRule
from aerial_lls.runtime.numerical_policy import RuntimeConfig

from .gentv import CaseStatus

PDSCH_PERFORMANCE_RULES = tuple(
    NamedResolutionRule(
        name, kind, "aerial_lls.pdsch.performance_config.build_performance_system"
    )
    for name, kind in (
        ("performance-defaults", "defaults"),
        ("compact-performance-row", "row"),
        ("frc-and-channel-rules", "override"),
        ("cosim-and-mmimo-derivation", "derivation"),
        ("resolved-system-validation", "validation"),
    )
)
PDSCH_PERFORMANCE_FAMILY: TestFamilySpec[PdschPerformanceRow, object] = TestFamilySpec(
    "pdsch",
    CallableTestCaseCatalog(
        family="pdsch",
        case_ids=performance_case_ids,
        row_loader=performance_row,
        authored_source="lls/test/testPerformance_pdsch.py:CFG",
        authored_digest="439ded90457df810c7deee23c77db5a5bd6712e0ff5f8f0a893e52f87a8a6055",
    ),
    NamedRuleTestCaseResolver(
        "lls.pdsch.resolve-performance-case",
        PDSCH_PERFORMANCE_RULES,
        lambda authored: build_performance_system(authored.row.as_sequence()),
    ),
)


@dataclass(frozen=True, slots=True)
class PdschPerformancePoint:
    case_id: int
    snr_offset_db: float
    snr_db: float
    code_blocks: int
    code_block_errors: int
    transport_blocks: int
    transport_block_errors: int
    accepted: object | None
    per_user_transport_blocks: tuple[int, ...] = ()
    per_user_transport_block_errors: tuple[int, ...] = ()

    @property
    def cber(self) -> float:
        return self.code_block_errors / self.code_blocks if self.code_blocks else 0.0

    @property
    def tber(self) -> float:
        return (
            self.transport_block_errors / self.transport_blocks
            if self.transport_blocks
            else 0.0
        )


@dataclass(frozen=True, slots=True)
class PdschPerformanceResult:
    case: "PdschPerformanceCase"
    frames: int
    points: tuple[PdschPerformancePoint, ...]

    @property
    def passed(self) -> bool:
        return all(self.case.accepts_tber(value.tber) for value in self.points)


@dataclass(frozen=True)
class PdschPerformanceCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in set(performance_case_ids()):
            raise ValueError(f"PDSCH performance case {self.case_id} is not in catalog")

    @cached_property
    def row(self) -> PdschPerformanceRow:
        return performance_row(self.case_id)

    @cached_property
    def resolved_test_case(self):
        return PDSCH_PERFORMANCE_FAMILY.resolve(self.case_id)

    @property
    def provenance(self):
        return self.resolved_test_case.provenance

    @property
    def status(self) -> CaseStatus:
        return CaseStatus("accepted")

    @property
    def maximum_tber(self) -> float:
        return 0.5

    def accepts_tber(self, value: float) -> bool:
        """Apply the strict MATLAB Mode-7 TBER boundary."""

        if 3701 <= self.case_id <= 3764:
            return float(value) < self.maximum_tber
        return float(value) <= self.maximum_tber

    def _performance_point_projector(
        self, regression_mode: bool
    ) -> Callable[[PdschPerformanceSweepPoint], PdschPerformancePoint]:
        """Build the counter projection for a completed PDSCH sweep."""

        def project_point(
            raw: PdschPerformanceSweepPoint,
        ) -> PdschPerformancePoint:
            completed = raw.result.SysPar
            values = completed.SimCtrl.results.pdsch
            return PdschPerformancePoint(
                case_id=self.case_id,
                snr_offset_db=float(raw.offset_db),
                snr_db=float(completed.Chan[0].SNR),
                code_blocks=sum(int(value.cbCnt) for value in values),
                code_block_errors=sum(int(value.cbErrorCnt) for value in values),
                transport_blocks=sum(int(value.tbCnt) for value in values),
                transport_block_errors=sum(int(value.tbErrorCnt) for value in values),
                accepted=None if regression_mode else raw.result,
                per_user_transport_blocks=tuple(int(value.tbCnt) for value in values),
                per_user_transport_block_errors=tuple(
                    int(value.tbErrorCnt) for value in values
                ),
            )

        return project_point

    def run(
        self,
        *,
        frames: int = 1,
        snr_offsets_db: tuple[float, ...] | list[float] = (0.0,),
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
        telemetry_observer: Callable[[Mapping[str, int]], None] | None = None,
        regression_mode: bool = False,
        srs_channel_estimator: int | None = None,
        mcs_index: int | None = None,
    ) -> PdschPerformanceResult:
        """Run a PDSCH performance case at the requested SNR offsets.

        Args:
            frames: Number of frames per SNR point.
            snr_offsets_db: Offsets from the authored SNR in dB.
            policy: Optional execution policy; otherwise ``device`` is used.
            device: Device used when no policy is provided.
            telemetry_observer: Optional runtime counter callback.
            regression_mode: Keep only counters needed by regression checks.
            srs_channel_estimator: ``0`` for MMSE, ``1`` for RKHS, or ``2`` for DFT SRS
                estimation; accepted only for mMIMO cases 3701–3764.
            mcs_index: Optional table-2 MCS override.

        Returns:
            Performance results for every requested SNR point.

        Raises:
            ValueError: If frames or SNR points are invalid, or the SRS
                estimator override is used outside the mMIMO family.

        Examples:
            ``PdschPerformanceCase(3704).run(frames=2, srs_channel_estimator=1)``
        """
        if frames < 1:
            raise ValueError("PDSCH performance frames must be positive")
        if srs_channel_estimator is not None:
            if srs_channel_estimator not in (0, 1, 2):
                raise ValueError("SRS estimator must be MMSE (0), RKHS (1), or DFT (2)")
            if not 3701 <= self.case_id <= 3764:
                raise ValueError("SRS estimator override requires mMIMO PDSCH")
        offsets = tuple(float(value) for value in snr_offsets_db)
        if not offsets:
            raise ValueError("PDSCH performance requires at least one SNR point")
        selected = policy or ExecutionPolicy(
            device=device,
            fidelity="fast",
            precision="fp32",
            noise_backend="torch",
        )
        runtime = RuntimeConfig.create(
            device=selected.device,
            fidelity=selected.fidelity,
            precision=selected.precision,
            noise_backend=selected.resolved_noise_backend,
            torch_threads=selected.torch_threads,
            workload="performance",
        )
        template = build_performance_system(self.row.as_sequence(), frames=frames)
        if mcs_index is not None:
            if not 0 <= mcs_index <= 27:
                raise ValueError("MCS index must be in [0, 27]")
            for pdu in template.pdsch:
                pdu.mcsTable = 1  # Table 2 uses internal selector 1.
                pdu.mcsIndex = mcs_index
        if srs_channel_estimator is not None:
            template.SimCtrl.alg.srs_chEst_alg_selector = srs_channel_estimator

        project_point = self._performance_point_projector(regression_mode)

        with runtime.activated():
            points = run_pdsch_performance_sweep(
                template,
                self.row.as_sequence(),
                offsets,
                telemetry_observer=telemetry_observer,
                point_projector=project_point,
            )
        return PdschPerformanceResult(self, int(frames), tuple(points))


@lru_cache(maxsize=None)
def pdsch_performance_case(case_id: int) -> PdschPerformanceCase:
    return PdschPerformanceCase(int(case_id))


def pdsch_performance_cases() -> tuple[PdschPerformanceCase, ...]:
    return tuple(pdsch_performance_case(value) for value in performance_case_ids())


__all__ = [
    "PDSCH_PERFORMANCE_FAMILY",
    "PDSCH_PERFORMANCE_RULES",
    "PdschPerformanceCase",
    "PdschPerformancePoint",
    "PdschPerformanceResult",
    "PdschPerformanceRow",
    "performance_case_ids",
    "performance_row",
    "performance_rows",
    "pdsch_performance_case",
    "pdsch_performance_cases",
]
