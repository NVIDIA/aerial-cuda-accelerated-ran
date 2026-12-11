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

"""Typed BFW Level-1 catalog and artifact emission."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

from aerial_lls.artifacts import write_bfw_fapi, write_bfw_gnb_cuphy
from aerial_lls.bfw import (
    BfwCaseConfig,
    BfwCaseResult,
    BfwEstimateInput,
    gentv_case_ids,
    load_dependency_estimates,
    requires_dependency_estimates,
    resolve_gentv_case,
)
from aerial_lls.catalogs.model import CaseProvenance, CaseStatus
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
    ExecutionPolicy,
    ResolvedGentvConfiguration,
    ResolvedTestCase,
)
from aerial_lls.sim import BfwWorkflowDriver, SimulationSession


@dataclass(frozen=True, slots=True)
class BfwTvArtifacts:
    gnb_cuphy: Path
    gnb_fapi: Path
    configuration: Path | None

    @property
    def paths(self) -> tuple[Path, ...]:
        if self.configuration is None:
            return (self.gnb_cuphy, self.gnb_fapi)
        return (self.gnb_cuphy, self.gnb_fapi, self.configuration)


@dataclass(frozen=True, slots=True)
class BfwGentvExecution:
    case: "BfwGentvCase"
    accepted: BfwCaseResult

    @property
    def passed(self) -> bool:
        return self.accepted.passed


def emit_bfw_gentv(
    execution: BfwGentvExecution, output_root: Path | str
) -> BfwTvArtifacts:
    result = execution.accepted
    config = result.config
    output = Path(output_root) / "GPU_test_input"
    tv = f"TVnr_{config.case_id:04d}"
    return BfwTvArtifacts(
        write_bfw_gnb_cuphy(output / f"{tv}_BFW_gNB_CUPHY_s0.h5", result),
        write_bfw_fapi(output / f"{tv}_gNB_FAPI_s0.h5", result),
        None,
    )


@dataclass(frozen=True)
class BfwGentvCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in set(
            gentv_case_ids(include_disabled=True, include_load_only=True)
        ):
            raise ValueError(f"BFW case {self.case_id} is not in catalog")

    @cached_property
    def config(self) -> BfwCaseConfig:
        return resolve_gentv_case(self.case_id)

    @property
    def provenance(self) -> CaseProvenance:
        return CaseProvenance(
            source_model="LLS",
            source_revision="3b38a200f28b3bb53d422fe693fe399c48ab53b5b9dddafc0354262405e939a6",
            catalog_sha256="d4e8c814a782f4a72db06e8a56a9f4f58d451300f411e53f213c32b152bc2aa6",
            builder="resolve_gentv_case",
        )

    @cached_property
    def resolved_test_case(self) -> ResolvedTestCase[BfwCaseConfig]:
        from .cases import BFW_TEST_FAMILY

        return BFW_TEST_FAMILY.resolve(self.case_id)

    @cached_property
    def resolved_configuration(self) -> ResolvedGentvConfiguration[BfwCaseConfig]:
        resolved = self.resolved_test_case
        return ResolvedGentvConfiguration(resolved.value, resolved.provenance)

    def artifact_inventory(self, output_root: Path | str) -> ArtifactInventory:
        output = Path(output_root) / "GPU_test_input"
        tv = f"TVnr_{self.case_id:04d}"
        return ArtifactInventory(
            family="bfw",
            case_id=self.case_id,
            declarations=(
                ArtifactDeclaration(
                    ArtifactKind.GNB_CUPHY, output / f"{tv}_BFW_gNB_CUPHY_s0.h5"
                ),
                ArtifactDeclaration(ArtifactKind.FAPI, output / f"{tv}_gNB_FAPI_s0.h5"),
            ),
            omissions=(
                ArtifactOmission(
                    ArtifactKind.UE_CUPHY,
                    "BFW is a gNB-side weight computation and has no UE TV",
                ),
                ArtifactOmission(
                    ArtifactKind.CONFIGURATION, "configuration YAML is disabled"
                ),
            ),
        )

    @property
    def status(self) -> CaseStatus:
        return CaseStatus("accepted")

    def run(
        self,
        *,
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
        estimates: BfwEstimateInput | None = None,
        target_snr_db: float | tuple[float, ...] | None = None,
        dependency_tv_dir: Path | str | None = None,
        session_factory=SimulationSession,
    ) -> BfwGentvExecution:
        selected = policy or ExecutionPolicy(
            device=device, fidelity="exact", precision="fp64", noise_backend="threefry"
        )
        config = resolve_gentv_case(self.case_id, target_snr_db=target_snr_db)
        if estimates is not None and dependency_tv_dir is not None:
            raise ValueError("pass estimates or dependency_tv_dir, not both")
        if (
            estimates is None
            and dependency_tv_dir is None
            and requires_dependency_estimates(config)
        ):
            raise ValueError(
                f"BFW case {self.case_id} requires captured SRS estimates; pass estimates or dependency_tv_dir"
            )
        inputs = (
            load_dependency_estimates(config, dependency_tv_dir, selected)
            if dependency_tv_dir is not None
            else estimates
        )
        session = session_factory(
            selected,
            ue_count=len(config.estimate_buffers),
            channel_drivers=(BfwWorkflowDriver(),),
        )
        try:
            result = session.run_bfw(config, inputs).accepted
        finally:
            session.close()
        if not isinstance(result, BfwCaseResult):
            raise TypeError("BFW session returned an invalid accepted result")
        return BfwGentvExecution(self, result)

    def emit_tv(
        self, execution: BfwGentvExecution, output_root: Path | str
    ) -> BfwTvArtifacts:
        return emit_bfw_gentv(execution, output_root)


@lru_cache(maxsize=None)
def bfw_gentv_case(case_id: int) -> BfwGentvCase:
    return BfwGentvCase(int(case_id))


def bfw_gentv_cases() -> tuple[BfwGentvCase, ...]:
    return tuple(bfw_gentv_case(case) for case in gentv_case_ids())


__all__ = [
    "BfwGentvCase",
    "BfwGentvExecution",
    "BfwTvArtifacts",
    "bfw_gentv_case",
    "bfw_gentv_cases",
    "emit_bfw_gentv",
]
