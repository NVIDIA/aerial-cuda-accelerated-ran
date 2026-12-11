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

"""Typed SRS Level-1 GenTV catalog and artifact emission."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Callable

import torch

from aerial_lls.artifacts import write_srs_fapi, write_srs_gnb_cuphy, write_srs_ue_cuphy
from aerial_lls.artifacts.srs_results import srs_artifact_outputs
from aerial_lls.catalogs.model import CaseProvenance, CaseStatus
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
    CompletionToken,
    ExecutionPolicy,
    ResolvedGentvConfiguration,
    ResolvedTestCase,
    ResultStorageDescriptor,
)
from aerial_lls.sim import SimulationSession, SrsWorkflowDriver
from aerial_lls.sim.topology.mapping import scenario_from_srs_config
from aerial_lls.srs import SrsCaseConfig, SrsCaseResult, resolve_gentv_case
from aerial_lls.srs.gentv_registry import (
    DFT_GENTV_CASE_IDS,
    DFT_GENTV_SOURCE_SHA256,
    dft_gentv_case_config,
    registered_gentv_case_ids,
)


@dataclass(frozen=True, slots=True)
class SrsTvArtifacts:
    config_yaml: Path | None
    ue_cuphy: tuple[Path, ...]
    gnb_cuphy: Path
    gnb_fapi: Path

    @property
    def paths(self) -> tuple[Path, ...]:
        return (
            *((self.config_yaml,) if self.config_yaml is not None else ()),
            *self.ue_cuphy,
            self.gnb_cuphy,
            self.gnb_fapi,
        )


@dataclass(frozen=True, slots=True)
class SrsGentvExecution:
    case: "SrsGentvCase"
    accepted: SrsCaseResult
    detected: bool
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


def emit_srs_gentv(
    execution: SrsGentvExecution, output_root: Path | str
) -> SrsTvArtifacts:
    result = execution.accepted
    config = result.config
    output = Path(output_root) / "GPU_test_input"
    tv = f"{'disabled_' if config.case_id in DFT_GENTV_CASE_IDS else ''}TVnr_{config.case_id:04d}"
    yaml = None
    ue = tuple(
        write_srs_ue_cuphy(
            output / f"{tv}_SRS_UE{i}_CUPHY_s{config.slot_index}p0.h5", result, i
        )
        for i in range(config.ue_count)
    )
    artifact_outputs = srs_artifact_outputs(result)
    gnb = write_srs_gnb_cuphy(
        output / f"{tv}_SRS_gNB_CUPHY_s{config.slot_index}p{config.ue_count - 1}.h5",
        result,
        artifact_outputs,
    )
    fapi = write_srs_fapi(
        output / f"{tv}_gNB_FAPI_s{config.slot_index}.h5", result, artifact_outputs
    )
    return SrsTvArtifacts(config_yaml=yaml, ue_cuphy=ue, gnb_cuphy=gnb, gnb_fapi=fapi)


@dataclass(frozen=True)
class SrsGentvCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in set(registered_gentv_case_ids(include_disabled=True)):
            raise ValueError(f"SRS GenTV case {self.case_id} is not in catalog")

    @cached_property
    def config(self) -> SrsCaseConfig:
        return (
            dft_gentv_case_config(self.case_id)
            if self.case_id in DFT_GENTV_CASE_IDS
            else resolve_gentv_case(self.case_id)
        )

    @cached_property
    def scenario(self) -> object:
        return scenario_from_srs_config(self.config)

    @property
    def provenance(self) -> CaseProvenance:
        if self.case_id in DFT_GENTV_CASE_IDS:
            return CaseProvenance(
                "lls",
                DFT_GENTV_SOURCE_SHA256,
                DFT_GENTV_SOURCE_SHA256,
                "dft_gentv_case_config",
            )
        return CaseProvenance(
            source_model="LLS",
            source_revision="81d779254489cfa12cb0d18a2ab96023e1e09f240b5e7b903b076dbaf49d96ca",
            catalog_sha256="90d5ec5b30420b009b993b0f9aef415e9f213eea47cdb4c3bad7b5579e8a4956",
            builder="resolve_gentv_case",
        )

    @cached_property
    def resolved_test_case(self) -> ResolvedTestCase[SrsCaseConfig]:
        from .cases import SRS_DFT_TEST_FAMILY, SRS_TEST_FAMILY

        family = (
            SRS_DFT_TEST_FAMILY
            if self.case_id in DFT_GENTV_CASE_IDS
            else SRS_TEST_FAMILY
        )
        return family.resolve(self.case_id)

    @cached_property
    def resolved_configuration(self) -> ResolvedGentvConfiguration[SrsCaseConfig]:
        resolved = self.resolved_test_case
        return ResolvedGentvConfiguration(resolved.value, resolved.provenance)

    def artifact_inventory(self, output_root: Path | str) -> ArtifactInventory:
        output = Path(output_root) / "GPU_test_input"
        tv = f"{'disabled_' if self.case_id in DFT_GENTV_CASE_IDS else ''}TVnr_{self.case_id:04d}"
        slot = self.config.slot_index
        declarations = []
        declarations.extend(
            ArtifactDeclaration(
                ArtifactKind.UE_CUPHY, output / f"{tv}_SRS_UE{index}_CUPHY_s{slot}p0.h5"
            )
            for index in range(self.config.ue_count)
        )
        declarations.extend(
            (
                ArtifactDeclaration(
                    ArtifactKind.GNB_CUPHY,
                    output
                    / f"{tv}_SRS_gNB_CUPHY_s{slot}p{self.config.ue_count - 1}.h5",
                ),
                ArtifactDeclaration(
                    ArtifactKind.FAPI, output / f"{tv}_gNB_FAPI_s{slot}.h5"
                ),
            )
        )
        return ArtifactInventory(
            "srs",
            self.case_id,
            tuple(declarations),
            (
                ArtifactOmission(
                    ArtifactKind.CONFIGURATION, "configuration YAML is disabled"
                ),
            ),
        )

    @property
    def status(self) -> CaseStatus:
        return (
            CaseStatus("disabled")
            if self.case_id in DFT_GENTV_CASE_IDS
            else CaseStatus("accepted")
        )

    def run(
        self,
        *,
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
        include_artifact_projection: bool = False,
        session_factory: Callable[..., object] = SimulationSession,
    ) -> SrsGentvExecution:
        selected = policy or ExecutionPolicy(
            device=device, fidelity="exact", precision="fp64", noise_backend="threefry"
        )
        torch.set_num_threads(selected.torch_threads)
        config = replace(
            self.config, artifact_reference_requested=bool(include_artifact_projection)
        )
        session = session_factory(
            selected, ue_count=config.ue_count, channel_drivers=(SrsWorkflowDriver(),)
        )
        try:
            execution = session.run_channel("srs", config)
            accepted = execution.accepted
        finally:
            session.close()
        if not isinstance(accepted, SrsCaseResult):
            raise TypeError("SRS session returned invalid result")
        return SrsGentvExecution(
            case=self,
            accepted=accepted,
            detected=accepted.passed,
            completion=execution.completion,
            storage=execution.storage,
        )

    def emit_tv(
        self, execution: SrsGentvExecution, output_root: Path | str
    ) -> SrsTvArtifacts:
        return emit_srs_gentv(execution, output_root)


@lru_cache(maxsize=None)
def srs_gentv_case(case_id: int) -> SrsGentvCase:
    return SrsGentvCase(int(case_id))


def srs_gentv_cases() -> tuple[SrsGentvCase, ...]:
    return tuple(srs_gentv_case(case) for case in registered_gentv_case_ids())


__all__ = [
    "SrsGentvCase",
    "SrsGentvExecution",
    "SrsTvArtifacts",
    "emit_srs_gentv",
    "srs_gentv_case",
    "srs_gentv_cases",
]
