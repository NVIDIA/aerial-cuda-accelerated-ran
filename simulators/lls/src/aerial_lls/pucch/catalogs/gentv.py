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

"""Typed PUCCH GenTV catalog and artifact emission."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Callable

import torch

from aerial_lls.artifacts import (
    write_pucch_fapi,
    write_pucch_gnb_cuphy,
    write_pucch_ue_cuphy,
)
from aerial_lls.catalogs.model import CaseProvenance, CaseStatus
from aerial_lls.pucch import (
    PucchCaseConfig,
    PucchCaseResult,
    gentv_case_ids,
    resolve_gentv_case,
)
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
    ExecutionPolicy,
    ResolvedGentvConfiguration,
    ResolvedTestCase,
)
from aerial_lls.sim import PucchWorkflowDriver, SimulationSession
from aerial_lls.sim.topology.mapping import scenario_from_pucch_config


@dataclass(frozen=True, slots=True)
class PucchTvArtifacts:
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
class PucchGentvExecution:
    case: "PucchGentvCase"
    accepted: PucchCaseResult
    detected: bool


def emit_pucch_gentv(
    execution: PucchGentvExecution, output_root: Path | str
) -> PucchTvArtifacts:
    result = execution.accepted
    config = result.config
    output = Path(output_root) / "GPU_test_input"
    tv = f"TVnr_{config.case_id:04d}"
    yaml = None
    # Every non-DTX donor transmitter writes the same p0 path, so the final
    # non-DTX UE wins.  An all-DTX allocation does not emit a UE artifact.
    active = tuple(index for index, pdu in enumerate(config.pdus) if not pdu.dtx)
    ue = (
        ()
        if not active
        else (
            write_pucch_ue_cuphy(
                output / f"{tv}_PUCCH_UE_CUPHY_s{config.slot_index}p0.h5",
                result,
                active[-1],
            ),
        )
    )
    first = config.pdus[0].format_type
    gnb = write_pucch_gnb_cuphy(
        output
        / f"{tv}_PUCCH_F{first}_gNB_CUPHY_s{config.slot_index}p{config.ue_count}.h5",
        result,
    )
    fapi = write_pucch_fapi(output / f"{tv}_gNB_FAPI_s{config.slot_index}.h5", result)
    return PucchTvArtifacts(config_yaml=yaml, ue_cuphy=ue, gnb_cuphy=gnb, gnb_fapi=fapi)


@dataclass(frozen=True)
class PucchGentvCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in set(gentv_case_ids()):
            raise ValueError(f"PUCCH GenTV case {self.case_id} is not in catalog")

    @cached_property
    def config(self) -> PucchCaseConfig:
        return resolve_gentv_case(self.case_id)

    @cached_property
    def scenario(self) -> object:
        return scenario_from_pucch_config(self.config)

    @property
    def provenance(self) -> CaseProvenance:
        return CaseProvenance(
            source_model="LLS",
            source_revision="c19af14b36b39891a9e38f15b35d9a95917b29b65201c18e0f2b62b51401beae",
            catalog_sha256="aeaf941d0bfc4319bc7ff7f0cf8f4e765b44136b796140e5e5c03d40365ce4b3",
            builder="resolve_gentv_case",
        )

    @cached_property
    def resolved_test_case(self) -> ResolvedTestCase[PucchCaseConfig]:
        from .cases import PUCCH_TEST_FAMILY

        return PUCCH_TEST_FAMILY.resolve(self.case_id)

    @cached_property
    def resolved_configuration(self) -> ResolvedGentvConfiguration[PucchCaseConfig]:
        resolved = self.resolved_test_case
        return ResolvedGentvConfiguration(resolved.value, resolved.provenance)

    def artifact_inventory(self, output_root: Path | str) -> ArtifactInventory:
        output = Path(output_root) / "GPU_test_input"
        tv = f"TVnr_{self.case_id:04d}"
        slot = self.config.slot_index
        active = any(not pdu.dtx for pdu in self.config.pdus)
        declarations = []
        omissions = [
            ArtifactOmission(
                ArtifactKind.CONFIGURATION, "configuration YAML is disabled"
            )
        ]
        if active:
            declarations.append(
                ArtifactDeclaration(
                    ArtifactKind.UE_CUPHY, output / f"{tv}_PUCCH_UE_CUPHY_s{slot}p0.h5"
                )
            )
        else:
            omissions.append(
                ArtifactOmission(
                    ArtifactKind.UE_CUPHY, "all scheduled PUCCH PDUs are DTX"
                )
            )
        declarations.extend(
            (
                ArtifactDeclaration(
                    ArtifactKind.GNB_CUPHY,
                    output
                    / f"{tv}_PUCCH_F{self.config.pdus[0].format_type}_gNB_CUPHY_s{slot}p{self.config.ue_count}.h5",
                ),
                ArtifactDeclaration(
                    ArtifactKind.FAPI, output / f"{tv}_gNB_FAPI_s{slot}.h5"
                ),
            )
        )
        return ArtifactInventory(
            family="pucch",
            case_id=self.case_id,
            declarations=tuple(declarations),
            omissions=tuple(omissions),
        )

    @property
    def status(self) -> CaseStatus:
        return CaseStatus("accepted")

    def run(
        self,
        *,
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
        session_factory: Callable[..., object] = SimulationSession,
    ) -> PucchGentvExecution:
        selected = policy or ExecutionPolicy(
            device=device, fidelity="exact", precision="fp64", noise_backend="threefry"
        )
        torch.set_num_threads(selected.torch_threads)
        session = session_factory(
            selected,
            ue_count=self.config.ue_count,
            channel_drivers=(PucchWorkflowDriver(),),
        )
        try:
            accepted = session.run_channel("pucch", self.config).accepted
        finally:
            session.close()
        if not isinstance(accepted, PucchCaseResult):
            raise TypeError("PUCCH session returned an invalid result")
        return PucchGentvExecution(
            self, accepted, accepted.passed or self.config.force_receive_zero
        )

    def emit_tv(
        self, execution: PucchGentvExecution, output_root: Path | str
    ) -> PucchTvArtifacts:
        return emit_pucch_gentv(execution, output_root)


@lru_cache(maxsize=None)
def pucch_gentv_case(case_id: int) -> PucchGentvCase:
    return PucchGentvCase(int(case_id))


def pucch_gentv_cases() -> tuple[PucchGentvCase, ...]:
    return tuple(pucch_gentv_case(case) for case in gentv_case_ids())


__all__ = [
    "PucchGentvCase",
    "PucchGentvExecution",
    "PucchTvArtifacts",
    "emit_pucch_gentv",
    "pucch_gentv_case",
    "pucch_gentv_cases",
]
