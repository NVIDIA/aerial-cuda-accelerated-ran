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

"""Shared typed GenTV catalog facade for accepted downlink workflows."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, ClassVar

import torch

from aerial_lls.artifacts.config_yaml import write_config_document
from aerial_lls.artifacts.simulation import (
    emit_captured_artifacts,
    request_artifact_inventory,
)
from aerial_lls.catalogs.model import CaseStatus
from aerial_lls.runtime import ArtifactInventory, ExecutionPolicy
from aerial_lls.sim import Scenario, SimulationSession
from aerial_lls.sim.drivers.downlink import (
    DOWNLINK_DRIVER_TYPES,
    AcceptedDownlinkExecution,
    DownlinkCaseWorkflow,
    downlink_slot_index,
    downlink_ue_count,
    resolve_downlink_slot,
)


def _channel_api(channel: str):
    if channel == "ssb":
        from aerial_lls.ssb import config_case_ids, config_manifest
        from aerial_lls.ssb.catalogs.cases import SSB_TEST_FAMILY

        return config_case_ids, config_manifest, SSB_TEST_FAMILY
    if channel == "pdcch":
        from aerial_lls.pdcch import config_case_ids, config_manifest
        from aerial_lls.pdcch.catalogs.cases import PDCCH_TEST_FAMILY

        return config_case_ids, config_manifest, PDCCH_TEST_FAMILY
    if channel == "pdsch":
        from aerial_lls.pdsch import config_case_ids, config_manifest
        from aerial_lls.pdsch.catalogs.cases import PDSCH_TEST_FAMILY

        return config_case_ids, config_manifest, PDSCH_TEST_FAMILY
    if channel == "csirs":
        from aerial_lls.csirs import config_case_ids, config_manifest
        from aerial_lls.csirs.catalogs.cases import CSIRS_TEST_FAMILY

        return config_case_ids, config_manifest, CSIRS_TEST_FAMILY
    raise ValueError(f"unsupported downlink GenTV channel {channel!r}")


@dataclass(frozen=True, slots=True)
class DownlinkTvArtifacts:
    config_yaml: Path
    h5: tuple[Path, ...]

    @property
    def paths(self) -> tuple[Path, ...]:
        return (self.config_yaml, *self.h5)


@dataclass(frozen=True, slots=True)
class DownlinkGentvExecution:
    case: "DownlinkGentvCase"
    execution: AcceptedDownlinkExecution
    output_root: Path | None

    @property
    def accepted(self) -> object:
        return self.execution.accepted

    @property
    def passed(self) -> bool:
        return bool(getattr(self.accepted, "passed"))

    @property
    def detected(self) -> bool:
        return bool(getattr(self.accepted, "detected"))


@dataclass(frozen=True)
class DownlinkGentvCase:
    """One immutable DL catalog case with execution and artifact boundaries."""

    channel: ClassVar[str] = ""
    case_id: int

    def __post_init__(self) -> None:
        case_ids, _manifest, _family = _channel_api(self.channel)
        if self.case_id not in set(case_ids()):
            raise ValueError(
                f"{self.channel.upper()} GenTV case {self.case_id} is not in catalog"
            )

    @cached_property
    def resolved_test_case(self):
        _case_ids, _manifest, family = _channel_api(self.channel)
        return family.resolve(self.case_id)

    @cached_property
    def manifest(self) -> dict[str, object]:
        return deepcopy(self.resolved_test_case.value)

    @cached_property
    def scenario(self) -> Scenario:
        return Scenario.from_downlink_case(self.channel, self.case_id)

    @property
    def provenance(self):
        return self.resolved_test_case.provenance

    @property
    def status(self) -> CaseStatus:
        return CaseStatus("accepted")

    def workflow(self, output_root: Path | str | None = None) -> DownlinkCaseWorkflow:
        configuration = self.manifest["configuration"]
        assert isinstance(configuration, dict)
        return DownlinkCaseWorkflow(
            channel=self.channel,
            case_id=self.case_id,
            numerology=int(configuration["carrier"]["mu"]),
            ue_count=downlink_ue_count(configuration),
            capture_artifacts=output_root is not None,
            enable_ue_rx=True,
            slot_index=downlink_slot_index(configuration),
        )

    def run(
        self,
        *,
        output_root: Path | str | None = None,
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
        session_factory: Callable[..., object] = SimulationSession,
    ) -> DownlinkGentvExecution:
        selected = policy or ExecutionPolicy(
            device=device,
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        )
        torch.set_num_threads(selected.torch_threads)
        root = None if output_root is None else Path(output_root)
        workflow = self.workflow(root)
        driver = DOWNLINK_DRIVER_TYPES[self.channel]()
        session = session_factory(
            selected,
            ue_count=workflow.ue_count,
            channel_drivers=(driver,),
        )
        try:
            slot = resolve_downlink_slot(workflow, topology=session.topology)
            allocation = session.run_dl_slot(slot).allocations[0]
            execution = allocation.accepted
        finally:
            session.close()
        if not isinstance(execution, AcceptedDownlinkExecution):
            raise TypeError("downlink session returned an invalid accepted result")
        return DownlinkGentvExecution(self, execution, root)

    def artifact_inventory(
        self, execution: DownlinkGentvExecution
    ) -> ArtifactInventory:
        if execution.case != self or execution.output_root is None:
            raise ValueError("artifact inventory requires this case's GenTV execution")
        return request_artifact_inventory(
            self.channel,
            self.case_id,
            tuple(execution.execution.artifacts),
            configuration_path=execution.output_root / f"Cfg_{self.case_id:04d}.yaml",
        )

    def emit_tv(
        self,
        execution: DownlinkGentvExecution,
        output_root: Path | str | None = None,
    ) -> DownlinkTvArtifacts:
        if execution.case != self or execution.output_root is None:
            raise ValueError("run the case with output_root before emitting its TV")
        root = execution.output_root
        if output_root is not None and Path(output_root) != root:
            raise ValueError("DL artifact paths are fixed when the GenTV plan runs")
        configuration = deepcopy(self.manifest["configuration"])
        configuration["SimCtrl"]["enableUeRx"] = 1
        yaml_path = write_config_document(
            root / f"Cfg_{self.case_id:04d}.yaml", configuration
        )
        return DownlinkTvArtifacts(
            yaml_path, tuple(emit_captured_artifacts(execution.execution))
        )


__all__ = [
    "DownlinkGentvCase",
    "DownlinkGentvExecution",
    "DownlinkTvArtifacts",
]
