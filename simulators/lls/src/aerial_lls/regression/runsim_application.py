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

"""Outer RUNSIM application with dependency and common artifact recipe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerial_lls.artifacts.simulation import (
    render_artifact_sequence,
    request_artifact_inventory,
)
from aerial_lls.runtime import (
    ExecutionPolicy,
    FilesystemArtifactSink,
    GentvArtifactProjection,
)
from aerial_lls.runtime.artifact_value import relocate_captured_artifacts
from aerial_lls.sim.runsim.api import runSim as _run_sim
from aerial_lls.sim.runsim.multi_slot import runSim_multiSlot as _run_multi_slot

from .dependencies import prepare_combined_srs_bfw_dependencies


def _materialize_runsim_artifacts(
    resolved: object, observation: object, requests: tuple[object, ...]
) -> object:
    """Declare, render in memory, validate, and terminally save RUNSIM TVs."""

    identity = getattr(resolved, "identity")
    provenance = getattr(resolved, "provenance")
    output_root = getattr(observation, "output_root")
    inventory = request_artifact_inventory(
        "runsim", 0, requests, output_root=output_root
    )
    rendered = relocate_captured_artifacts(
        render_artifact_sequence(requests), output_root
    )
    by_path = {}
    for artifact in rendered:
        by_path[artifact.path] = artifact
    artifacts = tuple(by_path.values())
    projection = GentvArtifactProjection(provenance, inventory, artifacts)
    FilesystemArtifactSink().emit(projection)
    return identity.authored_key


@dataclass(frozen=True, slots=True)
class RunSimCampaignResult:
    """Host-only RUNSIM result awaiting the campaign Block-3 sink."""

    errors: int
    artifacts: GentvArtifactProjection | None


def _capture_runsim_artifacts(
    resolved: object, observation: object, requests: tuple[object, ...]
) -> GentvArtifactProjection:
    """Render accepted requests without binding a filesystem destination."""

    del observation
    provenance = getattr(resolved, "provenance")
    inventory = request_artifact_inventory("runsim", 0, requests, output_root=Path("."))
    rendered = relocate_captured_artifacts(
        render_artifact_sequence(requests), Path(".")
    )
    by_path = {artifact.path: artifact for artifact in rendered}
    return GentvArtifactProjection(provenance, inventory, tuple(by_path.values()))


def runSim_campaign(
    cfgFileName: str | Path | None = None,
    tvFileName: str | None = None,
    rxFileName: str | None = None,
    *,
    policy: ExecutionPolicy,
) -> RunSimCampaignResult:
    """Execute one accepted RUNSIM case without filesystem completion."""

    captured: list[GentvArtifactProjection] = []

    def consume(resolved: object, observation: object, requests: tuple[object, ...]):
        projection = _capture_runsim_artifacts(resolved, observation, requests)
        captured.append(projection)
        return getattr(getattr(resolved, "identity"), "authored_key")

    errors, _system, _ue, _gnb = _run_sim(
        cfgFileName,
        tvFileName,
        rxFileName,
        _policy=policy,
        _prepare_dependencies=prepare_combined_srs_bfw_dependencies,
        _artifact_consumer=consume,
    )
    return RunSimCampaignResult(int(errors), captured[0] if captured else None)


def runSim_multiSlot_campaign(
    cfgListName: str | Path,
    tvFileName: str | None = None,
    *,
    policy: ExecutionPolicy,
) -> RunSimCampaignResult:
    """Execute an accepted multi-slot RUNSIM case without terminal writes."""

    captured: list[GentvArtifactProjection] = []

    def consume(resolved: object, observation: object, requests: tuple[object, ...]):
        projection = _capture_runsim_artifacts(resolved, observation, requests)
        captured.append(projection)
        return getattr(getattr(resolved, "identity"), "authored_key")

    errors, _systems, _ues, _gnbs = _run_multi_slot(
        cfgListName,
        tvFileName,
        _policy=policy,
        _prepare_dependencies=prepare_combined_srs_bfw_dependencies,
        _artifact_consumer=consume,
    )
    return RunSimCampaignResult(int(errors), captured[0] if captured else None)


def runSim(
    cfgFileName: str | Path | None = None,
    tvFileName: str | None = None,
    rxFileName: str | None = None,
    *,
    _policy: ExecutionPolicy | None = None,
) -> tuple[int, Any, list[Any], Any]:
    return _run_sim(
        cfgFileName,
        tvFileName,
        rxFileName,
        _policy=_policy,
        _prepare_dependencies=prepare_combined_srs_bfw_dependencies,
        _artifact_consumer=_materialize_runsim_artifacts,
    )


def runSim_multiSlot(
    cfgListName: str | Path,
    tvFileName: str | None = None,
    *,
    _policy: ExecutionPolicy | None = None,
) -> tuple[int, list[Any], list[Any], Any]:
    return _run_multi_slot(
        cfgListName,
        tvFileName,
        _policy=_policy,
        _prepare_dependencies=prepare_combined_srs_bfw_dependencies,
        _artifact_consumer=_materialize_runsim_artifacts,
    )


__all__ = [
    "RunSimCampaignResult",
    "runSim",
    "runSim_campaign",
    "runSim_multiSlot",
    "runSim_multiSlot_campaign",
]
