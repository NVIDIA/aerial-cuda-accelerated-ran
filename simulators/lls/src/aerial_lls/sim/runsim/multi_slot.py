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

"""Run an LLS YAML multi-slot schedule in aerial_lls."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from aerial_lls.interop.matlab.payload import (
    matlab_global_rng,
    reset_matlab_global_rng,
)
from aerial_lls.interop.matlab.structure import from_plain, struct
from aerial_lls.interop.matlab.update_structure import updateStruct
from aerial_lls.interop.matlab.yaml_io import ReadYaml
from aerial_lls.runtime import (
    Block1SourceKind,
    ExecutionPolicy,
    capture_artifact_requests,
)
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.sim import (
    RunSimWorkflowDriver,
    SimulationSession,
)
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.runsim.api import (
    _empty_test_allocation,
    _normalize_gen_tv_slot_idx,
    _runtime_yaml_values,
    _unpack_simulator_result,
    _validate_runtime_document,
)
from aerial_lls.sim.runsim.configuration import (
    document_leaf_paths,
    resolve_runsim_workload,
)
from aerial_lls.sim.runsim.executor import (
    RunSimCaseResult,
    execute_prepared_runsim_campaign,
    prepare_runsim_campaign,
    runsim_workflow_from_resolved,
)


def _resolve_schedule_config(schedule: Path, config: str | Path) -> Path:
    path = Path(config)
    if path.is_absolute() or path.is_file():
        return path
    sibling = schedule.parent / path
    return sibling if sibling.is_file() else path


def _load_multislot_channel_configurations(
    schedule: Any, schedule_path: Path, allocation: Any, tvFileName: str | None
) -> tuple[list[Any], dict[int, tuple[str, ...]], Any, int | None]:
    """Load and merge scheduled channel YAML while retaining authored paths and seed checks."""
    systems: list[Any] = []
    authored_paths_by_system: dict[int, tuple[str, ...]] = {}
    last_system: Any = None
    schedule_seed: int | None = None
    for row in schedule.SCHED:
        slot = struct()
        configurations = row.config
        if not configurations:
            raise ValueError("each SCHED entry must contain config")
        for config_name in configurations[0].channels:
            path = _resolve_schedule_config(schedule_path, config_name)
            system = initSysPar(allocation, rng_stream=matlab_global_rng())
            document = from_plain(_runtime_yaml_values(ReadYaml(path) or {}))
            _validate_runtime_document(document, system)
            authored = set(document_leaf_paths(document))
            system = updateStruct(system, document)
            seed = int(system.SimCtrl.seed)
            if schedule_seed is None:
                schedule_seed = seed
            elif seed != schedule_seed:
                raise ValueError(
                    "All scheduled channel configurations must use the same seed."
                )
            _normalize_gen_tv_slot_idx(system)
            print(f"\nRead config from {path}")
            if tvFileName is not None:
                system.SimCtrl.genTV.enable = 1
                system.SimCtrl.genTV.TVname = tvFileName
                system.SimCtrl.genTV.forceSlotIdxFlag = 1
                authored.update(
                    {
                        "SimCtrl.genTV.enable",
                        "SimCtrl.genTV.TVname",
                        "SimCtrl.genTV.forceSlotIdxFlag",
                    }
                )
            authored_paths_by_system[id(system)] = tuple(sorted(authored))
            if system.testAlloc.dl:
                slot.SysParDl = system
            elif system.testAlloc.ul:
                slot.SysParUl = system
            last_system = system
        systems.append(slot)
    return (systems, authored_paths_by_system, last_system, schedule_seed)


def runSim_multiSlot(
    cfgListName: str | Path,
    tvFileName: str | None = None,
    *,
    _policy: ExecutionPolicy | None = None,
    _prepare_dependencies: Callable[[Any], None] | None = None,
    _artifact_consumer: Callable[[object, object, tuple[object, ...]], object]
    | None = None,
) -> tuple[int, list[Any], list[Any], Any]:
    """Resolve every scheduled YAML before one shared multi-slot execution."""

    allocation = _empty_test_allocation()
    schedule_path = Path(cfgListName)
    schedule = from_plain(_runtime_yaml_values(ReadYaml(schedule_path) or {}))
    if "SCHED" not in schedule:
        raise ValueError("multi-slot configuration must contain SCHED")
    systems, authored_paths_by_system, last_system, schedule_seed = (
        _load_multislot_channel_configurations(
            schedule=schedule,
            schedule_path=schedule_path,
            allocation=allocation,
            tvFileName=tvFileName,
        )
    )
    if last_system is None or schedule_seed is None:
        raise ValueError("multi-slot schedule contains no channel configuration")
    stream = reset_matlab_global_rng(schedule_seed, generator="threefry")
    for slot in systems:
        for field in ("SysParDl", "SysParUl"):
            if field in slot:
                slot[field].SimCtrl.matlabRngStream = stream
                if _prepare_dependencies is not None:
                    _prepare_dependencies(slot[field])
    if _policy is None:
        active = RuntimeConfig.create(workload="gentv")
        _policy = ExecutionPolicy(
            device=str(active.device),
            fidelity=active.fidelity,
            precision=active.precision,
            noise_backend=active.noise_backend,
            torch_threads=active.torch_threads,
        )
    ordered_authored_paths = tuple(
        authored_paths_by_system[id(slot[field])]
        for slot in systems
        for field in ("SysParDl", "SysParUl")
        if field in slot
    )
    resolution = resolve_runsim_workload(
        systems,
        execution_policy=_policy,
        source=f"multislot:{schedule_path}:{tvFileName!s}",
        source_kind=Block1SourceKind.YAML,
        authored_paths=ordered_authored_paths,
    )
    resolved = resolution.workload.resolved
    workflow = runsim_workflow_from_resolved(resolution.workload)
    with SimulationSession(
        resolution.execution_policy,
        topology=resolved.topology,
        channel_drivers=(RunSimWorkflowDriver(),),
        rng_shadow_validation=False,
    ) as session:
        prepared = prepare_runsim_campaign(session, workflow, reusable=False)
        with capture_artifact_requests() as artifact_requests:
            execution = execute_prepared_runsim_campaign(session, prepared)
        accepted = RunSimCaseResult(execution.accepted.raw, tuple(artifact_requests))
        if _artifact_consumer is not None:
            _artifact_consumer(
                resolved.resolved_test_case,
                resolution.observation,
                accepted.artifacts,
            )
        systems, ue, gnb = _unpack_simulator_result(accepted.raw)
    return 0, systems, ue, gnb


__all__ = ["runSim_multiSlot"]
