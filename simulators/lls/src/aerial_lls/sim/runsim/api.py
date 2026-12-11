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

"""Reusable API for one YAML-authored aerial_lls simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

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
from aerial_lls.sim.configuration.updateAlgFlag import updateAlgFlag
from aerial_lls.sim.control.detection import checkDetError
from aerial_lls.sim.errors import ScenarioSchemaError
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


def _empty_test_allocation() -> Any:
    return struct(
        dl=0,
        ul=0,
        ssb=0,
        pdcch=0,
        pdsch=0,
        csirs=0,
        prach=0,
        pucch=0,
        pusch=0,
        srs=0,
        bfw=0,
    )


def _runtime_yaml_values(value: Any) -> Any:
    """Restore MATLAB index semantics after YAML's generic float parsing."""

    if isinstance(value, dict):
        return {key: _runtime_yaml_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_runtime_yaml_values(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _normalize_gen_tv_slot_idx(system: Any) -> None:
    value = system.SimCtrl.genTV.slotIdx
    if not isinstance(value, (list, tuple, np.ndarray)):
        system.SimCtrl.genTV.slotIdx = [int(value)]


def _validate_runtime_document(document: Any, defaults: Any) -> None:
    """Fail closed when YAML introduces an unsupported top-level owner."""

    if not isinstance(document, dict):
        raise ScenarioSchemaError("RUNSIM YAML root must be a mapping")
    unknown = sorted(set(document) - set(defaults))
    if unknown:
        raise ScenarioSchemaError("unknown RUNSIM YAML fields: " + ", ".join(unknown))


def _unpack_simulator_result(result: Any) -> tuple[Any, list[Any], Any]:
    if isinstance(result, dict) and {"SysPar", "UE", "gNB"}.issubset(result):
        return result["SysPar"], result["UE"], result["gNB"]
    if isinstance(result, tuple) and len(result) == 3:
        return result
    raise TypeError(
        "RUNSIM must return (SysPar, UE, gNB) or a compatible result struct"
    )


def runSim(
    cfgFileName: str | Path | None = None,
    tvFileName: str | None = None,
    rxFileName: str | None = None,
    *,
    _policy: ExecutionPolicy | None = None,
    _prepare_dependencies: Callable[[Any], None] | None = None,
    _artifact_consumer: Callable[[object, object, tuple[object, ...]], object]
    | None = None,
) -> tuple[int, Any, list[Any], Any]:
    """LLS programmatic RUNSIM entry point."""

    authored_paths: tuple[tuple[str, ...], ...] = ()
    if cfgFileName is None:
        allocation = struct(dl=1, ul=0, ssb=1, pdcch=1, pdsch=1, csirs=1)
        system = initSysPar(allocation, rng_stream=matlab_global_rng())
    else:
        system = initSysPar(_empty_test_allocation(), rng_stream=matlab_global_rng())
        document = from_plain(_runtime_yaml_values(ReadYaml(Path(cfgFileName)) or {}))
        _validate_runtime_document(document, system)
        authored = set(document_leaf_paths(document))
        system = updateStruct(system, document)
        _normalize_gen_tv_slot_idx(system)
        print(f"\nRead config from {cfgFileName}")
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
        if rxFileName is not None:
            system.SimCtrl.capSamp.enable = 1
            system.SimCtrl.capSamp.fileName = rxFileName
            authored.update(
                {
                    "SimCtrl.capSamp.enable",
                    "SimCtrl.capSamp.fileName",
                }
            )
        authored_paths = (tuple(sorted(authored)),)

    if system.SimCtrl.capSamp.enable:
        system.SimCtrl.enableUeRx = 1
    system = updateAlgFlag(system)
    system.SimCtrl.matlabRngStream = reset_matlab_global_rng(
        int(system.SimCtrl.seed), generator="threefry"
    )
    if _prepare_dependencies is not None:
        _prepare_dependencies(system)
    if _policy is None:
        active = RuntimeConfig.create(workload="gentv")
        _policy = ExecutionPolicy(
            device=str(active.device),
            fidelity=active.fidelity,
            precision=active.precision,
            noise_backend=active.noise_backend,
            torch_threads=active.torch_threads,
        )
    resolution = resolve_runsim_workload(
        system,
        execution_policy=_policy,
        source=f"single:{cfgFileName!s}:{tvFileName!s}:{rxFileName!s}",
        source_kind=(
            Block1SourceKind.TYPED if cfgFileName is None else Block1SourceKind.YAML
        ),
        authored_paths=authored_paths,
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
        system, ue, gnb = _unpack_simulator_result(accepted.raw)
    allocation = system.testAlloc
    print("\nChannel: ssb pdcch pdsch csirs prach pucch pusch srs")
    print("----------------------------------------------------")
    print(
        "Alloc: "
        f"{allocation.ssb:4d} {allocation.pdcch:4d}  {allocation.pdsch:4d}  "
        f"{allocation.csirs:4d}  {allocation.prach:4d}  {allocation.pucch:4d}  "
        f"{allocation.pusch:4d} {allocation.srs:4d}\n"
    )
    error_flag = int(bool(checkDetError(allocation, system.SimCtrl, 1)))
    return error_flag, system, ue, gnb


__all__ = ["runSim"]
