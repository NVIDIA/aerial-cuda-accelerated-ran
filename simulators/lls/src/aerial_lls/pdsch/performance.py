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

"""Channel-owned PDSCH performance numerical execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Mapping, TypeVar

from aerial_lls.pdsch.performance_config import (
    PDSCH_PERFORMANCE_CFG,
    PdschPerformanceRow,
    build_performance_system,
    configure_performance_cdl,
    performance_case_ids,
    performance_row,
    performance_rows,
    performance_srs_pdu,
)
from aerial_lls.runtime import (
    CallablePerformancePointExecutor,
    DownlinkOwnerComponents,
    ExecutionPolicy,
    PerformanceSweepContract,
    PerformanceSweepPoint,
    PerformanceSweepRunner,
    PerformanceSweepStrategy,
)
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.sim.runsim.configuration import resolve_runsim_configuration
from aerial_lls.sim.runsim.executor import (
    RunSimWorkflow,
    RunSimWorkflowDriver,
    execute_prepared_runsim_campaign,
    prepare_runsim_campaign,
)
from aerial_lls.sim.session.session import SimulationSession
from aerial_lls.sim.slots.native_downlink import (
    execute_native_downlink,
    prepare_native_downlink,
)

ProjectedPointT = TypeVar("ProjectedPointT")


def system_for_snr_offset(template: object, row: object, offset: float) -> object:
    """Clone one initialized PDSCH case and update only its channel SNR."""

    system = deepcopy(template)
    snr = float(offset) if float(offset) == 1000 else float(row[4]) + float(offset)
    for channel in system.Chan:
        channel.SNR = snr
    return system


def execute_performance_system(
    system: object,
    *,
    telemetry_observer: Callable[[Mapping[str, int]], None] | None = None,
) -> object:
    """Select and execute the numerical owner graph required by the case."""

    ue_count = int(system.SimCtrl.N_UE)
    if int(getattr(system.SimCtrl, "enableUlDlCoSim", 0)):
        srs_estimator = getattr(
            getattr(system.SimCtrl, "alg", None), "srs_chEst_alg_selector", 0
        )
        if int(srs_estimator) in (1, 2) and not int(
            getattr(system.SimCtrl, "BfKnownChannel", 0)
        ):
            # Estimated-channel beamforming needs no clean-reference SRS pass.
            # Known-channel beamforming reads srsOutput_noNoise from that pass.
            system.SimCtrl.checkSrsHestErr = 0
            # Retained SRS beamforming state is refreshed only every
            # nSlotSrsUpdate slots. Intermediate estimates do not affect the
            # PDSCH performance result, so reuse the retained output there.
            system.SimCtrl.performanceSrsStateReuse = 1
        active = RuntimeConfig.create(workload="performance")
        policy = ExecutionPolicy(
            device=str(active.device),
            fidelity=active.fidelity,
            precision=active.precision,
            noise_backend=active.noise_backend,
            torch_threads=active.torch_threads,
        )
        resolved = resolve_runsim_configuration(system, source="pdsch-performance")
        workflow = RunSimWorkflow(
            configuration=resolved,
            signature_key=resolved.signature_sha256,
            numerology=resolved.numerology,
            logical_slot_count=resolved.logical_slot_count,
            ue_count=resolved.ue_count,
        )
        with SimulationSession(
            policy,
            topology=resolved.topology,
            channel_drivers=(RunSimWorkflowDriver(),),
            rng_shadow_validation=False,
        ) as session:
            prepared = prepare_runsim_campaign(session, workflow, reusable=False)
            execution = execute_prepared_runsim_campaign(session, prepared)
            if telemetry_observer is not None:
                telemetry_observer(session.device_runtime.telemetry.snapshot().counters)
            return execution.accepted.raw
    native_state = prepare_native_downlink(system)
    return execute_native_downlink(
        native_state, DownlinkOwnerComponents.create(ue_count)
    )


@dataclass(frozen=True, slots=True)
class PdschPerformanceSweepPoint:
    """One accepted native DL or co-simulation result at an SNR offset."""

    offset_db: float
    system: object
    result: object


DOWNLINK_PERFORMANCE_SWEEP_CONTRACT = PerformanceSweepContract(
    strategy=PerformanceSweepStrategy.NATIVE_DOWNLINK,
    plan_lifetime="point",
    mutable_state_reset="construct a fresh native DL owner graph per SNR point",
    rng_lifetime="point",
    entity_binding="PDSCH UE allocation(s), PHY-DU, and RU downlink graph",
    telemetry="native downlink owner-component telemetry",
    result_projection="PdschPerformanceSweepPoint",
)


COSIM_PERFORMANCE_SWEEP_CONTRACT = PerformanceSweepContract(
    strategy=PerformanceSweepStrategy.NATIVE_RUNSIM,
    plan_lifetime="point",
    mutable_state_reset="construct a fresh native RUNSIM owner graph per SNR point",
    rng_lifetime="point",
    entity_binding="co-simulated DL/UL UEs, PHY-DU, and RU graph",
    telemetry="native RUNSIM owner-component telemetry",
    result_projection="PdschPerformanceSweepPoint",
)


def run_pdsch_performance_sweep(
    template: object,
    row: object,
    offsets_db: tuple[float, ...],
    *,
    telemetry_observer: Callable[[Mapping[str, int]], None] | None = None,
    point_projector: Callable[[PdschPerformanceSweepPoint], ProjectedPointT]
    | None = None,
) -> tuple[PdschPerformanceSweepPoint | ProjectedPointT, ...]:
    """Run an ordered PDSCH sweep through its declared native owner graph."""

    cosim = bool(int(getattr(template.SimCtrl, "enableUlDlCoSim", 0)))
    owner = "runsim" if cosim else "downlink"
    work = tuple(
        PerformanceSweepPoint(
            identity=f"pdsch-{owner}-snr-{index}",
            signature=f"pdsch-{owner}-point-{index}",
            value=float(offset),
        )
        for index, offset in enumerate(offsets_db)
    )
    contract = (
        COSIM_PERFORMANCE_SWEEP_CONTRACT
        if cosim
        else DOWNLINK_PERFORMANCE_SWEEP_CONTRACT
    )

    def execute_offset(
        offset: float,
    ) -> PdschPerformanceSweepPoint | ProjectedPointT:
        system = system_for_snr_offset(template, row, offset)
        numerical_result = execute_performance_system(
            system, telemetry_observer=telemetry_observer
        )
        raw_point = PdschPerformanceSweepPoint(
            offset,
            system,
            numerical_result,
        )
        if point_projector is None:
            return raw_point
        try:
            return point_projector(raw_point)
        finally:
            # Regression projectors return host-only values. Drop every
            # numerical owner before PerformanceSweepRunner starts the next
            # SNR point so CUDA tensors/graphs cannot accumulate across the
            # sweep.
            del raw_point
            del numerical_result
            del system

    def executor_factory(_point):
        return CallablePerformancePointExecutor(execute_offset)

    return PerformanceSweepRunner(contract).run(work, executor_factory)


__all__ = [
    "COSIM_PERFORMANCE_SWEEP_CONTRACT",
    "DOWNLINK_PERFORMANCE_SWEEP_CONTRACT",
    "PDSCH_PERFORMANCE_CFG",
    "PdschPerformanceRow",
    "PdschPerformanceSweepPoint",
    "build_performance_system",
    "configure_performance_cdl",
    "execute_performance_system",
    "performance_case_ids",
    "performance_row",
    "performance_rows",
    "performance_srs_pdu",
    "run_pdsch_performance_sweep",
    "system_for_snr_offset",
]
