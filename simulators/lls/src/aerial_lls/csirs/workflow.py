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

"""Prepared GPU CSI-RS TX/channel/UE-RX workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.runtime import (
    DeviceContext,
    DownlinkOwnerComponents,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
)
from aerial_lls.sim.slots.native_downlink import (
    OWNED_DOWNLINK_NUMERICAL_OPS,
    NativeDownlinkState,
    execute_native_downlink,
    prepare_native_downlink,
    project_native_downlink_stages,
)
from aerial_lls.sim.slots.stages import DownlinkSlotStages

from .config import CsirsCaseConfig, build_system, resolve_case


@dataclass(frozen=True, slots=True)
class CsirsCaseResult:
    case_id: int
    passed: bool
    detected: bool
    detection_error_count: int
    resource_grid: torch.Tensor
    simulator_result: Any
    rng_final_offset: int
    stages: DownlinkSlotStages | None = None

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="csirs")


class CsirsCasePlan(PreparedPlan[None, CsirsCaseResult]):
    """Prepare and execute one complete package-local CSI-RS case."""

    def __init__(
        self,
        case_id: int | CsirsCaseConfig,
        policy: ExecutionPolicy,
        *,
        capture_artifacts: bool = False,
        full_or_compact: bool = True,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.fidelity == "exact" and policy.precision != "fp64":
            raise ValueError("exact CSI-RS execution requires fp64 precision")
        if policy.mode == "compiled":
            raise ValueError("CSI-RS compiled execution is not accepted yet")
        resolved = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved, telemetry=telemetry)
        self.config = resolve_case(case_id) if isinstance(case_id, int) else case_id
        self.case_id = self.config.case_id
        self.capture_artifacts = bool(capture_artifacts)
        self.full_or_compact = bool(full_or_compact)
        self._configuration: Any = None
        self._native_state: NativeDownlinkState | None = None
        self.owner_components: DownlinkOwnerComponents | None = None

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda"

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return ()

    def _prepare(self) -> None:
        system = build_system(
            self.case_id,
            gen_tv=self.capture_artifacts,
            full_or_compact=self.full_or_compact,
        )
        if not isinstance(system.SimCtrl.genTV.slotIdx, list):
            system.SimCtrl.genTV.slotIdx = [system.SimCtrl.genTV.slotIdx]
        self._configuration = system
        self._native_state = prepare_native_downlink(
            system,
            copy_configuration=False,
            numerical_ops=OWNED_DOWNLINK_NUMERICAL_OPS,
        )
        self.owner_components = DownlinkOwnerComponents.create(int(system.SimCtrl.N_UE))

    def _run(self, inputs: None) -> CsirsCaseResult:
        del inputs
        if self._configuration is None or self._native_state is None:
            raise RuntimeError("CSI-RS plan was not prepared")
        assert self.owner_components is not None
        simulation = execute_native_downlink(self._native_state, self.owner_components)
        resource_grid = simulation.gNB.Phy.tx.Xtf
        return CsirsCaseResult(
            case_id=self.case_id,
            passed=bool(simulation.passFlag),
            detected=bool(simulation.detErr),
            detection_error_count=int(simulation.detectionErrorCount),
            resource_grid=resource_grid,
            stages=project_native_downlink_stages(self._native_state),
            simulator_result=simulation,
            rng_final_offset=int(simulation.SysPar.SimCtrl.matlabRngStream.offset),
        )

    def _reset(self) -> None:
        self._configuration = None
        self._native_state = None
        self.owner_components = None


__all__ = ["CsirsCasePlan", "CsirsCaseResult"]
