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

"""Prepared device-backed DLMIX TX/channel/RX execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias, runtime_checkable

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


@runtime_checkable
class DlMixResolvedConfig(Protocol):
    """Numerical view supplied by the Block-1 DLMIX resolver."""

    case_id: int

    @property
    def system(self) -> Any: ...

    @property
    def executable_tv_case(self) -> bool: ...

    @property
    def compact_tv_case(self) -> bool: ...

    @property
    def pattern_103_tv_case(self) -> bool: ...

    @property
    def pattern_107_tv_case(self) -> bool: ...

    def authorizes_execution_scope(self, scope: str) -> bool: ...


DlMixExecutionScope: TypeAlias = str
DlMixSelectorContext = Literal["numeric", "full", "compact"]


@dataclass(frozen=True, slots=True)
class DlMixCaseResult:
    """One accepted mixed-DL execution and its simulator products."""

    case_id: int
    passed: bool
    detected: bool
    detection_error_count: int
    resource_grid: torch.Tensor
    simulator_result: Any
    execution_scope: DlMixExecutionScope
    stages: DownlinkSlotStages | None = None

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="dlmix")


def _authorized(resolved: DlMixResolvedConfig, scope: DlMixExecutionScope) -> bool:
    return bool(resolved.authorizes_execution_scope(scope))


def _ue_controls(
    *,
    generate_tv: bool,
    execution_scope: DlMixExecutionScope,
    selector_context: DlMixSelectorContext,
    cuphy_enabled: bool,
    generate_ue_tv: bool | None,
    enable_ue_rx: bool | None,
) -> tuple[bool, bool]:
    """Resolve independent DLMIX UE-TV and UE-RX controls like LLS."""

    ue_tv = generate_tv and bool(generate_ue_tv)
    if enable_ue_rx is None:
        ue_rx = (
            generate_tv
            and execution_scope == "direct"
            and selector_context == "full"
            and cuphy_enabled
        )
    else:
        ue_rx = generate_tv and bool(enable_ue_rx)
    return ue_tv, ue_rx


class DlMixCasePlan(PreparedPlan[None, DlMixCaseResult]):
    """Prepare and execute one complete DLMIX slot on CPU or CUDA."""

    def __init__(
        self,
        case_id: int,
        policy: ExecutionPolicy,
        *,
        capture_artifacts: bool = False,
        execution_scope: DlMixExecutionScope = "direct",
        generate_ue_tv: bool | None = None,
        enable_ue_rx: bool | None = None,
        generate_yaml: bool | None = None,
        selector_context: DlMixSelectorContext = "numeric",
        rel_num: int = 10000,
        vary_prb_num: int = -1,
        resolved_case: DlMixResolvedConfig,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.fidelity == "exact" and (
            policy.precision != "fp64" or policy.resolved_noise_backend != "threefry"
        ):
            raise ValueError("exact DLMIX requires fp64/Threefry")
        if policy.fidelity == "fast" and (
            policy.precision,
            policy.resolved_noise_backend,
        ) not in {("fp32", "torch"), ("fp64", "threefry")}:
            raise ValueError("fast DLMIX requires fp32/Torch or GenTV fp64/Threefry")
        if policy.mode == "compiled":
            raise ValueError("DLMIX compiled execution is not accepted")
        if execution_scope not in {"direct", "compact", "full"}:
            if not execution_scope.startswith("pattern-"):
                raise ValueError(
                    f"unsupported DLMIX execution scope {execution_scope!r}"
                )
        if selector_context not in {"numeric", "full", "compact"}:
            raise ValueError(f"unsupported DLMIX selector context {selector_context!r}")
        if not isinstance(resolved_case, DlMixResolvedConfig):
            raise TypeError("DLMIX plan requires a resolved Block-1 configuration")
        if resolved_case.case_id != int(case_id):
            raise ValueError("resolved DLMIX case does not match the plan case")
        if not _authorized(resolved_case, execution_scope):
            if execution_scope == "direct":
                raise ValueError(
                    f"DLMIX case {case_id} is outside the direct executable TV catalog [100, 500)"
                )
            if execution_scope == "compact":
                raise ValueError(
                    f"DLMIX case {case_id} is outside the compact TV catalog"
                )
            if execution_scope == "full":
                raise ValueError(f"DLMIX case {case_id} is outside the full TV catalog")
            raise ValueError(
                f"DLMIX case {case_id} is not authorized by PERF {execution_scope}"
            )
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.case_id = int(case_id)
        self.capture_artifacts = bool(capture_artifacts)
        self.execution_scope = execution_scope
        self.generate_ue_tv = generate_ue_tv
        self.enable_ue_rx = enable_ue_rx
        self.generate_yaml = generate_yaml
        self.selector_context = selector_context
        self.rel_num = int(rel_num)
        self.vary_prb_num = int(vary_prb_num)
        self._resolved_case = resolved_case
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
        configuration = deepcopy(self._resolved_case.system)
        generate_tv = self.capture_artifacts
        generate_ue_tv, enable_ue_rx = _ue_controls(
            generate_tv=generate_tv,
            execution_scope=self.execution_scope,
            selector_context=self.selector_context,
            cuphy_enabled=bool(configuration.SimCtrl.genTV.cuPHY),
            generate_ue_tv=self.generate_ue_tv,
            enable_ue_rx=self.enable_ue_rx,
        )
        generate_yaml = generate_tv and bool(self.generate_yaml)
        configuration.SimCtrl.genTV.enable = int(generate_tv)
        configuration.SimCtrl.genTV.enableUE = int(generate_ue_tv)
        configuration.SimCtrl.genTV.genYamlCfg = int(generate_yaml)
        configuration.SimCtrl.enableUeRx = int(enable_ue_rx)
        configuration.SimCtrl.printCheckDet = int(enable_ue_rx)
        if not isinstance(configuration.SimCtrl.genTV.slotIdx, list):
            configuration.SimCtrl.genTV.slotIdx = [
                int(configuration.SimCtrl.genTV.slotIdx)
            ]
        self._configuration = configuration
        self._native_state = prepare_native_downlink(
            configuration,
            copy_configuration=False,
            numerical_ops=OWNED_DOWNLINK_NUMERICAL_OPS,
        )
        self.owner_components = DownlinkOwnerComponents.create(
            int(configuration.SimCtrl.N_UE)
        )

    def _run(self, inputs: None) -> DlMixCaseResult:
        del inputs
        if self._configuration is None or self._native_state is None:
            raise RuntimeError("DLMIX case plan was not prepared")
        assert self.owner_components is not None
        result = execute_native_downlink(self._native_state, self.owner_components)
        grid = result.gNB.Phy.tx.Xtf
        if not isinstance(grid, torch.Tensor):
            grid = torch.as_tensor(
                grid,
                dtype=self.policy.complex_dtype,
                device=self.context.device,
            )
        return DlMixCaseResult(
            case_id=self.case_id,
            passed=bool(result.passFlag),
            detected=bool(result.detErr),
            detection_error_count=int(result.detectionErrorCount),
            resource_grid=grid,
            stages=project_native_downlink_stages(self._native_state),
            simulator_result=result,
            execution_scope=self.execution_scope,
        )

    def _reset(self) -> None:
        self._configuration = None
        self._native_state = None
        self.owner_components = None


class DlMixSlotDriver:
    """Session adapter kept beside its mixed-slot composition owner."""

    def __new__(cls, *, resolved_case: object | None = None):
        from aerial_lls.sim.drivers.downlink.common import DownlinkWorkflowDriver

        if resolved_case is not None and not isinstance(
            resolved_case, DlMixResolvedConfig
        ):
            raise TypeError("resolved DLMIX driver input has an invalid type")

        def create_plan(workflow, policy, context, telemetry):
            selected = resolved_case or workflow.resolved_case
            if not isinstance(selected, DlMixResolvedConfig):
                raise TypeError("DLMIX workflow has no resolved Block-1 configuration")
            return DlMixCasePlan(
                workflow.case_id,
                policy,
                capture_artifacts=workflow.capture_artifacts,
                execution_scope=workflow.execution_scope,
                generate_ue_tv=workflow.generate_ue_tv,
                enable_ue_rx=workflow.enable_ue_rx,
                generate_yaml=workflow.generate_yaml,
                selector_context=workflow.selector_context,
                rel_num=workflow.rel_num,
                vary_prb_num=workflow.vary_prb_num,
                resolved_case=selected,
                context=context,
                telemetry=telemetry,
            )

        return DownlinkWorkflowDriver("dlmix", plan_factory=create_plan)


__all__ = [
    "DlMixCasePlan",
    "DlMixCaseResult",
    "DlMixExecutionScope",
    "DlMixResolvedConfig",
    "DlMixSlotDriver",
]
