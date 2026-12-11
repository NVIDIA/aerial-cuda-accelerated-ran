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

"""Session drivers for native owner-executed downlink workflows.

Topology, device, plan-cache, clock, transaction, result, and numerical-stage
ownership live in :class:`SimulationSession` and its resolved component owners.
Frozen donor artifacts remain validation oracles only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable, Mapping, Protocol

import torch

from aerial_lls.runtime import (
    CompletionToken,
    DeferredArtifactRequest,
    DeviceContext,
    DeviceRuntime,
    ExecutionPolicy,
    PlanSignature,
    PreparedPlan,
    ResultStorageDescriptor,
    RuntimeTelemetry,
    StageHook,
    WorkflowMetadata,
    capture_artifact_requests,
    numerical_stage_capture,
)
from aerial_lls.sim.drivers.contracts import (
    SessionAllocationSpec,
    SessionChannelDriver,
)
from aerial_lls.sim.slots.stages import (
    ChannelStageContext,
    DownlinkSlotStages,
    DownlinkStageView,
)

DOWNLINK_CHANNELS = frozenset({"ssb", "pdcch", "csirs", "pdsch", "dlmix"})


def downlink_ue_count(configuration: object) -> int:
    """Derive physical UE cardinality from accepted DL PDU ownership."""

    if isinstance(configuration, dict):
        sim_ctrl = configuration.get("SimCtrl", {})
        configured = sim_ctrl.get("N_UE") if isinstance(sim_ctrl, dict) else None
    else:
        sim_ctrl = getattr(configuration, "SimCtrl", None)
        configured = getattr(sim_ctrl, "N_UE", None)
    if configured is not None:
        count = int(configured)
        if count < 1:
            raise ValueError("downlink configuration requires at least one UE")
        return count

    maximum = -1
    for name in ("pdcch", "pdsch", "csirs"):
        values = (
            configuration.get(name, ())
            if isinstance(configuration, dict)
            else getattr(configuration, name, ())
        )
        for value in values or ():
            if isinstance(value, dict):
                index = value.get(
                    "idxUE", value.get("ue_index", value.get("idxUeg", 0))
                )
            else:
                index = getattr(
                    value,
                    "idxUE",
                    getattr(value, "ue_index", getattr(value, "idxUeg", 0)),
                )
            maximum = max(maximum, int(index))
    return maximum + 1 if maximum >= 0 else 1


def downlink_slot_index(configuration: object) -> int:
    """Return the first accepted GenTV slot without MATLAB ambiguity."""

    if isinstance(configuration, dict):
        value = configuration["SimCtrl"]["genTV"]["slotIdx"]
    else:
        value = configuration.SimCtrl.genTV.slotIdx
    if isinstance(value, (list, tuple)):
        value = value[0]
    return int(value)


@dataclass(frozen=True, slots=True)
class DownlinkAllocationSpec:
    """One visible PDU contribution inside an atomic mixed-DL workflow."""

    allocation_id: str
    channel: str
    ue_indices: tuple[int, ...]
    start_symbol: int | None = None
    symbol_count: int | None = None
    prb_start: int | None = None
    prb_count: int | None = None


def downlink_allocation_specs(
    configuration: object,
) -> tuple[DownlinkAllocationSpec, ...]:
    """Project authored DLMIX channel inventory without changing PDU order."""

    test_alloc = configuration.testAlloc
    specs: list[DownlinkAllocationSpec] = []

    def indices(value: object) -> tuple[int, ...]:
        selected = value.get("idxUE", 0)
        if isinstance(selected, (list, tuple)):
            return tuple(int(item) for item in selected)
        return (int(selected),)

    # Match config/updateAlloc.m and the live compatibility contribution order.
    # PDSCH consumes the accumulated CSI-RS PDU inventory, so this order is a
    # semantic dependency rather than display-only metadata.
    for channel in ("ssb", "pdcch", "csirs", "pdsch"):
        count = int(test_alloc.get(channel, 0))
        values = getattr(configuration, channel)
        values = values if isinstance(values, list) else [values]
        for pdu_index, pdu in enumerate(values[:count]):
            start_symbol = pdu.get("StartSymbolIndex")
            symbol_count = pdu.get("NrOfSymbols", pdu.get("DurationSymbols"))
            prb_start = pdu.get("rbStart", pdu.get("StartRB", pdu.get("BWPStart")))
            prb_count = pdu.get("rbSize", pdu.get("NrOfRBs", pdu.get("BWPSize")))
            specs.append(
                DownlinkAllocationSpec(
                    allocation_id=f"{channel}-{pdu_index}",
                    channel=channel,
                    ue_indices=indices(pdu),
                    start_symbol=None if start_symbol is None else int(start_symbol),
                    symbol_count=None if symbol_count is None else int(symbol_count),
                    prb_start=None if prb_start is None else int(prb_start),
                    prb_count=None if prb_count is None else int(prb_count),
                )
            )
    pdsch_values = configuration.pdsch
    pdsch_values = pdsch_values if isinstance(pdsch_values, list) else [pdsch_values]
    if any(
        int(pdu.get("prcdBf", 0)) > 0
        for pdu in pdsch_values[: int(test_alloc.get("pdsch", 0))]
    ):
        specs.append(
            DownlinkAllocationSpec(
                allocation_id="bfw-0",
                channel="bfw",
                ue_indices=tuple(range(downlink_ue_count(configuration))),
            )
        )
    return tuple(specs)


@dataclass(frozen=True, slots=True)
class DownlinkCaseWorkflow:
    channel: str
    case_id: int
    numerology: int
    ue_count: int = 1
    capture_artifacts: bool = False
    enable_ue_rx: bool | None = True
    full_or_compact: bool = True
    execution_scope: str = "direct"
    generate_ue_tv: bool | None = None
    generate_yaml: bool | None = None
    selector_context: str = "numeric"
    rel_num: int = 10000
    vary_prb_num: int = -1
    slot_index: int = 0
    topology_ue_indices: tuple[int, ...] = ()
    allocation_specs: tuple[DownlinkAllocationSpec, ...] = ()
    project_allocation_results: bool = True
    resolved_case: object | None = None

    @property
    def composite_channel(self) -> str | None:
        return "dlmix" if self.channel == "dlmix" else None

    def __post_init__(self) -> None:
        if self.channel not in DOWNLINK_CHANNELS:
            raise ValueError(f"unsupported downlink channel {self.channel!r}")
        if (
            self.case_id < 0
            or self.numerology < 0
            or self.ue_count < 1
            or self.slot_index < 0
        ):
            raise ValueError("downlink case, numerology, and UE count are invalid")
        indices = tuple(int(value) for value in self.topology_ue_indices)
        if indices and (
            len(indices) != self.ue_count
            or len(indices) != len(set(indices))
            or any(value < 0 for value in indices)
        ):
            raise ValueError(
                "downlink topology UE indices must uniquely match the UE count"
            )
        object.__setattr__(self, "topology_ue_indices", indices)
        object.__setattr__(self, "allocation_specs", tuple(self.allocation_specs))
        if self.allocation_specs and self.channel != "dlmix":
            raise ValueError("explicit mixed-DL allocations require the DLMIX workflow")


@dataclass(frozen=True, slots=True)
class DownlinkSessionState:
    version: int = 0
    last_case_id: int | None = None


@dataclass(frozen=True, slots=True)
class PreparedDownlinkExecution:
    workflow: DownlinkCaseWorkflow
    signature: PlanSignature
    plan: PreparedPlan[None, object]
    stage_hook: StageHook | None = None


@dataclass(frozen=True, slots=True)
class AcceptedDownlinkExecution:
    workflow: DownlinkCaseWorkflow
    signature: PlanSignature
    accepted: object
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    artifacts: tuple[DeferredArtifactRequest, ...] = ()
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


@dataclass(frozen=True, slots=True)
class CapturedDownlinkRun:
    accepted: object
    artifacts: tuple[DeferredArtifactRequest, ...]


class DownlinkPlanFactory(Protocol):
    """Construct one channel plan without direction-wide dispatch."""

    def __call__(
        self,
        workflow: DownlinkCaseWorkflow,
        policy: ExecutionPolicy,
        context: DeviceContext,
        telemetry: RuntimeTelemetry,
    ) -> PreparedPlan[None, object]: ...


class AcceptedDownlinkWorkflowAdapter:
    def __init__(
        self,
        runtime: DeviceRuntime,
        workflow: DownlinkCaseWorkflow,
        *,
        plan_factory: DownlinkPlanFactory,
        stage_hook: StageHook | None = None,
    ) -> None:
        self.runtime = runtime
        self.workflow = workflow
        self.plan_factory = plan_factory
        self.stage_hook = stage_hook
        self.signature = PlanSignature.create(
            f"{workflow.channel}.accepted-composite",
            replace(workflow, resolved_case=None),
            runtime.policy,
        )

    def _factory(
        self, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> PreparedPlan[None, object]:
        return self.plan_factory(
            self.workflow,
            self.runtime.policy,
            context,
            telemetry,
        )

    def prepare(self, request: object | None = None) -> PreparedDownlinkExecution:
        if request is not None:
            raise ValueError("downlink case workflows do not accept a payload")
        plan = self.runtime.plan_cache.resolve(self.signature, self._factory)
        plan.prepare()
        return PreparedDownlinkExecution(
            workflow=self.workflow,
            signature=self.signature,
            plan=plan,
            stage_hook=self.stage_hook,
        )

    @staticmethod
    def apply(prepared: PreparedDownlinkExecution) -> CapturedDownlinkRun:
        # DLMIX does not own a second serialization schema.  Capture the
        # SSB/PDCCH/PDSCH/CSI-RS requests in simulation order so the terminal
        # artifact layer delegates to each channel's MATLAB-aligned writer.
        with capture_artifact_requests() as requests:
            with numerical_stage_capture(prepared.stage_hook):
                accepted = prepared.plan.run(None)
        return CapturedDownlinkRun(accepted, tuple(requests))

    @staticmethod
    def assemble(
        prepared: PreparedDownlinkExecution, accepted: object
    ) -> AcceptedDownlinkExecution:
        if not isinstance(accepted, CapturedDownlinkRun):
            raise TypeError("downlink adapter requires a captured run")
        grid = getattr(accepted.accepted, "resource_grid", None)
        bindings = (
            MappingProxyType({"phy_du.resource_grid": grid})
            if isinstance(grid, torch.Tensor)
            else MappingProxyType({})
        )
        return AcceptedDownlinkExecution(
            workflow=prepared.workflow,
            signature=prepared.signature,
            accepted=accepted.accepted,
            trace_bindings=bindings,
            lease=prepared.plan.lease_result(),
            artifacts=accepted.artifacts,
        )


class DownlinkWorkflowDriver(SessionChannelDriver):
    direction = "dl"
    audited_rng = False
    publishes_shared_state = False

    def __init__(
        self,
        channel: str,
        *,
        plan_factory: DownlinkPlanFactory,
    ) -> None:
        if channel not in DOWNLINK_CHANNELS:
            raise ValueError(f"unsupported downlink channel {channel!r}")
        self.channel = channel
        self.plan_factory = plan_factory

    def composite_allocations(
        self, workflow: object
    ) -> tuple[SessionAllocationSpec, ...]:
        if not isinstance(workflow, DownlinkCaseWorkflow):
            raise TypeError("downlink workflow has an invalid type")
        return tuple(
            SessionAllocationSpec(
                value.allocation_id,
                value.channel,
                value.ue_indices,
            )
            for value in workflow.allocation_specs
        )

    @staticmethod
    def project_composite_atomically(workflow: object) -> bool:
        if not isinstance(workflow, DownlinkCaseWorkflow):
            raise TypeError("downlink workflow has an invalid type")
        return not workflow.project_allocation_results

    @staticmethod
    def composite_slot_index(workflow: object) -> int | None:
        if not isinstance(workflow, DownlinkCaseWorkflow):
            raise TypeError("downlink workflow has an invalid type")
        return workflow.slot_index

    @staticmethod
    def initial_state() -> DownlinkSessionState:
        return DownlinkSessionState()

    @staticmethod
    def reset_state(committed: object) -> DownlinkSessionState:
        if not isinstance(committed, DownlinkSessionState):
            raise TypeError("downlink committed state has an invalid type")
        return DownlinkSessionState(version=committed.version + 1)

    @staticmethod
    def state_version(state: object) -> int:
        if not isinstance(state, DownlinkSessionState):
            raise TypeError("downlink session state has an invalid type")
        return state.version

    def metadata(self, workflow: object) -> WorkflowMetadata:
        if not isinstance(workflow, DownlinkCaseWorkflow):
            raise TypeError("downlink workflow has an invalid type")
        if workflow.channel != self.channel:
            raise ValueError("downlink workflow does not match its driver")
        return WorkflowMetadata(
            channel=self.channel,
            kind="mixed" if self.channel == "dlmix" else "single",
            logical_slot_count=1,
            numerology=workflow.numerology,
            ue_indices=(
                workflow.topology_ue_indices or tuple(range(workflow.ue_count))
            ),
            case_ids=(workflow.case_id,),
        )

    def create_adapter(
        self,
        runtime: DeviceRuntime,
        workflow: object,
        *,
        stage_hook: StageHook | None,
    ) -> AcceptedDownlinkWorkflowAdapter:
        if not isinstance(workflow, DownlinkCaseWorkflow):
            raise TypeError("downlink workflow has an invalid type")
        return AcceptedDownlinkWorkflowAdapter(
            runtime,
            workflow,
            plan_factory=self.plan_factory,
            stage_hook=stage_hook,
        )

    @staticmethod
    def create_request(
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: Callable[[int], object],
    ) -> None:
        del workflow, entities_for_ue
        if payload is not None:
            raise ValueError("downlink case workflows do not accept a payload")
        return None

    @staticmethod
    def final_rng_offset(accepted: object) -> torch.Tensor:
        if isinstance(accepted, CapturedDownlinkRun):
            accepted = accepted.accepted
        value = int(getattr(accepted, "rng_final_offset", 0))
        grid = getattr(accepted, "resource_grid", None)
        device = grid.device if isinstance(grid, torch.Tensor) else "cpu"
        return torch.tensor(value, dtype=torch.int64, device=device)

    @staticmethod
    def candidate_state(
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> DownlinkSessionState:
        del accepted, signature, plan_state
        if not isinstance(committed, DownlinkSessionState):
            raise TypeError("downlink committed state has an invalid type")
        if not isinstance(workflow, DownlinkCaseWorkflow):
            raise TypeError("downlink workflow has an invalid type")
        return DownlinkSessionState(committed.version + 1, workflow.case_id)

    @staticmethod
    def project_stages(
        context: ChannelStageContext, execution: object
    ) -> DownlinkStageView:
        accepted = getattr(execution, "accepted", None)
        stages = getattr(accepted, "stages", None)
        if not isinstance(stages, DownlinkSlotStages):
            raise TypeError("downlink execution has no typed stage projection")
        expected_indices = set(context.ue_indices)
        actual_indices = {value.ue_index for value in stages.ue_rx_inputs}
        if expected_indices and not expected_indices.issubset(actual_indices):
            raise ValueError(
                "downlink stage UE inventory does not match the allocation"
            )
        return DownlinkStageView(context=context, stages=stages)


def resolve_downlink_slot(
    workflow: DownlinkCaseWorkflow,
    *,
    topology: object,
) -> object:
    """Bind one accepted DL workflow to the common resolved-slot contract."""

    from aerial_lls.sim.control.scheduling import (
        AllocationId,
        ResolvedAllocationDependency,
        ResolvedSlot,
        ResourceFootprint,
        ScheduledAllocation,
    )
    from aerial_lls.sim.session import SimulationTopology
    from aerial_lls.sim.topology import ResolvedScenario

    if not isinstance(topology, (SimulationTopology, ResolvedScenario)):
        raise TypeError("downlink topology must be a resolved simulation topology")

    def entity(index: int):
        return (
            topology.entities_for_ue_index(index, direction="dl")
            if isinstance(topology, ResolvedScenario)
            else topology.entities_for_ue_index(index)
        )

    entities = entity(0)
    if workflow.allocation_specs:
        allocations = []
        for spec in workflow.allocation_specs:
            bound = tuple(entity(index) for index in spec.ue_indices)
            primary = bound[0]
            allocations.append(
                ScheduledAllocation(
                    allocation_id=AllocationId(spec.allocation_id),
                    channel=spec.channel,
                    ue_id=primary.ue_id,
                    cell_id=primary.cell_id,
                    radio_unit_id=primary.radio_unit_id,
                    radio_link_id=primary.radio_link_id,
                    footprint=ResourceFootprint(
                        "regular_grid",
                        0,
                        start_symbol=spec.start_symbol,
                        symbol_count=spec.symbol_count,
                        prb_start=spec.prb_start,
                        prb_count=spec.prb_count,
                    ),
                    workflow=workflow,
                    related_ue_ids=tuple(value.ue_id for value in bound),
                )
            )
        ids = {str(value.allocation_id) for value in allocations}
        bfw_id = "bfw-0"
        dependencies = []
        if bfw_id in ids:
            dependencies.append(
                ResolvedAllocationDependency(
                    producer_id="srs-estimates",
                    consumer_id=bfw_id,
                    kind="channel-estimates",
                    external_producer=True,
                )
            )
            dependencies.extend(
                ResolvedAllocationDependency(bfw_id, value, "beam-weights")
                for value in ids
                if value.startswith("pdsch-")
            )
        return ResolvedSlot(
            slot_index=workflow.slot_index,
            numerology=workflow.numerology,
            allocations=tuple(allocations),
            dependencies=tuple(dependencies),
        )
    return ResolvedSlot.single(
        allocation_id=f"{workflow.channel}-{workflow.case_id}",
        channel=workflow.channel,
        workflow=workflow,
        numerology=workflow.numerology,
        ue_id=entities.ue_id,
        cell_id=entities.cell_id,
        radio_unit_id=entities.radio_unit_id,
        radio_link_id=entities.radio_link_id,
        slot_index=workflow.slot_index,
    )


__all__ = [
    "AcceptedDownlinkExecution",
    "AcceptedDownlinkWorkflowAdapter",
    "CapturedDownlinkRun",
    "DOWNLINK_CHANNELS",
    "DownlinkCaseWorkflow",
    "DownlinkAllocationSpec",
    "DownlinkPlanFactory",
    "DownlinkSessionState",
    "DownlinkWorkflowDriver",
    "PreparedDownlinkExecution",
    "downlink_slot_index",
    "downlink_allocation_specs",
    "downlink_ue_count",
    "resolve_downlink_slot",
]
