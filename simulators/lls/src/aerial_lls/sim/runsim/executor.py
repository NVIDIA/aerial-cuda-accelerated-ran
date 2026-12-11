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

"""Transactional session bridge for accepted RUNSIM composite schedules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, Mapping

import torch

from aerial_lls.runtime import (
    CompletionToken,
    DeferredArtifactRequest,
    DeviceContext,
    DeviceRuntime,
    ExecutionPolicy,
    PersistentTensorState,
    PlanSignature,
    PreparedPlan,
    ResolvedWorkload,
    ResultStorageDescriptor,
    RunSimOwnerComponents,
    RuntimeTelemetry,
    StageHook,
    TensorStateSnapshot,
    WorkflowMetadata,
    discard_artifact_requests,
    standard_channel_state,
)
from aerial_lls.sim.drivers.contracts import SessionChannelDriver
from aerial_lls.sim.runsim.configuration import (
    ResolvedRunSimConfiguration,
    RunSimSlotSpec,
)
from aerial_lls.sim.runsim.native_executor import (
    NativeRunSimExecution,
    NativeRunSimSnapshot,
    execute_native_runsim_slot,
    prepare_native_runsim,
    restore_native_runsim,
    snapshot_native_runsim,
)

if TYPE_CHECKING:
    from aerial_lls.sim.session.session import SimulationSession


@dataclass(frozen=True, slots=True)
class RunSimWorkflow:
    configuration: ResolvedRunSimConfiguration
    signature_key: str
    numerology: int = 0
    logical_slot_count: int = 1
    ue_count: int = 1
    simulator: Callable[[object], object] | None = None
    slot_ordinal: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, ResolvedRunSimConfiguration):
            raise TypeError("RUNSIM workflow requires resolved configuration")
        if self.signature_key != self.configuration.signature_sha256:
            raise ValueError(
                "RUNSIM signature key must match the resolved configuration"
            )
        if self.numerology < 0 or self.logical_slot_count < 1 or self.ue_count < 1:
            raise ValueError("RUNSIM timing or UE cardinality is invalid")
        if self.slot_ordinal is not None and not (
            0 <= self.slot_ordinal < self.configuration.logical_slot_count
        ):
            raise ValueError("RUNSIM slot ordinal is outside the resolved campaign")

    def logical_slots(self) -> tuple[RunSimWorkflow, ...]:
        """Return one immutable workflow per common slot transaction."""

        return tuple(
            replace(self, slot_ordinal=slot.ordinal)
            for slot in self.configuration.slots
        )

    @property
    def slot_spec(self) -> RunSimSlotSpec:
        if self.slot_ordinal is None:
            raise RuntimeError("RUNSIM campaign workflow is not bound to one slot")
        return self.configuration.slots[self.slot_ordinal]


def runsim_workflow_from_resolved(workload: ResolvedWorkload) -> RunSimWorkflow:
    """Adapt the common Block-1 product to the RUNSIM Block-2 workflow."""

    if not isinstance(workload, ResolvedWorkload):
        raise TypeError("RUNSIM execution requires ResolvedWorkload")
    configuration = workload.resolved
    if not isinstance(configuration, ResolvedRunSimConfiguration):
        raise TypeError("resolved workload does not contain RUNSIM configuration")
    if tuple(run.value for run in workload.runs) != configuration.slots:
        raise ValueError("RUNSIM workload run schedule is inconsistent")
    return RunSimWorkflow(
        configuration=configuration,
        signature_key=workload.fingerprint,
        numerology=configuration.numerology,
        logical_slot_count=configuration.logical_slot_count,
        ue_count=configuration.ue_count,
    )


@dataclass(frozen=True, slots=True)
class PreparedRunSimCampaign:
    """Finite RUNSIM slot sequence with an explicit execution contract."""

    workflow: RunSimWorkflow
    logical_slots: tuple[RunSimWorkflow, ...]
    signature: PlanSignature
    reusable: bool


def prepare_runsim_campaign(
    session: SimulationSession,
    workflow: RunSimWorkflow,
    *,
    reusable: bool | None = None,
) -> PreparedRunSimCampaign:
    """Prepare one resolved RUNSIM campaign for one-shot or reusable use.

    Eager campaigns are one-shot by default: preparation reserves the plan,
    while request-dependent numerical discovery happens in the only committed
    execution. Callers that explicitly request reuse preflight the complete
    campaign and seal it before execution. One-shot graph callers may opt out
    and let their sole committed execution materialize the graph lazily.
    """

    if not isinstance(workflow, RunSimWorkflow):
        raise TypeError("RUNSIM preparation requires a RunSimWorkflow")
    logical_slots = workflow.logical_slots()
    if not logical_slots:
        raise RuntimeError("resolved RUNSIM campaign contains no logical slots")
    graph_mode = session.policy.mode in ("graph", "cuda_graph")
    sealed_reuse = graph_mode if reusable is None else bool(reusable)
    # A RUNSIM plan is keyed by the complete resolved campaign rather than by
    # slot ordinal. Preparing its first typed request resolves that one plan;
    # RunSimPlan.preflight() then walks the complete ordered campaign so every
    # request-dependent child signature exists before the session is sealed.
    if sealed_reuse:
        # Artifact-producing numerical paths declare deferred requests during
        # reversible preflight. Discard those declarations; only committed
        # measured slots may cross to Block 3.
        with discard_artifact_requests() as preflight_artifacts:
            signature = session.prepare_channel("runsim", logical_slots[0])
        session.device_runtime.telemetry.increment(
            "preflight_artifact_discard_count", len(preflight_artifacts)
        )
        session.seal()
        session.device_runtime.telemetry.increment(
            "runsim_sealed_campaign_prepare_count"
        )
    else:
        signature = session.prepare_channel("runsim", logical_slots[0], preflight=False)
        session.device_runtime.telemetry.increment(
            "runsim_one_shot_campaign_prepare_count"
        )
    return PreparedRunSimCampaign(
        workflow=workflow,
        logical_slots=logical_slots,
        signature=signature,
        reusable=sealed_reuse,
    )


def execute_prepared_runsim_campaign(
    session: SimulationSession,
    prepared: PreparedRunSimCampaign,
) -> AcceptedRunSimExecution:
    """Execute every slot under its one-shot or sealed-reuse contract."""

    if not isinstance(prepared, PreparedRunSimCampaign):
        raise TypeError("RUNSIM execution requires a prepared campaign")
    if prepared.reusable:
        if not session.sealed:
            raise RuntimeError("reusable RUNSIM execution requires a sealed session")
    else:
        if session.sealed:
            raise RuntimeError("one-shot RUNSIM execution requires an open session")
        if session.results.records:
            raise RuntimeError("one-shot RUNSIM campaign has already been consumed")
    telemetry = session.device_runtime.telemetry
    before = telemetry.snapshot().counters
    if not prepared.reusable:
        telemetry.increment("runsim_one_shot_snapshot_skip_count")
    execution = None
    for slot_workflow in prepared.logical_slots:
        execution = session.run_channel(
            "runsim",
            slot_workflow,
            rollback_on_failure=prepared.reusable,
        )
    if execution is None:
        raise RuntimeError("prepared RUNSIM campaign contains no logical slots")
    after = telemetry.snapshot().counters
    if prepared.reusable:
        for counter in ("resource_registration_count", "graph_capture_count"):
            created = int(after.get(counter, 0)) - int(before.get(counter, 0))
            if created:
                raise RuntimeError(
                    "sealed RUNSIM execution created a new runtime resource: "
                    f"{counter}={created}"
                )
    else:
        telemetry.increment("runsim_one_shot_campaign_execute_count")
    if not isinstance(execution, AcceptedRunSimExecution):
        raise TypeError("RUNSIM session returned an invalid accepted execution")
    return execution


@dataclass(frozen=True, slots=True)
class RunSimSlotRequest:
    """Typed per-slot input passed through the common execution adapter."""

    slot: RunSimSlotSpec


@dataclass(frozen=True, slots=True)
class RunSimCaseResult:
    raw: object
    artifacts: tuple[DeferredArtifactRequest, ...] = ()

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="runsim")


@dataclass(frozen=True, slots=True)
class RunSimPlanSnapshot:
    persistent: TensorStateSnapshot
    native: NativeRunSimSnapshot | None


class RunSimPlan(PreparedPlan[RunSimSlotRequest | None, RunSimCaseResult]):
    def __init__(
        self,
        workflow: RunSimWorkflow,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext,
        telemetry: RuntimeTelemetry,
    ) -> None:
        super().__init__(policy, context=context, telemetry=telemetry)
        self.workflow = workflow
        self._template: ResolvedRunSimConfiguration | None = None
        self._persistent_state: PersistentTensorState | None = None
        self._native_execution: NativeRunSimExecution | None = None
        self.owner_components = RunSimOwnerComponents.create(workflow.ue_count)

    @property
    def graph_supported(self) -> bool:
        """RUNSIM delegates fixed numerical regions to accepted stage graphs."""

        return True

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return ()

    def _prepare(self) -> None:
        self._template = self.workflow.configuration
        self._persistent_state = standard_channel_state(
            self.context.device, include_harq=True
        )
        if self.workflow.simulator is None:
            self._native_execution = prepare_native_runsim(
                self._template, self.owner_components
            )

    def preflight(self, operation: Callable[[], object]) -> None:
        """Materialize every structural slot variant before campaign seal."""

        slots = self.workflow.configuration.slots
        if len(slots) == 1:
            super().preflight(operation)
            self.telemetry.increment("runsim_preflight_slot_count")
            return

        def preflight_campaign() -> tuple[RunSimCaseResult, ...]:
            return tuple(self.run(RunSimSlotRequest(slot)) for slot in slots)

        # The base preflight owns one snapshot/restore around the whole
        # sequence. This is essential for HARQ/channel/RNG-dependent later
        # slots: independently restoring before each slot would not reproduce
        # their real request-dependent resource selection.
        super().preflight(preflight_campaign)
        self.telemetry.increment("runsim_preflight_slot_count", len(slots))

    def _run(self, inputs: RunSimSlotRequest | None) -> RunSimCaseResult:
        if self._template is None:
            raise RuntimeError("RUNSIM plan is not prepared")
        simulator = self.workflow.simulator
        if simulator is not None:
            # Explicit injection is retained solely for unit-level oracle
            # and failure tests. Public RUNSIM entry points never supply it.
            runtime = self._template.materialize_runtime()
            raw = simulator(runtime.system)
            advance = (
                1
                if isinstance(inputs, RunSimSlotRequest)
                else (self.workflow.logical_slot_count)
            )
        else:
            if not isinstance(inputs, RunSimSlotRequest):
                if self._template.logical_slot_count != 1:
                    raise ValueError(
                        "multi-slot RUNSIM requires one typed slot request per run"
                    )
                inputs = RunSimSlotRequest(self._template.slots[0])
            if self._native_execution is None:
                raise RuntimeError("RUNSIM native execution is not prepared")
            raw = execute_native_runsim_slot(self._native_execution, inputs.slot)
            advance = 1
        assert self._persistent_state is not None
        self._persistent_state.tensor("slot_index").add_(advance)
        self._persistent_state.tensor("frame_index").copy_(
            self._persistent_state.tensor("slot_index")
            // max(1, 10 * 2**self.workflow.numerology)
        )
        self._persistent_state.commit()
        return RunSimCaseResult(raw)

    @property
    def persistent_state(self) -> PersistentTensorState:
        if self._persistent_state is None:
            raise RuntimeError("RUNSIM persistent state is not prepared")
        return self._persistent_state

    def _snapshot_runtime_state(self) -> object:
        return RunSimPlanSnapshot(
            persistent=self.persistent_state.snapshot(),
            native=(
                snapshot_native_runsim(self._native_execution)
                if self._native_execution is not None
                else None
            ),
        )

    def _restore_runtime_state(self, snapshot: object) -> None:
        if not isinstance(snapshot, RunSimPlanSnapshot):
            raise TypeError("RUNSIM state snapshot has an invalid type")
        self.persistent_state.restore(snapshot.persistent)
        if snapshot.native is not None:
            if self._native_execution is None:
                raise RuntimeError("RUNSIM native execution is not prepared")
            restore_native_runsim(self._native_execution, snapshot.native)

    def _reset(self) -> None:
        self._template = None
        self._persistent_state = None
        self._native_execution = None


@dataclass(frozen=True, slots=True)
class PreparedRunSimExecution:
    workflow: RunSimWorkflow
    signature: PlanSignature
    plan: RunSimPlan
    request: RunSimSlotRequest


@dataclass(frozen=True, slots=True)
class AcceptedRunSimExecution:
    workflow: RunSimWorkflow
    signature: PlanSignature
    accepted: RunSimCaseResult
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


class AcceptedRunSimWorkflowAdapter:
    def __init__(self, runtime: DeviceRuntime, workflow: RunSimWorkflow) -> None:
        self.runtime = runtime
        self.workflow = workflow
        self.signature = PlanSignature.create(
            "runsim.accepted-composite",
            {
                "signature_key": workflow.signature_key,
                "numerology": workflow.numerology,
                "ue_count": workflow.ue_count,
            },
            runtime.policy,
        )

    def _factory(
        self, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> RunSimPlan:
        return RunSimPlan(
            self.workflow,
            self.runtime.policy,
            context=context,
            telemetry=telemetry,
        )

    def prepare(self, request: object | None = None) -> PreparedRunSimExecution:
        if not isinstance(request, RunSimSlotRequest):
            raise TypeError("RUNSIM requires a typed logical-slot request")
        plan = self.runtime.plan_cache.resolve(self.signature, self._factory)
        plan.prepare()
        return PreparedRunSimExecution(
            workflow=self.workflow, signature=self.signature, plan=plan, request=request
        )

    @staticmethod
    def apply(prepared: PreparedRunSimExecution) -> RunSimCaseResult:
        return prepared.plan.run(prepared.request)

    @staticmethod
    def assemble(
        prepared: PreparedRunSimExecution, accepted: RunSimCaseResult
    ) -> AcceptedRunSimExecution:
        return AcceptedRunSimExecution(
            workflow=prepared.workflow,
            signature=prepared.signature,
            accepted=accepted,
            trace_bindings=MappingProxyType({}),
            lease=prepared.plan.lease_result(),
        )


@dataclass(frozen=True, slots=True)
class RunSimSessionState:
    version: int = 0
    last_signature_key: str | None = None


class RunSimWorkflowDriver(SessionChannelDriver):
    channel = "runsim"
    direction = "mixed"
    audited_rng = False
    publishes_shared_state = False

    @staticmethod
    def initial_state() -> RunSimSessionState:
        return RunSimSessionState()

    @staticmethod
    def reset_state(committed: object) -> RunSimSessionState:
        if not isinstance(committed, RunSimSessionState):
            raise TypeError("RUNSIM committed state has an invalid type")
        return RunSimSessionState(version=committed.version + 1)

    @staticmethod
    def state_version(state: object) -> int:
        if not isinstance(state, RunSimSessionState):
            raise TypeError("RUNSIM state has an invalid type")
        return state.version

    @staticmethod
    def metadata(workflow: object) -> WorkflowMetadata:
        if not isinstance(workflow, RunSimWorkflow):
            raise TypeError("RUNSIM workflow has an invalid type")
        return WorkflowMetadata(
            channel="runsim",
            kind="runsim-slot",
            logical_slot_count=1,
            numerology=workflow.numerology,
            ue_indices=tuple(range(workflow.ue_count)),
            case_ids=(),
        )

    @staticmethod
    def create_adapter(
        runtime: DeviceRuntime,
        workflow: object,
        *,
        stage_hook: StageHook | None,
    ) -> AcceptedRunSimWorkflowAdapter:
        del stage_hook
        if not isinstance(workflow, RunSimWorkflow):
            raise TypeError("RUNSIM workflow has an invalid type")
        return AcceptedRunSimWorkflowAdapter(runtime, workflow)

    @staticmethod
    def create_request(
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: Callable[[int], object],
    ) -> RunSimSlotRequest:
        del entities_for_ue
        if payload is not None:
            raise ValueError("RUNSIM does not accept a payload")
        if not isinstance(workflow, RunSimWorkflow):
            raise TypeError("RUNSIM workflow has an invalid type")
        return RunSimSlotRequest(workflow.slot_spec)

    @staticmethod
    def final_rng_offset(accepted: object) -> torch.Tensor:
        del accepted
        return torch.zeros((), dtype=torch.int64)

    @staticmethod
    def candidate_plan_state(prepared: object) -> None:
        """RUNSIM commits from its accepted result, not a second native clone."""

        if not isinstance(prepared, PreparedRunSimExecution):
            raise TypeError("prepared RUNSIM execution has an invalid type")
        return None

    @staticmethod
    def candidate_state(
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> RunSimSessionState:
        del accepted, signature, plan_state
        if not isinstance(committed, RunSimSessionState):
            raise TypeError("RUNSIM committed state has an invalid type")
        if not isinstance(workflow, RunSimWorkflow):
            raise TypeError("RUNSIM workflow has an invalid type")
        return RunSimSessionState(committed.version + 1, workflow.signature_key)


__all__ = [
    "AcceptedRunSimExecution",
    "PreparedRunSimCampaign",
    "RunSimCaseResult",
    "RunSimPlan",
    "RunSimSessionState",
    "RunSimSlotRequest",
    "RunSimWorkflow",
    "RunSimWorkflowDriver",
    "execute_prepared_runsim_campaign",
    "prepare_runsim_campaign",
    "runsim_workflow_from_resolved",
]
