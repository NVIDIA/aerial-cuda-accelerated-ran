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

"""Typed ULMIX composite driver over the common slot transaction."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import torch

from aerial_lls.runtime import (
    CompletionToken,
    DeviceRuntime,
    EntityIds,
    EntityResolver,
    PlanSignature,
    ResultStorageDescriptor,
    StageHook,
    WorkflowMetadata,
)
from aerial_lls.sim.control.fapi import SchedulerRuntime, SlotControl, UeGrant
from aerial_lls.sim.session.state import ChannelEstimateState, SharedStateUpdate
from aerial_lls.sim.slots.stages import ChannelStageContext, ChannelStageView
from aerial_lls.sim.slots.ulmix_config import UlMixCaseConfig
from aerial_lls.sim.slots.uplink import UlMixCasePlan, UlMixCaseResult

from ..contracts import (
    ComponentBinder,
    SessionAllocationSpec,
    SessionChannelDriver,
)


@dataclass(frozen=True, slots=True)
class PreparedUlMixExecution:
    config: UlMixCaseConfig
    signature: PlanSignature
    plan: UlMixCasePlan


@dataclass(frozen=True, slots=True)
class AcceptedUlMixExecution:
    config: UlMixCaseConfig
    signature: PlanSignature
    accepted: UlMixCaseResult
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


class AcceptedUlMixWorkflowAdapter:
    """Prepare/apply/assemble the one authoritative ULMIX plan."""

    def __init__(
        self,
        runtime: DeviceRuntime,
        config: UlMixCaseConfig,
        *,
        stage_hook: StageHook | None = None,
    ) -> None:
        self.runtime = runtime
        self.config = config
        self.stage_hook = stage_hook
        self.signature = PlanSignature.create(
            "ulmix.accepted-slot", config, runtime.policy
        )

    def prepare(self, request: object | None = None) -> PreparedUlMixExecution:
        if request is not None:
            raise ValueError("ULMIX owns its donor-resolved payloads")
        plan = self.runtime.plan_cache.resolve(
            self.signature,
            lambda context, telemetry: UlMixCasePlan(
                self.config,
                self.runtime.policy,
                context=context,
                telemetry=telemetry,
            ),
        )
        plan.prepare()
        return PreparedUlMixExecution(self.config, self.signature, plan)

    @staticmethod
    def apply(prepared: PreparedUlMixExecution) -> UlMixCaseResult:
        return prepared.plan.run(None)

    @staticmethod
    def assemble(
        prepared: PreparedUlMixExecution,
        accepted: UlMixCaseResult,
    ) -> AcceptedUlMixExecution:
        bindings: dict[str, torch.Tensor] = {}
        aggregate = accepted.composition.ru_aggregate
        if aggregate.regular_grid is not None:
            bindings["phy_ru.regular_grid"] = aggregate.regular_grid
        if aggregate.time_waveform is not None:
            bindings["phy_ru.time_waveform"] = aggregate.time_waveform
        return AcceptedUlMixExecution(
            config=prepared.config,
            signature=prepared.signature,
            accepted=accepted,
            trace_bindings=MappingProxyType(bindings),
            lease=prepared.plan.lease_result(),
        )


@dataclass(frozen=True, slots=True)
class UlMixSessionState:
    version: int = 0
    last_case_id: int | None = None


class UlMixWorkflowDriver(SessionChannelDriver):
    """Represent PRACH/PUCCH/PUSCH/SRS as one atomic slot contribution."""

    channel = "ulmix"
    direction = "ul"
    audited_rng = True
    publishes_shared_state = True

    @staticmethod
    def composite_allocations(
        workflow: object,
    ) -> tuple[SessionAllocationSpec, ...]:
        if not isinstance(workflow, UlMixCaseConfig):
            raise TypeError("ULMIX workflow has an invalid type")
        return tuple(
            SessionAllocationSpec(allocation_id, channel, (ue_index,))
            for allocation_id, channel, ue_index in workflow.allocation_bindings
        )

    @staticmethod
    def composite_slot_index(workflow: object) -> int | None:
        if not isinstance(workflow, UlMixCaseConfig):
            raise TypeError("ULMIX workflow has an invalid type")
        return workflow.slot_index

    @staticmethod
    def initial_state() -> UlMixSessionState:
        return UlMixSessionState()

    @staticmethod
    def reset_state(committed: object) -> UlMixSessionState:
        if not isinstance(committed, UlMixSessionState):
            raise TypeError("ULMIX committed state has an invalid type")
        return UlMixSessionState(committed.version + 1)

    @staticmethod
    def state_version(state: object) -> int:
        if not isinstance(state, UlMixSessionState):
            raise TypeError("ULMIX state has an invalid type")
        return state.version

    @staticmethod
    def metadata(workflow: object) -> WorkflowMetadata:
        if not isinstance(workflow, UlMixCaseConfig):
            raise TypeError("ULMIX workflow has an invalid type")
        return WorkflowMetadata(
            channel="ulmix",
            kind="gentv",
            logical_slot_count=1,
            numerology=workflow.numerology,
            ue_indices=tuple(range(workflow.ue_count)),
            case_ids=(workflow.case_id,),
        )

    @staticmethod
    def create_adapter(
        runtime: DeviceRuntime,
        workflow: object,
        *,
        stage_hook: StageHook | None,
    ) -> AcceptedUlMixWorkflowAdapter:
        if not isinstance(workflow, UlMixCaseConfig):
            raise TypeError("ULMIX workflow has an invalid type")
        return AcceptedUlMixWorkflowAdapter(runtime, workflow, stage_hook=stage_hook)

    @staticmethod
    def create_slot_control(
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
        *,
        scheduler: SchedulerRuntime | None = None,
    ) -> SlotControl:
        if not isinstance(workflow, UlMixCaseConfig):
            raise TypeError("ULMIX workflow has an invalid type")
        if payload is not None:
            raise ValueError("typed ULMIX owns its donor-resolved payloads")

        def grant(index: int) -> UeGrant:
            allocation_id, channel, ue_index = workflow.allocation_bindings[index]
            return UeGrant(
                allocation_id=allocation_id,
                channel=channel,
                workflow=workflow,
                entities=entities_for_ue(ue_index),
                direction="ul",
            )

        return (scheduler or SchedulerRuntime()).schedule(
            len(workflow.allocation_bindings), grant
        )

    @staticmethod
    def create_request(
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
    ) -> None:
        del workflow, entities_for_ue
        if payload is not None:
            raise ValueError("typed ULMIX owns its donor-resolved payloads")
        return None

    @staticmethod
    def final_rng_offset(accepted: object) -> torch.Tensor:
        if not isinstance(accepted, UlMixCaseResult):
            raise TypeError("accepted ULMIX result has an invalid type")
        return accepted.rng_final_offset

    @staticmethod
    def candidate_state(
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> UlMixSessionState:
        del accepted, signature, plan_state
        if not isinstance(committed, UlMixSessionState):
            raise TypeError("ULMIX committed state has an invalid type")
        if not isinstance(workflow, UlMixCaseConfig):
            raise TypeError("ULMIX workflow has an invalid type")
        return UlMixSessionState(committed.version + 1, workflow.case_id)

    @staticmethod
    def component_bindings(
        prepared: object,
        entities: tuple[EntityIds, ...],
    ) -> tuple[object, ...]:
        if not isinstance(prepared, PreparedUlMixExecution):
            raise TypeError("prepared ULMIX execution has an invalid type")
        return prepared.plan.runtime_component_bindings(
            prepared.signature.cache_key, entities
        )

    @staticmethod
    def configure_dynamic_component_bindings(
        prepared: object,
        entities: tuple[EntityIds, ...],
        binder: ComponentBinder,
    ) -> None:
        del prepared, entities, binder

    @staticmethod
    def shared_state_update(
        workflow: object,
        accepted: object,
        plan_state: object,
        entities: tuple[EntityIds, ...],
    ) -> SharedStateUpdate:
        del plan_state
        if not isinstance(workflow, UlMixCaseConfig):
            raise TypeError("ULMIX workflow has an invalid type")
        if not isinstance(accepted, UlMixCaseResult):
            raise TypeError("accepted ULMIX result has an invalid type")
        if accepted.srs is None or workflow.srs is None:
            return SharedStateUpdate()
        estimates = tuple(
            ChannelEstimateState(
                estimate_id=f"srs-buffer-{pdu.estimate_buffer_index}",
                ue_id=entities[pdu.ue_index].ue_id,
                cell_id=entities[pdu.ue_index].cell_id,
                source_channel="srs",
                source_state_version=int(getattr(accepted.srs, "result_generation", 0)),
                value=output.HestToL2,
            )
            for pdu, output in zip(
                workflow.srs.pdus,
                accepted.srs.cuphy_outputs,
                strict=False,
            )
        )
        return SharedStateUpdate(channel_estimates=estimates)

    @staticmethod
    def project_stages(context: object, execution: object) -> ChannelStageView:
        if not isinstance(context, ChannelStageContext):
            raise TypeError("ULMIX stage context has an invalid type")
        if not isinstance(execution, AcceptedUlMixExecution):
            raise TypeError("ULMIX execution has an invalid type")
        accepted = execution.accepted
        return ChannelStageView(
            context=context,
            tx_outputs=tuple(
                value
                for value in accepted.composition.tx_outputs
                if value.allocation_id == context.allocation_id
            ),
            link_outputs=tuple(
                value
                for value in accepted.composition.link_outputs
                if value.ue_id in context.ue_ids
            ),
            ru_aggregate=accepted.composition.ru_aggregate,
            rx_inputs=tuple(
                value
                for value in accepted.composition.rx_inputs
                if value.allocation_id == context.allocation_id
            ),
        )

    @staticmethod
    def allocation_accepted(execution: object) -> UlMixCaseResult:
        if not isinstance(execution, AcceptedUlMixExecution):
            raise TypeError("ULMIX execution has an invalid type")
        return execution.accepted


__all__ = [
    "AcceptedUlMixExecution",
    "AcceptedUlMixWorkflowAdapter",
    "PreparedUlMixExecution",
    "UlMixSessionState",
    "UlMixWorkflowDriver",
]
