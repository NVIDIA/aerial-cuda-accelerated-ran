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

"""PUCCH plug-in for the channel-neutral simulation session."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aerial_lls.pucch import AcceptedPucchWorkflowAdapter, PucchCaseConfig, PucchRequest
from aerial_lls.runtime import (
    DeviceRuntime,
    EntityResolver,
    PlanSignature,
    StageHook,
    WorkflowMetadata,
)
from aerial_lls.sim.drivers.contracts import SessionChannelDriver
from aerial_lls.sim.slots.stages import (
    ChannelRxInput,
    ChannelStageContext,
    ChannelStageView,
    ChannelTxOutput,
    RadioLinkOutput,
    RuAggregate,
    uplink_fronthaul_transfers,
)


@dataclass(frozen=True, slots=True)
class PucchSessionState:
    version: int = 0
    last_case_id: int | None = None


class PucchWorkflowDriver(SessionChannelDriver):
    channel = "pucch"
    direction = "ul"
    audited_rng = True
    publishes_shared_state = True

    @staticmethod
    def initial_state() -> PucchSessionState:
        return PucchSessionState()

    @staticmethod
    def reset_state(committed: object) -> PucchSessionState:
        if not isinstance(committed, PucchSessionState):
            raise TypeError("PUCCH committed state has invalid type")
        return PucchSessionState(committed.version + 1)

    @staticmethod
    def state_version(state: object) -> int:
        if not isinstance(state, PucchSessionState):
            raise TypeError("PUCCH state has invalid type")
        return state.version

    @staticmethod
    def metadata(workflow: object) -> WorkflowMetadata:
        if not isinstance(workflow, PucchCaseConfig):
            raise TypeError("PUCCH workflow has invalid type")
        return WorkflowMetadata(
            channel="pucch",
            kind="single",
            logical_slot_count=1,
            numerology=workflow.carrier.numerology,
            ue_indices=tuple(range(workflow.ue_count)),
            case_ids=(workflow.case_id,),
        )

    @staticmethod
    def create_adapter(
        runtime: DeviceRuntime, workflow: object, *, stage_hook: StageHook | None
    ) -> AcceptedPucchWorkflowAdapter:
        if not isinstance(workflow, PucchCaseConfig):
            raise TypeError("PUCCH workflow has invalid type")
        return AcceptedPucchWorkflowAdapter(runtime, workflow, stage_hook=stage_hook)

    @staticmethod
    def create_request(
        workflow: object, payload: torch.Tensor | None, entities_for_ue: EntityResolver
    ) -> PucchRequest:
        if not isinstance(workflow, PucchCaseConfig):
            raise TypeError("PUCCH workflow has invalid type")
        if payload is not None:
            raise ValueError("PUCCH does not accept an external payload")
        return PucchRequest(
            workflow,
            tuple(entities_for_ue(index) for index in range(workflow.ue_count)),
        )

    @staticmethod
    def final_rng_offset(accepted: object) -> torch.Tensor:
        value = getattr(accepted, "rng_final_offset", None)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError("accepted PUCCH result has no final RNG offset")
        return value

    @staticmethod
    def candidate_state(
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> PucchSessionState:
        del accepted, signature, plan_state
        if not isinstance(committed, PucchSessionState) or not isinstance(
            workflow, PucchCaseConfig
        ):
            raise TypeError("invalid PUCCH state/workflow")
        return PucchSessionState(committed.version + 1, workflow.case_id)

    @staticmethod
    def project_stages(
        context: ChannelStageContext, execution: object
    ) -> ChannelStageView:
        accepted = getattr(execution, "accepted", None)
        if accepted is None or not hasattr(accepted, "transmitters"):
            raise TypeError("PUCCH stage projection requires an accepted execution")
        if len(context.ue_ids) != len(accepted.transmitters):
            raise ValueError("PUCCH stage context does not match transmitter count")
        tx = tuple(
            ChannelTxOutput(
                allocation_id=context.allocation_id,
                channel=context.channel,
                ue_id=ue_id,
                regular_grid=value.grid,
            )
            for ue_id, value in zip(context.ue_ids, accepted.transmitters, strict=True)
        )
        links = tuple(
            RadioLinkOutput(
                link_id=link_id,
                ue_id=ue_id,
                channel_truth=matrix,
            )
            for ue_id, link_id, matrix in zip(
                context.ue_ids,
                context.radio_link_ids,
                accepted.channel_matrices,
                strict=True,
            )
        )
        aggregate = RuAggregate(
            radio_unit_id=context.radio_unit_id,
            link_ids=context.radio_link_ids,
            regular_grid=accepted.raw_receive,
            prach_grid=accepted.raw_prach_receive,
            clean_regular_grid=accepted.clean_receive,
            noise=accepted.noise,
            fronthaul_transfers=uplink_fronthaul_transfers(
                regular_grid=accepted.raw_receive,
                prach_grid=accepted.raw_prach_receive,
            ),
        )
        rx = ChannelRxInput(
            allocation_id=context.allocation_id,
            channel=context.channel,
            regular_grid=accepted.detector_input,
            prach_grid=accepted.raw_prach_receive,
        )
        return ChannelStageView(
            context=context,
            tx_outputs=tx,
            link_outputs=links,
            ru_aggregate=aggregate,
            rx_inputs=(rx,),
        )


__all__ = ["PucchSessionState", "PucchWorkflowDriver"]
