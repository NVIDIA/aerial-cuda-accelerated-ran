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

"""SRS plug-in with transactional channel-estimate publication."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aerial_lls.runtime import (
    DeviceRuntime,
    EntityResolver,
    PlanSignature,
    StageHook,
    WorkflowMetadata,
)
from aerial_lls.sim.drivers.contracts import SessionChannelDriver
from aerial_lls.sim.session.state import ChannelEstimateState, SharedStateUpdate
from aerial_lls.sim.slots.stages import (
    ChannelRxInput,
    ChannelStageContext,
    ChannelStageView,
    ChannelTxOutput,
    RadioLinkOutput,
    RuAggregate,
    uplink_fronthaul_transfers,
)
from aerial_lls.srs import AcceptedSrsWorkflowAdapter, SrsCaseConfig, SrsRequest


@dataclass(frozen=True, slots=True)
class SrsSessionState:
    version: int = 0
    last_case_id: int | None = None
    estimate_buffer_indices: tuple[int, ...] = ()


class SrsWorkflowDriver(SessionChannelDriver):
    channel = "srs"
    direction = "ul"
    audited_rng = True
    publishes_shared_state = True

    @staticmethod
    def initial_state() -> SrsSessionState:
        return SrsSessionState()

    @staticmethod
    def reset_state(committed: object) -> SrsSessionState:
        if not isinstance(committed, SrsSessionState):
            raise TypeError("SRS committed state has invalid type")
        return SrsSessionState(committed.version + 1)

    @staticmethod
    def state_version(state: object) -> int:
        if not isinstance(state, SrsSessionState):
            raise TypeError("SRS state has invalid type")
        return state.version

    @staticmethod
    def metadata(workflow: object) -> WorkflowMetadata:
        if not isinstance(workflow, SrsCaseConfig):
            raise TypeError("SRS workflow has invalid type")
        return WorkflowMetadata(
            channel="srs",
            kind="single",
            logical_slot_count=1,
            numerology=workflow.carrier.numerology,
            ue_indices=tuple(range(workflow.ue_count)),
            case_ids=(workflow.case_id,),
        )

    @staticmethod
    def create_adapter(
        runtime: DeviceRuntime, workflow: object, *, stage_hook: StageHook | None
    ) -> AcceptedSrsWorkflowAdapter:
        if not isinstance(workflow, SrsCaseConfig):
            raise TypeError("SRS workflow has invalid type")
        return AcceptedSrsWorkflowAdapter(runtime, workflow, stage_hook=stage_hook)

    @staticmethod
    def create_request(
        workflow: object, payload: torch.Tensor | None, entities_for_ue: EntityResolver
    ) -> SrsRequest:
        if not isinstance(workflow, SrsCaseConfig):
            raise TypeError("SRS workflow has invalid type")
        if payload is not None:
            raise ValueError("SRS does not accept an external payload")
        return SrsRequest(
            workflow, tuple(entities_for_ue(i) for i in range(workflow.ue_count))
        )

    @staticmethod
    def final_rng_offset(accepted: object) -> torch.Tensor:
        value = getattr(accepted, "rng_final_offset", None)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError("accepted SRS result has no final RNG offset")
        return value

    @staticmethod
    def candidate_state(
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> SrsSessionState:
        del accepted, signature, plan_state
        if not isinstance(committed, SrsSessionState) or not isinstance(
            workflow, SrsCaseConfig
        ):
            raise TypeError("invalid SRS state/workflow")
        return SrsSessionState(
            committed.version + 1,
            workflow.case_id,
            tuple(p.estimate_buffer_index for p in workflow.pdus[: workflow.ue_count]),
        )

    @staticmethod
    def shared_state_update(
        workflow: object,
        accepted: object,
        plan_state: object,
        entities: tuple[object, ...],
    ) -> SharedStateUpdate:
        del plan_state
        if not isinstance(workflow, SrsCaseConfig) or not hasattr(
            accepted, "cuphy_outputs"
        ):
            raise TypeError("invalid SRS shared-state input")
        if len(entities) != workflow.ue_count:
            raise ValueError("SRS estimate entities do not match scheduled UEs")
        values = []
        for pdu, detection, entity in zip(
            workflow.pdus, accepted.cuphy_outputs, entities, strict=False
        ):
            values.append(
                ChannelEstimateState(
                    estimate_id=f"srs-buffer-{pdu.estimate_buffer_index}",
                    ue_id=getattr(entity, "ue_id"),
                    cell_id=getattr(entity, "cell_id"),
                    source_channel="srs",
                    source_state_version=int(accepted.estimate_generation),
                    value=detection.HestToL2,
                )
            )
        return SharedStateUpdate(channel_estimates=tuple(values))

    @staticmethod
    def project_stages(
        context: ChannelStageContext, execution: object
    ) -> ChannelStageView:
        accepted = getattr(execution, "accepted", None)
        if accepted is None or not hasattr(accepted, "transmitters"):
            raise TypeError("SRS stage projection requires accepted execution")
        tx = tuple(
            ChannelTxOutput(
                context.allocation_id, context.channel, ue_id, regular_grid=value.grid
            )
            for ue_id, value in zip(context.ue_ids, accepted.transmitters, strict=True)
        )
        links = tuple(
            RadioLinkOutput(link_id, ue_id, channel_truth=matrix)
            for ue_id, link_id, matrix in zip(
                context.ue_ids,
                context.radio_link_ids,
                accepted.channel_matrices,
                strict=True,
            )
        )
        aggregate = RuAggregate(
            context.radio_unit_id,
            context.radio_link_ids,
            regular_grid=accepted.raw_receive,
            clean_regular_grid=accepted.clean_receive,
            noise=accepted.noise,
            fronthaul_transfers=uplink_fronthaul_transfers(
                regular_grid=accepted.raw_receive
            ),
        )
        rx = ChannelRxInput(
            context.allocation_id, context.channel, regular_grid=accepted.detector_input
        )
        return ChannelStageView(
            context=context,
            tx_outputs=tx,
            link_outputs=links,
            ru_aggregate=aggregate,
            rx_inputs=(rx,),
        )


__all__ = ["SrsSessionState", "SrsWorkflowDriver"]
