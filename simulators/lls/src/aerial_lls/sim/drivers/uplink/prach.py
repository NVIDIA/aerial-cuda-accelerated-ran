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

"""PRACH plug-in for the channel-neutral transactional session."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aerial_lls.prach import (
    AcceptedPrachWorkflowAdapter,
    PrachCaseConfig,
    PrachRequest,
)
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
class PrachSessionState:
    version: int = 0
    last_case_id: int | None = None


class PrachWorkflowDriver(SessionChannelDriver):
    channel = "prach"
    direction = "ul"
    audited_rng = True
    publishes_shared_state = True

    @staticmethod
    def initial_state() -> PrachSessionState:
        return PrachSessionState()

    @staticmethod
    def reset_state(committed: object) -> PrachSessionState:
        if not isinstance(committed, PrachSessionState):
            raise TypeError("PRACH committed state has an invalid type")
        return PrachSessionState(version=committed.version + 1)

    @staticmethod
    def state_version(state: object) -> int:
        if not isinstance(state, PrachSessionState):
            raise TypeError("PRACH state has an invalid type")
        return state.version

    @staticmethod
    def metadata(workflow: object) -> WorkflowMetadata:
        if not isinstance(workflow, PrachCaseConfig):
            raise TypeError("PRACH workflow has an invalid type")
        ue_indices = tuple(
            dict.fromkeys(
                ue for occasion in workflow.occasions for ue in occasion.ue_indices
            )
        )
        return WorkflowMetadata(
            channel="prach",
            kind="single",
            logical_slot_count=workflow.logical_slot_count,
            numerology=workflow.carrier.numerology,
            ue_indices=ue_indices,
            case_ids=(workflow.case_id,),
        )

    @staticmethod
    def create_adapter(
        runtime: DeviceRuntime,
        workflow: object,
        *,
        stage_hook: StageHook | None,
    ) -> AcceptedPrachWorkflowAdapter:
        if not isinstance(workflow, PrachCaseConfig):
            raise TypeError("PRACH workflow has an invalid type")
        return AcceptedPrachWorkflowAdapter(runtime, workflow, stage_hook=stage_hook)

    @staticmethod
    def create_request(
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
    ) -> PrachRequest:
        if not isinstance(workflow, PrachCaseConfig):
            raise TypeError("PRACH workflow has an invalid type")
        if payload is not None:
            raise ValueError("PRACH does not accept a payload")
        ue_indices = tuple(
            dict.fromkeys(
                ue for occasion in workflow.occasions for ue in occasion.ue_indices
            )
        )
        return PrachRequest(
            workflow, tuple(entities_for_ue(index) for index in ue_indices)
        )

    @staticmethod
    def final_rng_offset(accepted: object) -> torch.Tensor:
        value = getattr(accepted, "rng_final_offset", None)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError("accepted PRACH result has no final RNG offset")
        return value

    @staticmethod
    def candidate_state(
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> PrachSessionState:
        del accepted, signature, plan_state
        if not isinstance(committed, PrachSessionState):
            raise TypeError("PRACH committed state has an invalid type")
        if not isinstance(workflow, PrachCaseConfig):
            raise TypeError("PRACH workflow has an invalid type")
        return PrachSessionState(
            version=committed.version + 1, last_case_id=workflow.case_id
        )

    @staticmethod
    def project_stages(
        context: ChannelStageContext, execution: object
    ) -> ChannelStageView:
        accepted = getattr(execution, "accepted", None)
        if accepted is None or not hasattr(accepted, "transmitters"):
            raise TypeError("PRACH stage projection requires an accepted execution")
        ue_by_index = dict(
            zip(
                context.ue_indices or tuple(range(len(context.ue_ids))),
                context.ue_ids,
                strict=True,
            )
        )
        tx_outputs = tuple(
            ChannelTxOutput(
                allocation_id=context.allocation_id,
                channel=context.channel,
                ue_id=ue_by_index[transmitter.ue_index],
                prach_grid=transmitter.frequency_grid,
                time_waveform=transmitter.time_preamble.samples,
            )
            for transmitter in accepted.transmitters
        )
        link_outputs = tuple(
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
            time_waveform=accepted.raw_receive_samples,
            clean_time_waveform=accepted.clean_receive_samples,
            noise=accepted.noise_samples,
            fronthaul_transfers=uplink_fronthaul_transfers(
                time_waveform=accepted.raw_receive_samples,
            ),
        )
        rx = ChannelRxInput(
            allocation_id=context.allocation_id,
            channel=context.channel,
            time_waveform=accepted.raw_receive_samples,
        )
        return ChannelStageView(
            context=context,
            tx_outputs=tx_outputs,
            link_outputs=link_outputs,
            ru_aggregate=aggregate,
            rx_inputs=(rx,),
        )


__all__ = ["PrachSessionState", "PrachWorkflowDriver"]
