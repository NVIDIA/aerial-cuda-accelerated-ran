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

"""BFW plug-in consuming accepted SRS estimates transactionally."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aerial_lls.bfw import (
    AcceptedBfwWorkflowAdapter,
    BfwCaseConfig,
    BfwCaseResult,
    BfwEstimateInput,
    BfwRequest,
)
from aerial_lls.runtime import (
    DeviceRuntime,
    EntityResolver,
    PlanSignature,
    StageHook,
    WorkflowMetadata,
)
from aerial_lls.sim.drivers.contracts import SessionChannelDriver
from aerial_lls.sim.session.state import (
    BeamWeightState,
    ChannelEstimateState,
    SharedSlotState,
    SharedStateUpdate,
)


def estimate_input_from_shared_state(
    config: BfwCaseConfig, state: SharedSlotState
) -> BfwEstimateInput:
    """Resolve every configured SRS buffer from the committed slot state."""

    indexed = {value.estimate_id: value for value in state.channel_estimates}
    buffers = []
    for estimate in config.estimate_buffers:
        key = f"srs-buffer-{estimate.ue_index}"
        try:
            value = indexed[key].value
        except KeyError as error:
            raise ValueError(f"BFW requires committed estimate {key!r}") from error
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"committed estimate {key!r} is not a tensor")
        # SRS detector state is [PRG, symbol, gNB antenna, UE port]. BFW owns
        # a symbol-collapsed [PRG, gNB antenna, UE antenna] buffer.
        if value.ndim == 4:
            value = torch.mean(value, dim=1)
        buffers.append(value)
    return BfwEstimateInput(tuple(buffers))


@dataclass(frozen=True, slots=True)
class BfwSessionState:
    version: int = 0
    last_case_id: int | None = None
    weight_ids: tuple[str, ...] = ()


class BfwWorkflowDriver(SessionChannelDriver):
    channel = "bfw"
    direction = "control"
    audited_rng = True
    publishes_shared_state = True

    @staticmethod
    def initial_state() -> BfwSessionState:
        return BfwSessionState()

    @staticmethod
    def reset_state(committed: object) -> BfwSessionState:
        if not isinstance(committed, BfwSessionState):
            raise TypeError("BFW committed state has invalid type")
        return BfwSessionState(committed.version + 1)

    @staticmethod
    def state_version(state: object) -> int:
        if not isinstance(state, BfwSessionState):
            raise TypeError("BFW state has invalid type")
        return state.version

    @staticmethod
    def metadata(workflow: object) -> WorkflowMetadata:
        if not isinstance(workflow, BfwCaseConfig):
            raise TypeError("BFW workflow has invalid type")
        return WorkflowMetadata(
            channel="bfw",
            kind="derived",
            logical_slot_count=1,
            numerology=1,
            ue_indices=tuple(range(len(workflow.estimate_buffers))),
            case_ids=(workflow.case_id,),
        )

    @staticmethod
    def create_adapter(
        runtime: DeviceRuntime, workflow: object, *, stage_hook: StageHook | None
    ) -> AcceptedBfwWorkflowAdapter:
        if not isinstance(workflow, BfwCaseConfig):
            raise TypeError("BFW workflow has invalid type")
        return AcceptedBfwWorkflowAdapter(runtime, workflow, stage_hook=stage_hook)

    @staticmethod
    def create_request(
        workflow: object,
        payload: torch.Tensor | BfwEstimateInput | None,
        entities_for_ue: EntityResolver,
    ) -> BfwRequest:
        if not isinstance(workflow, BfwCaseConfig):
            raise TypeError("BFW workflow has invalid type")
        if payload is not None and not isinstance(payload, BfwEstimateInput):
            raise TypeError("BFW payload must be BfwEstimateInput")
        entities = tuple(
            entities_for_ue(index) for index in range(len(workflow.estimate_buffers))
        )
        return BfwRequest(workflow, payload, entities)

    @staticmethod
    def final_rng_offset(accepted: object) -> torch.Tensor:
        if not isinstance(accepted, BfwCaseResult):
            raise TypeError("accepted BFW result has invalid type")
        return accepted.rng_final_offset

    @staticmethod
    def candidate_state(
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> BfwSessionState:
        del accepted, signature, plan_state
        if not isinstance(committed, BfwSessionState) or not isinstance(
            workflow, BfwCaseConfig
        ):
            raise TypeError("invalid BFW state/workflow")
        ids = tuple(
            f"bfw-{group.placement}-{group.coefficient_buffer_index}"
            for group in workflow.groups
        )
        return BfwSessionState(committed.version + 1, workflow.case_id, ids)

    @staticmethod
    def shared_state_update(
        workflow: object,
        accepted: object,
        plan_state: object,
        entities: tuple[object, ...],
    ) -> SharedStateUpdate:
        del plan_state
        if not isinstance(workflow, BfwCaseConfig) or not isinstance(
            accepted, BfwCaseResult
        ):
            raise TypeError("invalid BFW shared-state input")
        weights = []
        for result in accepted.groups:
            source_ids = tuple(
                f"srs-buffer-{workflow.estimate_buffers[index].ue_index}"
                for index in dict.fromkeys(result.config.ue_indices)
            )
            weights.append(
                BeamWeightState(
                    weight_id=f"bfw-{result.config.placement}-{result.config.coefficient_buffer_index}",
                    placement=result.config.placement,
                    coefficient_buffer_index=result.config.coefficient_buffer_index,
                    source_estimate_ids=source_ids,
                    source_state_version=accepted.result_generation,
                    value=result.weights,
                )
            )
        estimates = tuple(
            ChannelEstimateState(
                estimate_id=f"srs-buffer-{estimate.ue_index}",
                ue_id=getattr(entity, "ue_id"),
                cell_id=getattr(entity, "cell_id"),
                source_channel="bfw-input",
                source_state_version=accepted.result_generation,
                value=value,
            )
            for estimate, value, entity in zip(
                workflow.estimate_buffers,
                accepted.estimate_buffers,
                entities,
                strict=True,
            )
        )
        return SharedStateUpdate(
            channel_estimates=estimates,
            beam_weights=tuple(weights),
        )


__all__ = [
    "BfwSessionState",
    "BfwWorkflowDriver",
    "estimate_input_from_shared_state",
]
