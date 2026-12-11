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

"""Complete-slot signature scheduling and transactional state gates."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.runtime import (
    DeviceContext,
    ExecutionPolicy,
    ExecutionSignature,
    PersistentTensorState,
    PlanSignature,
    ScheduledSlot,
    SlotGraphDefinition,
    SlotGraphScheduler,
)


def _signature(name: str, policy: ExecutionPolicy) -> ExecutionSignature:
    return ExecutionSignature.create(
        PlanSignature.create(name, {"shape": (1,)}, policy),
        device=policy.device,
    )


def test_eager_slot_schedule_commits_and_rolls_back_state() -> None:
    policy = ExecutionPolicy()
    context = DeviceContext.create(policy)
    slot = torch.zeros((), dtype=torch.int64)
    state = PersistentTensorState({"slot_index": slot})

    def execute(value):
        slot.add_(1)
        return value + slot

    signature = _signature("slot-a", policy)
    scheduler = SlotGraphScheduler(
        (SlotGraphDefinition(signature, execute, graph_enabled=False),),
        context,
        state,
    )
    schedule = (
        ScheduledSlot(signature.cache_key, torch.tensor([1])),
        ScheduledSlot(signature.cache_key, torch.tensor([2])),
    )
    result = scheduler.run(schedule, backend="eager")
    assert [value.item() for value in result] == [2, 4]
    assert slot.item() == 2
    assert state.generation == 2

    with pytest.raises(RuntimeError, match="reject"):
        scheduler.run(
            (ScheduledSlot(signature.cache_key, torch.tensor([3])),),
            backend="eager",
            validate=lambda _value: (_ for _ in ()).throw(RuntimeError("reject")),
        )
    assert slot.item() == 2
    assert state.generation == 2


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_graph_slot_schedule_precaptures_and_replays_state_edges() -> None:
    policy = ExecutionPolicy(
        device="cuda:0", fidelity="fast", precision="fp32", mode="graph"
    )
    context = DeviceContext.create(policy, create_stream=True)
    slot = torch.zeros((), dtype=torch.float32, device="cuda:0")
    state = PersistentTensorState({"slot_index": slot})

    def definition(name: str, scale: float):
        signature = _signature(name, policy)

        def execute(value):
            slot.add_(1)
            return value * scale + slot

        return signature, SlotGraphDefinition(signature, execute)

    first, first_definition = definition("slot-a", 2.0)
    second, second_definition = definition("slot-b", 3.0)
    scheduler = SlotGraphScheduler(
        (first_definition, second_definition), context, state, warmup=1
    )
    inputs = {
        first.cache_key: torch.tensor([1.0], device="cuda:0"),
        second.cache_key: torch.tensor([1.0], device="cuda:0"),
    }
    scheduler.pre_capture(inputs)
    assert slot.item() == 0
    retained: list[torch.Tensor] = []
    scheduler.run(
        (
            ScheduledSlot(first.cache_key, inputs[first.cache_key]),
            ScheduledSlot(second.cache_key, inputs[second.cache_key]),
            ScheduledSlot(first.cache_key, torch.tensor([2.0], device="cuda:0")),
        ),
        backend="graph",
        commit=lambda value: retained.append(value.clone()),
    )
    context.synchronize()
    assert [value.item() for value in retained] == [3.0, 5.0, 7.0]
    assert slot.item() == 3
    assert state.generation == 3
    counters = scheduler.telemetry.snapshot().counters
    assert counters["graph_capture_count"] == 2
    assert counters["slot_scheduler_replay_count"] == 3
