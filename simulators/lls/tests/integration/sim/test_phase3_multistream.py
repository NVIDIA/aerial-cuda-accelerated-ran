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

"""Deterministic multi-stream equivalence and lifecycle gates."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.runtime import (
    CompletionEventPool,
    MultiStreamExecutor,
    StreamAssignment,
)


def test_cpu_dependency_levels_execute_serially() -> None:
    order: list[str] = []
    executor = MultiStreamExecutor(
        torch.device("cpu"),
        (
            (StreamAssignment("left", "ue-0"), StreamAssignment("right", "ue-1")),
            (StreamAssignment("join", "aggregate"),),
        ),
    )
    operations = {
        "left": lambda: order.append("left") or torch.tensor(1),
        "right": lambda: order.append("right") or torch.tensor(2),
        "join": lambda: order.append("join") or torch.tensor(3),
    }
    actual = executor.execute(operations)
    assert order == ["left", "right", "join"]
    assert {name: int(value) for name, value in actual.items()} == {
        "left": 1,
        "right": 2,
        "join": 3,
    }
    counters = executor.telemetry.snapshot().counters
    assert counters["multistream_cpu_serial_execution_count"] == 1
    executor.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_independent_multistream_level_matches_single_stream() -> None:
    device = torch.device("cuda:0")
    left = torch.arange(4096, device=device, dtype=torch.float32)
    right = torch.arange(4096, device=device, dtype=torch.float32) * 0.5
    expected_left = torch.sin(left)
    expected_right = torch.cos(right)
    events = CompletionEventPool(device, max_events=2)
    executor = MultiStreamExecutor(
        device,
        ((StreamAssignment("left", "ue-0"), StreamAssignment("right", "ue-1")),),
        event_pool=events,
    )
    operations = {"left": lambda: torch.sin(left), "right": lambda: torch.cos(right)}
    actual = executor.execute(operations)
    repeated = executor.execute(operations)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(actual["left"], expected_left)
    torch.testing.assert_close(actual["right"], expected_right)
    torch.testing.assert_close(repeated["left"], expected_left)
    torch.testing.assert_close(repeated["right"], expected_right)
    assert executor.telemetry.snapshot().counters["multistream_execution_count"] == 2
    executor.close()
    events.close()
