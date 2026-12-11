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

"""Prepare-once/run-many and scalar/batch equivalence tests."""

from __future__ import annotations

import torch

from aerial_lls.runtime import BatchAxes, ExecutionPolicy, PreparedPlan


class ScalePlan(PreparedPlan[torch.Tensor, torch.Tensor]):
    def __init__(self, shape: tuple[int, ...], scale: float) -> None:
        super().__init__(
            ExecutionPolicy(), batch_axes=BatchAxes.from_mapping({"frame": shape[0]})
        )
        self._shape = shape
        self._scale_value = scale

    def _prepare(self) -> None:
        self.workspace.reserve("output", self._shape)
        scale = self.workspace.reserve("scale", ())
        scale.fill_(self._scale_value)

    def _run(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.workspace.tensor("output")
        torch.mul(inputs, self.workspace.tensor("scale"), out=output)
        return output


def test_plan_prepares_once_and_reuses_output_storage() -> None:
    plan = ScalePlan((2, 3), 2.5)
    first = plan.run(torch.ones(2, 3))
    first_ptr = first.data_ptr()
    first_snapshot = first.clone()
    second = plan.run(torch.full((2, 3), 2.0))
    assert second.data_ptr() == first_ptr
    torch.testing.assert_close(
        first_snapshot, torch.full((2, 3), 2.5, dtype=torch.float64)
    )
    torch.testing.assert_close(second, torch.full((2, 3), 5.0, dtype=torch.float64))
    counters = plan.telemetry.snapshot().counters
    assert counters["preparation_count"] == 1
    assert counters["prepare_reuse_count"] == 1
    assert counters["run_count"] == 2
    assert counters["workspace_allocation_count"] == 2


def test_scalar_and_batch_entry_points_are_equivalent() -> None:
    scalar = ScalePlan((1, 4), 3.0)
    batched = ScalePlan((1, 4), 3.0)
    value = torch.arange(4, dtype=torch.float64).reshape(1, 4)
    torch.testing.assert_close(
        scalar.run(value).clone(), batched.run_batch(value).clone()
    )
    assert batched.telemetry.snapshot().counters["batch_run_count"] == 1


def test_plan_reset_requires_fresh_preparation_and_storage() -> None:
    plan = ScalePlan((1, 2), 4.0)
    plan.run(torch.ones(1, 2))
    plan.reset()
    assert not plan.prepared
    plan.run(torch.ones(1, 2))
    assert plan.prepared
    counters = plan.telemetry.snapshot().counters
    assert counters["preparation_count"] == 2
    assert counters["workspace_allocation_count"] == 4


def test_workspace_result_lease_expires_on_reuse_and_reset() -> None:
    plan = ScalePlan((1, 2), 4.0)
    plan.run(torch.ones(1, 2))
    first = plan.lease_result()
    assert first.valid
    assert first.storage == "workspace_view"
    assert first.valid_until == "next_run_attempt_or_reset"
    plan.run(torch.ones(1, 2))
    assert not first.valid
    second = plan.lease_result()
    assert second.valid
    plan.reset()
    assert not second.valid


def test_plan_seal_freezes_prepared_workspace() -> None:
    plan = ScalePlan((1, 2), 4.0)
    report = plan.seal()
    assert plan.sealed
    assert report.prepared
    assert report.workspace_sealed
    assert report.workspace_bytes == 24
    same = plan.seal()
    assert same is report
    plan.run(torch.ones(1, 2))
    assert plan.telemetry.snapshot().counters["plan_seal_count"] == 1


def test_plan_preflight_materializes_without_advancing_result_generation() -> None:
    plan = ScalePlan((1, 2), 4.0)
    plan.preflight(lambda: plan.run(torch.ones(1, 2)))
    assert plan.prepared
    assert plan.result_generation == 0
    assert plan.telemetry.snapshot().counters["plan_preflight_count"] == 1
    plan.seal()
    torch.testing.assert_close(
        plan.run(torch.ones(1, 2)),
        torch.full((1, 2), 4.0, dtype=torch.float64),
    )
