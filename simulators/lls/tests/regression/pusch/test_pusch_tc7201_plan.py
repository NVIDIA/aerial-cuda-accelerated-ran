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

"""Prepared/workspace TC7201 PUSCH transmit equivalence."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aerial_lls.pusch import (
    PuschCaseConfig,
    PuschTxPlan,
    first_trace_divergence,
    mmimo_performance_config,
    transmit_eager,
)
from aerial_lls.runtime import ExecutionPolicy
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _fixtures() -> tuple[PuschCaseConfig, dict[str, np.ndarray], torch.Tensor]:
    manifest = json.loads(
        (
            ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_semantic_manifest.json"
        ).read_text()
    )
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    with np.load(
        ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_tx_trace.npz",
        allow_pickle=False,
    ) as values:
        oracle = {name: values[name].copy() for name in values.files}
    payload = torch.from_numpy(oracle["transport_block_crc"][:-24].copy())
    return config, oracle, payload


def test_prepared_plan_matches_cpu_eager_and_reuses_every_output() -> None:
    config, _oracle, payload = _fixtures()
    plan = PuschTxPlan(config, ExecutionPolicy())
    eager = transmit_eager(config, payload)
    first = plan.run(payload)
    first_pointers = {name: value.data_ptr() for name, value in first.trace.items()}
    for name in first.trace:
        torch.testing.assert_close(first.trace[name], eager.trace[name], rtol=0, atol=0)
    first_snapshot = first.resource_grid.clone()
    second = plan.run(payload)
    assert {
        name: value.data_ptr() for name, value in second.trace.items()
    } == first_pointers
    torch.testing.assert_close(second.resource_grid, first_snapshot, rtol=0, atol=0)
    counters = plan.telemetry.snapshot().counters
    assert counters["preparation_count"] == 1
    assert counters["prepare_reuse_count"] == 1
    assert counters["workspace_allocation_count"] == 17


def test_prepared_plan_reset_rebuilds_immutable_state_and_workspace() -> None:
    config, _oracle, payload = _fixtures()
    plan = PuschTxPlan(config, ExecutionPolicy())
    plan.run(payload)
    plan.reset()
    assert not plan.prepared
    assert not plan.workspace.names
    plan.run(payload)
    assert plan.prepared
    counters = plan.telemetry.snapshot().counters
    assert counters["preparation_count"] == 2
    assert counters["workspace_allocation_count"] == 34


def test_prepared_plan_advances_and_restores_slot_dependent_dmrs() -> None:
    config = mmimo_performance_config(7702).pusch[0]
    plan = PuschTxPlan(config, ExecutionPolicy())
    plan.prepare()
    assert plan._prepared_dmrs is not None
    slot_zero = plan._prepared_dmrs.clone()

    plan.configure_slot(1)
    assert plan._prepared_dmrs is not None
    slot_one = plan._prepared_dmrs.clone()
    assert plan.config.carrier.slot_index == 1
    assert plan.config.carrier.frame_slot_index == 1
    assert not torch.equal(slot_one, slot_zero)

    plan.configure_slot(0)
    assert plan._prepared_dmrs is not None
    restored = plan._prepared_dmrs
    torch.testing.assert_close(restored, slot_zero, rtol=0, atol=0)


@pytest.mark.gpu
def test_prepared_plan_matches_the_frozen_a100_oracle() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config, oracle, payload = _fixtures()
    payload = payload.cuda()
    plan = PuschTxPlan(config, ExecutionPolicy(device="cuda"))
    result = plan.run(payload)
    assert first_trace_divergence(result.trace, oracle) is None
