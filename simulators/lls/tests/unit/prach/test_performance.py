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

from __future__ import annotations

from dataclasses import replace

import pytest
import torch as torch

from aerial_lls.prach import (
    AcceptedPrachWorkflowAdapter,
    PrachPerformancePlan,
    resolve_gentv_case,
    resolve_performance_case,
)
from aerial_lls.runtime import DeviceRuntime, ExecutionPolicy


@pytest.mark.gpu
def test_fast_prach_performance_matches_lls_smoke_and_slot_rng_boundary() -> None:
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
    )
    for case_id, false_detection in ((5001, True), (5001, False), (5008, True)):
        config = resolve_performance_case(
            case_id, frames=1, false_detection=false_detection
        )
        plan = PrachPerformancePlan(config, policy)
        try:
            result = plan.run(None)
            assert result.total_count.device.type == "cuda"
            assert result.false_count.device.type == "cuda"
            assert result.miss_count.device.type == "cuda"
            assert result.total_count.item() == 10
            assert result.false_count.item() == 0
            assert result.miss_count.item() == 0
        finally:
            plan.close()


@pytest.mark.gpu
@pytest.mark.parametrize("false_detection", [False, True])
def test_fp64_threefry_eager_prach_uses_default_stream(
    false_detection: bool,
) -> None:
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        optimization_backend="original",
    )
    config = resolve_performance_case(5001, frames=1, false_detection=false_detection)
    plan = PrachPerformancePlan(config, policy)
    try:
        assert plan.context.stream is None
        assert not plan.graph_supported
        result = plan.run(None)
        assert result.total_count.item() == 10
    finally:
        plan.close()


@pytest.mark.gpu
def test_fp64_threefry_eager_prach_runtime_uses_default_stream() -> None:
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        optimization_backend="original",
    )
    runtime = DeviceRuntime(policy)
    try:
        assert runtime.context.stream is None
        accepted = AcceptedPrachWorkflowAdapter(runtime, resolve_gentv_case(5001)).run()
        assert accepted.accepted.occasions[0].detection.detected_indices.numel()
    finally:
        runtime.close()


@pytest.mark.gpu
@pytest.mark.parametrize("false_detection", [False, True])
def test_vector_threshold_counts_match_forced_detector_threshold(
    false_detection: bool,
) -> None:
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
    )
    threshold = 8.3
    config = resolve_performance_case(5002, frames=1, false_detection=false_detection)
    vector_plan = PrachPerformancePlan(
        config, policy, threshold_candidates=(threshold,)
    )
    forced_plan = PrachPerformancePlan(
        replace(
            config,
            occasion=replace(config.occasion, force_threshold=threshold),
        ),
        policy,
    )
    try:
        vector = vector_plan.run(None)
        forced = forced_plan.run(None)
        candidate = (
            vector.threshold_false_counts
            if false_detection
            else vector.threshold_miss_counts
        )
        expected = forced.false_count if false_detection else forced.miss_count
        assert candidate is not None
        assert candidate.shape == (1,)
        assert candidate[0].item() == expected.item()
    finally:
        vector_plan.close()
        forced_plan.close()
