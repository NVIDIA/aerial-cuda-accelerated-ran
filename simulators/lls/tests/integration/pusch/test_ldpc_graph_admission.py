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


"""Every receiver configuration must participate in graph admission."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.pusch.harq import (
    PuschHarqPlan,
    PuschMultiUeHarqPlan,
    PuschMultiUePersistentPlan,
)
from aerial_lls.pusch.performance import PuschPerformancePlan
from aerial_lls.pusch.workflow import PuschCasePlan, PuschMultiUePlan
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(
    "family", ["case", "multi", "performance", "harq", "multi_harq", "persistent"]
)
@pytest.mark.parametrize("mode,backend", [("graph", "prepared"), ("eager", "graph")])
def test_selected_ldpc_rejects_explicit_graph_before_preparation(
    family: str, mode: str, backend: str
) -> None:
    baseline = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7208))
    baseline = replace(
        baseline,
        receiver=replace(baseline.receiver, weighted_average_cfo_enabled=True),
        harq=replace(baseline.harq, enabled=True),
    )
    selected = replace(
        baseline,
        receiver=replace(baseline.receiver, ldpc_early_termination_enabled=True),
    )
    policy = ExecutionPolicy(device="cuda:0", precision="fp64", mode=mode)
    # The initial/adaptive base stays disabled; a later authored RX selects ET.
    if family == "case":
        plan = PuschCasePlan(selected, policy)
    elif family == "multi":
        plan = PuschMultiUePlan((baseline, selected), policy)
    elif family == "performance":
        plan = PuschPerformancePlan(selected, policy, slot_count=1)
    elif family == "harq":
        plan = PuschHarqPlan(
            baseline,
            policy,
            redundancy_versions=(0, 2),
            new_data_indicators=(1, 0),
            transmission_configs=(baseline, selected),
        )
    elif family == "multi_harq":
        plan = PuschMultiUeHarqPlan((baseline, selected), policy, transmissions=1)
    else:
        plan = PuschMultiUePersistentPlan(
            (baseline, selected), policy, slots=1, snr_decrement_db=0.0
        )
    try:
        assert any("early termination" in blocker for blocker in plan.graph_blockers)
        assert not plan.graph_supported
        with RuntimeConfig.create(device="cuda:0", backend=backend).activated():
            with pytest.raises(RuntimeError, match="graph|early termination"):
                plan.prepare()
        assert not plan._prepared
    finally:
        plan.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("enabled", (False, True))
def test_auto_channel_graph_respects_ldpc_stopping_policy(enabled: bool) -> None:
    baseline = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7208))
    config = replace(
        baseline,
        receiver=replace(
            baseline.receiver,
            ldpc_early_termination_enabled=enabled,
            ldpc_early_termination_algorithm="PCE",
        ),
    )
    policy = ExecutionPolicy(device="cuda:0", precision="fp64", mode="eager")
    outputs: list[tuple[torch.Tensor, ...]] = []
    for backend in ("prepared", "auto"):
        with RuntimeConfig.create(
            device="cuda:0", backend=backend, precision="fp64", graph_warmup=1
        ).activated():
            plan = PuschPerformancePlan(config, policy, slot_count=2)
            try:
                result = plan.run(None)
                outputs.append(
                    (
                        result.transport_blocks.clone(),
                        result.transport_block_errors.clone(),
                        torch.stack(
                            [
                                slot.clean_receive_samples.clone()
                                for slot in result.slots
                            ]
                        ),
                        result.slots[-1].rng_final_offset.clone(),
                    )
                )
                counters = plan.telemetry.snapshot().counters
                captures = counters.get("graph_capture_count", 0)
                channel_graphs = counters.get("pusch_channel_graph_signature_count", 0)
                if backend == "prepared" or enabled:
                    assert channel_graphs == 0
                    assert captures == 0
                else:
                    assert channel_graphs > 0
                    assert captures > 0
            finally:
                plan.close()
    for prepared, automatic in zip(*outputs, strict=True):
        assert torch.equal(prepared, automatic)
