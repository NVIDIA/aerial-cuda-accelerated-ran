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

"""Retained PUSCH history must survive mutation of reusable device buffers."""

from dataclasses import fields, replace
from types import MappingProxyType

import pytest
import torch

from aerial_lls.pusch.channel_estimator import PuschChannelEstimate
from aerial_lls.pusch.performance import (
    PuschPerformanceSlotResult,
    _record_pusch_performance_slot_result,
)
from aerial_lls.pusch.receiver_performance import PuschPerformanceRxResult
from aerial_lls.pusch.transmitter import PuschTxResult


def _slot_with_reusable_buffers(device: str) -> PuschPerformanceSlotResult:
    def tensor() -> torch.Tensor:
        return torch.ones(2, dtype=torch.float64, device=device)

    estimate = PuschChannelEstimate(
        **{field.name: tensor() for field in fields(PuschChannelEstimate)}
    )
    receiver_values = {
        field.name: tensor() for field in fields(PuschPerformanceRxResult)
    }
    receiver_values.update(
        channel_estimates=(estimate,),
        equalizer_weights=(tensor(),),
        genie_sinr_db=None,
    )
    receiver = PuschPerformanceRxResult(**receiver_values)
    return PuschPerformanceSlotResult(
        slot_index=0,
        payload=tensor(),
        transmit=PuschTxResult(
            tensor(), tensor(), MappingProxyType({"dmrs": tensor()})
        ),
        clean_receive_samples=tensor(),
        channel_noise=tensor(),
        raw_receive_samples=tensor(),
        raw_receive_grid=tensor(),
        receiver=receiver,
        rng_final_offset=tensor(),
        csi1_payload=tensor(),
        csi2_payload=None,
    )


@pytest.mark.parametrize(
    "device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu))
)
def test_full_history_owns_every_retained_tensor(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.runtime.numerical_trace import NumericalTracePack

    original = _slot_with_reusable_buffers(device)
    retained = []
    _record_pusch_performance_slot_result(False, retained, original)
    for value in NumericalTracePack.from_execution(0, original).tensors.values():
        value.fill_(7)
    for value in NumericalTracePack.from_execution(0, retained[0]).tensors.values():
        torch.testing.assert_close(value, torch.ones_like(value), rtol=0, atol=0)
    original.transmit.trace["dmrs"].fill_(9)
    torch.testing.assert_close(
        retained[0].transmit.trace["dmrs"],
        torch.ones(2, dtype=torch.float64, device=device),
        rtol=0,
        atol=0,
    )
    assert retained[0].receiver.genie_sinr_db is None
    assert retained[0].csi2_payload is None
    assert isinstance(retained[0].transmit.trace, MappingProxyType)


@pytest.mark.parametrize(
    "device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu))
)
def test_full_history_preserves_tensor_aliases_within_each_slot(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    original = _slot_with_reusable_buffers(device)
    grid = original.transmit.resource_grid
    original = replace(
        original,
        transmit=replace(
            original.transmit,
            trace=MappingProxyType(
                {"resource_grid": grid, "ofdm_frequency_input": grid}
            ),
        ),
    )
    retained = []
    _record_pusch_performance_slot_result(False, retained, original)
    _record_pusch_performance_slot_result(False, retained, original)
    first, second = retained
    for slot in retained:
        assert slot.transmit.resource_grid is slot.transmit.trace["resource_grid"]
        assert (
            slot.transmit.resource_grid is slot.transmit.trace["ofdm_frequency_input"]
        )
        assert slot.transmit.resource_grid is not slot.payload
    grid.fill_(7)
    first.transmit.resource_grid.fill_(3)
    torch.testing.assert_close(
        first.transmit.trace["ofdm_frequency_input"],
        torch.full_like(grid, 3),
        rtol=0,
        atol=0,
    )
    for value in (first.payload, second.transmit.resource_grid):
        torch.testing.assert_close(value, torch.ones_like(grid), rtol=0, atol=0)


def test_compact_history_keeps_only_the_latest_live_product() -> None:
    first = _slot_with_reusable_buffers("cpu")
    second = _slot_with_reusable_buffers("cpu")
    retained = []
    _record_pusch_performance_slot_result(True, retained, first)
    _record_pusch_performance_slot_result(True, retained, second)
    assert len(retained) == 1
    assert retained[0] is second


@pytest.mark.gpu
def test_replayed_slot_measurements_match_aggregate_and_survive_another_run() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.pusch import (
        PuschCaseConfig,
        PuschPerformancePlan,
        performance_manifest,
    )
    from aerial_lls.runtime import ExecutionPolicy

    config = PuschCaseConfig.from_semantic_manifest(performance_manifest(7001))
    plan = PuschPerformancePlan(
        config,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
        slot_count=4,
    )
    try:
        result = plan.run(None)
        receivers = [slot.receiver for slot in result.slots]
        cfo = torch.stack([value.cfo_hz.reshape(-1)[0] for value in receivers])
        timing = torch.stack(
            [value.timing_microseconds.reshape(-1)[0] for value in receivers]
        )
        torch.testing.assert_close(
            result.cfo_error_hz,
            torch.sqrt(torch.mean((cfo - config.channel.cfo_hz).abs().square())),
        )
        torch.testing.assert_close(
            result.timing_error_microseconds,
            torch.sqrt(
                torch.mean((timing - config.channel.delay_seconds * 1e6).abs().square())
            ),
        )
        assert len({value.cfo_hz.data_ptr() for value in receivers}) == 4
        first = result.slots[0]
        samples = (
            first.receiver.cfo_hz,
            first.receiver.channel_estimates[0].estimate,
            first.receiver.equalizer_weights[0],
            first.transmit.resource_grid,
            first.raw_receive_grid,
        )
        expected = [value.clone() for value in samples]
        plan.run(None)
        for value, snapshot in zip(samples, expected, strict=True):
            torch.testing.assert_close(value, snapshot, rtol=0, atol=0)
    finally:
        plan.close()
