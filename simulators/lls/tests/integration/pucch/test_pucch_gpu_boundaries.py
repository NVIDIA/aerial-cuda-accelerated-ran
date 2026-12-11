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

"""GPU regressions for PUCCH forced-zero detector contracts."""

from typing import Any

import pytest
import torch

from aerial_lls.pucch import PucchPerformancePlan, resolve_performance_case
from aerial_lls.pucch.catalogs.gentv import pucch_gentv_case
from aerial_lls.runtime import ExecutionPolicy

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)


@pytest.mark.parametrize("case_id", (6601, 6604))
def test_forced_zero_f2_f3_outputs_match_lls_contract(case_id: int) -> None:
    execution = pucch_gentv_case(case_id).run(
        policy=ExecutionPolicy(
            device="cuda:0",
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        )
    )
    detection = execution.accepted.detections[0]

    assert int(detection.dtx.item()) == 1
    assert torch.all(detection.sequence1 == 2)
    assert detection.timing_microseconds.item() == 0
    for measurement in (
        detection.sinr_db,
        detection.rsrp_db,
        detection.rssi_db,
        detection.interference_db,
    ):
        assert measurement.item() == -99

    llrs = detection.front_end_llrs
    if case_id == 6601:
        assert torch.isnan(llrs[0::2]).all()
        assert torch.count_nonzero(llrs[1::2]).item() == 0
    else:
        width = 12 * execution.accepted.config.pdus[0].prb_size
        zero_positions = torch.zeros_like(llrs, dtype=torch.bool)
        zero_positions[1::width] = True
        assert torch.count_nonzero(llrs[zero_positions]).item() == 0
        assert torch.isnan(llrs[~zero_positions]).all()


@pytest.mark.gpu
def test_performance_pdus_share_their_single_lls_ue_channel() -> None:
    # This frozen count predates continuous TDL state across slot boundaries.
    config = resolve_performance_case(
        6201, format_type=2, test_mode=3, frames=1, legacy_slot_channel=True
    )
    plan = PucchPerformancePlan(
        config,
        ExecutionPolicy(
            device="cuda:0",
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        ),
    )
    try:
        result = plan.run(None)
        assert plan._channel_groups == ((0, 1, 2, 3, 4),)
        assert len(plan._matrices) == 1
        assert len(plan._tdl_configs) == 1
        assert plan._tdl_configs[0].payload_rng_offset == 4677
        assert (result.total, result.errors, result.missed_ack) == (400, 12, 12)
    finally:
        plan.close()


@pytest.mark.gpu
def test_default_performance_carries_tdl_state_between_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aerial_lls.pucch.performance as performance

    propagate = performance.apply_tdl_channels_batched_continuous
    transitions = []

    def record_transition(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        result = propagate(*args, **kwargs)
        transitions.append(
            (kwargs["fir_state"], kwargs["delay_state"], result[1], result[2])
        )
        return result

    monkeypatch.setattr(
        performance, "apply_tdl_channels_batched_continuous", record_transition
    )
    config = resolve_performance_case(6201, format_type=2, test_mode=3, frames=1)
    assert not config.legacy_slot_channel
    plan = PucchPerformancePlan(
        config,
        ExecutionPolicy(
            device="cuda:0",
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        ),
    )
    try:
        result = plan.run(None)
        assert result.total == 400
        assert len(transitions) == config.carrier.slots_per_frame
        assert transitions[0][:2] == (None, None)
        channel = plan._tdl_configs[0]
        groups = len(plan._channel_groups)
        antennas = config.carrier.gnb_antennas
        delay_samples = round(channel.delay_seconds / channel.sample_period_seconds)
        for _, _, fir, delay in transitions:
            assert isinstance(fir, torch.Tensor) and fir.numel() > 0
            assert fir.shape == (groups, antennas, channel.fir_length - 1)
            assert isinstance(delay, torch.Tensor)
            # Zero configured delay correctly has an empty time dimension.
            assert delay.shape == (groups, delay_samples, antennas)
        for previous, current in zip(transitions, transitions[1:]):
            assert current[0] is previous[2]
            assert current[1] is previous[3]
    finally:
        plan.close()
