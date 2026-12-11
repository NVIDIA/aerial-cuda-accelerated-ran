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

"""Pinned LLS gates for the representative Level-2 PUSCH performance set."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.pusch import (
    LEVEL2_PERFORMANCE_CASES,
    CdlChannelConfig,
    PuschPerformancePlan,
    performance_case_config,
)
from aerial_lls.runtime import ExecutionPolicy


def test_level2_performance_catalog_matches_lls_daily_profile() -> None:
    assert LEVEL2_PERFORMANCE_CASES == (
        7001,
        7016,
        7051,
        7055,
        7101,
        7801,
        7821,
        7901,
        7911,
        7912,
        7915,
        7916,
        7950,
        7978,
        7984,
        7992,
    )


@pytest.mark.parametrize("case_id", range(7978, 7984))
def test_mode_11_pi2_bpsk_cases_use_24_prbs(case_id: int) -> None:
    config = performance_case_config(case_id)

    assert config.carrier.grid_resource_blocks == 24


@pytest.mark.parametrize(
    ("case_id", "snr_db"),
    (
        (7978, -8.5),
        (7979, -7.75),
        (7980, -7.25),
        (7981, -6.5),
        (7982, -5.75),
        (7983, -5.0),
    ),
)
def test_mode_11_pi2_bpsk_cases_use_qualified_snr_boundaries(
    case_id: int, snr_db: float
) -> None:
    assert performance_case_config(case_id).channel.snr_db == snr_db


@pytest.mark.parametrize(
    ("case_id", "sample_rate_hz", "samples_per_slot", "fir_length"),
    (
        (7016, 30_720_000.0, 30_720, 16),
        (7055, 15_360_000.0, 7_680, 8),
    ),
)
def test_narrow_grid_fading_cases_use_post_update_carrier_sample_grid(
    case_id: int,
    sample_rate_hz: float,
    samples_per_slot: int,
    fir_length: int,
) -> None:
    config = performance_case_config(case_id)
    assert config.carrier.sample_rate_hz == sample_rate_hz
    assert config.carrier.samples_per_slot == samples_per_slot
    assert config.channel.sample_rate_hz == sample_rate_hz
    assert config.channel.sample_period_seconds == 1 / sample_rate_hz
    assert config.channel.fir_length == fir_length


@pytest.mark.parametrize(
    ("case_id", "enabled", "maximum"),
    (
        (7001, True, 4),
        (7051, False, 1),
        (7101, False, 1),
        (7801, True, 4),
        (7950, False, 1),
        (7978, False, 1),
        (7992, True, 4),
    ),
)
def test_level2_performance_harq_policy_matches_lls(
    case_id: int, enabled: bool, maximum: int
) -> None:
    harq = performance_case_config(case_id).harq
    assert harq.enabled is enabled
    assert harq.minimum_transmissions == 1
    assert harq.maximum_transmissions == maximum
    assert harq.redundancy_versions == (0, 2, 3, 1)


@pytest.mark.parametrize("case_id", range(7911, 7919))
def test_mode_10_measurement_cases_disable_harq(case_id: int) -> None:
    harq = performance_case_config(case_id).harq

    assert not harq.enabled
    assert harq.minimum_transmissions == 1
    assert harq.maximum_transmissions == 1
    assert harq.redundancy_versions == (0, 2, 3, 1)


@pytest.mark.gpu
def test_tc7801_cdl_auto_harq_matches_oracle(
    assert_matlab_pusch_measurements,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = performance_case_config(7801)
    assert isinstance(config.channel, CdlChannelConfig)
    result = PuschPerformancePlan(
        config,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)

    assert result.code_blocks.item() == 80
    assert result.code_block_errors.item() == 20
    assert result.transport_blocks.item() == 20
    assert result.transport_block_errors.item() == 10
    assert result.tber.item() == 0.5
    assert_matlab_pusch_measurements(result, config)

    assert tuple(slot.redundancy_version for slot in result.slots) == (
        0,
        2,
        0,
        2,
        0,
        2,
        0,
        2,
        0,
        2,
        0,
        2,
        0,
        2,
        0,
        2,
        0,
        2,
        0,
        2,
    )
    assert tuple(slot.new_data_indicator for slot in result.slots) == (
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
    )
    assert result.slots[-1].receiver.derate_matched_llrs.device.type == "cuda"
