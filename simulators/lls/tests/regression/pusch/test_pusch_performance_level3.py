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

"""Pinned LLS gates for the remaining Level-3 PUSCH performance cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig, PuschPerformancePlan, TdlChannelConfig
from aerial_lls.pusch.receiver_performance import _genie_sinr_measurements
from aerial_lls.runtime import ExecutionPolicy

CASE_MANIFESTS = Path(__file__).parent / "fixtures" / "case_manifests"


def _config(case_id: int) -> PuschCaseConfig:
    manifest = json.loads(
        (CASE_MANIFESTS / f"tc{case_id}_performance_manifest.json").read_text()
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


@pytest.mark.parametrize(
    ("case_id", "profile", "rb_size", "rx_antennas", "tdi_mode"),
    (
        (7912, "TDLA30-10-Low", 273, 4, 1),
        (7992, "TDLC300-100-Low", 24, 4, 2),
    ),
)
def test_level3_performance_manifests_match_lls(
    case_id: int,
    profile: str,
    rb_size: int,
    rx_antennas: int,
    tdi_mode: int,
) -> None:
    config = _config(case_id)
    assert isinstance(config.channel, TdlChannelConfig)
    assert config.channel.profile == profile
    assert config.allocation.rb_size == rb_size
    assert config.channel.output_antennas == rx_antennas
    assert config.receiver.tdi_mode == tdi_mode
    assert config.receiver.genie_channel_enabled
    assert config.receiver.genie_measurements_enabled == (case_id == 7912)
    assert config.receiver.genie_equalizer_enabled == (case_id == 7992)


def test_genie_sinr_uses_true_covariance_and_receive_combining_gain() -> None:
    config = _config(7912)
    assert config.allocation.layers == 1
    covariance = 0.01 * torch.eye(
        config.channel.output_antennas, dtype=torch.complex128
    ).reshape(
        config.channel.output_antennas,
        config.channel.output_antennas,
        1,
        1,
    ).repeat(1, 1, config.allocation.rb_size, 1)
    channel = torch.ones(
        (
            config.channel.output_antennas,
            config.allocation.layers,
            config.carrier.subcarriers,
        ),
        dtype=torch.complex128,
    )

    pre_sinr, post_sinr = _genie_sinr_measurements(
        config,
        tuple(channel for _ in config.dmrs.symbols),
        covariance,
    )

    assert pre_sinr.item() == pytest.approx(20.0, abs=1e-5)
    assert post_sinr.item() == pytest.approx(
        20.0 + 10 * torch.log10(torch.tensor(4.0)).item(), abs=1e-5
    )


@pytest.mark.gpu
@pytest.mark.parametrize("case_id", (7912, 7992))
def test_level3_performance_gpu_matches_oracle(
    case_id: int,
    assert_matlab_pusch_measurements,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = _config(case_id)
    result = PuschPerformancePlan(
        config,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    expected_code_blocks = 60 if case_id == 7912 else 20
    assert result.code_blocks.item() == expected_code_blocks
    assert result.code_block_errors.item() == 0
    assert result.transport_blocks.item() == 20
    assert result.transport_block_errors.item() == 0
    assert result.tber.item() == 0.0
    expected_nmse = -11.07 if case_id == 7912 else -3.64
    assert result.channel_estimation_nmse_db.item() == pytest.approx(
        expected_nmse, abs=0.01
    )
    assert_matlab_pusch_measurements(result, config)
    if case_id == 7912:
        assert result.cfo_error_hz.item() < 50
        assert result.timing_error_microseconds.item() < 0.25
        assert result.sinr_error_db.item() < 3
        assert result.post_eq_sinr_error_db.item() < 3
    tensors = (
        result.code_blocks,
        result.transport_block_errors,
        result.channel_estimation_nmse_db,
        result.slots[-1].raw_receive_grid,
        result.slots[-1].receiver.decoded_transport_block,
    )
    assert {value.device.type for value in tensors} == {"cuda"}
