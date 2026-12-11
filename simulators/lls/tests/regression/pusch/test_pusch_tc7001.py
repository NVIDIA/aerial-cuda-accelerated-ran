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

"""TC7001 configuration, transmitter, and fading-channel pilot gates."""

from __future__ import annotations

import hashlib

import pytest
import torch

from aerial_lls.channel import apply_tdl_channel, derive_tdl_matrix
from aerial_lls.pusch import (
    PuschCaseConfig,
    PuschPerformancePlan,
    TdlChannelConfig,
    performance_manifest,
    transmit_eager,
)
from aerial_lls.runtime import ExecutionPolicy, ThreefryStream


def _config() -> PuschCaseConfig:
    return PuschCaseConfig.from_semantic_manifest(performance_manifest(7001))


def _digest(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def test_tc7001_manifest_resolves_pinned_lls_configuration() -> None:
    config = _config()
    assert config.case_id == 7001
    assert config.carrier.samples_per_slot == 61440
    assert config.dmrs.symbols == (3, 12)
    assert config.allocation.data_symbols == (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14)
    assert config.coding.transport_block_size == 14856
    assert config.coding.code_blocks == 4
    assert config.coding.lifting_size == 384
    assert config.coding.filler_bits == 96
    assert config.coding.rate_matched_bits == 78624
    assert isinstance(config.channel, TdlChannelConfig)
    assert config.channel.phase_uniform_count == 2304
    assert config.channel.ul_phase_rng_offset == 69
    assert config.channel.dl_phase_rng_offset == 2373
    assert config.channel.payload_rng_offset == 4677
    assert config.channel.batch_samples == 8192
    assert config.channel.num_batches == 150
    assert config.channel.fir_tap_indices == (0, 1, 2, 4, 4, 6, 7, 15, 21, 30, 41, 59)
    assert config.channel.fir_length == 60


@pytest.mark.gpu
def test_tc7001_gpu_tx_and_tdl_match_frozen_lls_boundaries() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = _config()
    assert isinstance(config.channel, TdlChannelConfig)
    stream = ThreefryStream(config.channel.rng_seed, device="cuda:0")
    stream.offset.fill_(config.channel.payload_rng_offset)
    payload = stream.payload_bits(config.coding.transport_block_size)
    transmit = transmit_eager(config, payload, device="cuda:0")
    matrix = derive_tdl_matrix(config.channel, device="cuda:0")
    clean = apply_tdl_channel(
        transmit.time_waveform, matrix, config.channel, slot_index=0
    )

    assert (
        _digest(payload)
        == "0c3b1644614ddce05b3052fc290baa278819de7752949cb913e7227d89e7800d"
    )
    assert (
        _digest(transmit.resource_grid)
        == "73f35b2298ecaa7d072ca172a15239367ca3840192e59f03a9fbf5fa27560e66"
    )
    assert (
        _digest(transmit.time_waveform)
        == "1ca5f8cc4df66a327ce1ddf4a639ac8d2276219173db418797cf9f5122b89d3f"
    )
    assert (
        _digest(matrix)
        == "78345446fac40e45a1316d82dd2cb1df35d3772cbab5a6654881d6a25f0abb9e"
    )
    assert (
        _digest(clean)
        == "e4debf81d11d0c6e3a2ae1cd4a50ca425aa218b96b35b8ddd81257b92a96863a"
    )
    assert {
        payload.device.type,
        transmit.resource_grid.device.type,
        transmit.time_waveform.device.type,
        matrix.device.type,
        clean.device.type,
    } == {"cuda"}


@pytest.mark.gpu
def test_tc7001_full_frame_matches_performance_oracle(
    assert_matlab_pusch_measurements,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = _config()
    result = PuschPerformancePlan(
        config,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    assert result.code_blocks.item() == 80
    assert result.code_block_errors.item() == 0
    assert result.transport_blocks.item() == 20
    assert result.transport_block_errors.item() == 0
    assert result.cber.item() == 0.0
    assert result.tber.item() == 0.0
    assert_matlab_pusch_measurements(result, config)
    assert all(slot.receiver.transport_block_error.item() == 0 for slot in result.slots)
    tensors = (
        result.code_blocks,
        result.transport_block_errors,
        result.cfo_error_hz,
        result.slots[-1].raw_receive_grid,
        result.slots[-1].receiver.decoded_transport_block,
    )
    assert {value.device.type for value in tensors} == {"cuda"}
