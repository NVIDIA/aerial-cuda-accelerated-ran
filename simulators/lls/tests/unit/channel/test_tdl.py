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

import torch

from aerial_lls.channel import (
    apply_tdl_channel_continuous,
    apply_tdl_channels_batched_continuous,
    derive_tdl_matrix,
)
from aerial_lls.channel.config import TdlChannelConfig


def _config() -> TdlChannelConfig:
    return TdlChannelConfig(
        profile="TDL-C",
        snr_db=0.0,
        gain=0.7,
        cfo_hz=400.0,
        delay_seconds=30e-6,
        input_antennas=1,
        output_antennas=2,
        rng_seed=1,
        phase_rng_seed=2,
        ul_phase_rng_offset=0,
        dl_phase_rng_offset=0,
        payload_rng_offset=0,
        doppler_hz=70.0,
        sample_rate_hz=100_000.0,
        sample_period_seconds=1e-5,
        frame_count=2,
        paths_per_tap=4,
        batch_rate_hz=1_000.0,
        path_delays_ns=(0.0, 10_000.0, 20_000.0),
        path_powers_db=(0.0, -3.0, -6.0),
        rx_power_scaling_db=0.0,
        fp16_algorithm=0,
    )


def test_continuous_tdl_split_matches_one_call_across_batch_boundary() -> None:
    config = _config()
    matrix = derive_tdl_matrix(
        config,
        device="cpu",
        dtype=torch.complex128,
        stable_ray_reduction=True,
    )
    generator = torch.Generator().manual_seed(7)
    samples = torch.randn(900, 1, dtype=torch.complex128, generator=generator)
    origin = torch.tensor(0, dtype=torch.int64)
    complete, complete_fir, complete_delay = apply_tdl_channel_continuous(
        samples,
        matrix,
        config,
        absolute_start_sample=origin,
        absolute_start_batch=0,
        start_offset_in_batch=0,
    )

    split = 357
    first, fir_state, delay_state = apply_tdl_channel_continuous(
        samples[:split],
        matrix,
        config,
        absolute_start_sample=origin,
        absolute_start_batch=0,
        start_offset_in_batch=0,
    )
    second, split_fir, split_delay = apply_tdl_channel_continuous(
        samples[split:],
        matrix,
        config,
        absolute_start_sample=torch.tensor(split, dtype=torch.int64),
        absolute_start_batch=split // config.batch_samples,
        start_offset_in_batch=split % config.batch_samples,
        fir_state=fir_state,
        delay_state=delay_state,
    )

    torch.testing.assert_close(torch.cat((first, second)), complete)
    torch.testing.assert_close(split_fir, complete_fir)
    torch.testing.assert_close(split_delay, complete_delay)


def test_continuous_tdl_uses_absolute_matrix_and_cfo_origins() -> None:
    config = _config()
    matrix_start_batch = 4
    matrix = derive_tdl_matrix(
        config,
        device="cpu",
        dtype=torch.complex128,
        start_batch=matrix_start_batch,
        stable_ray_reduction=True,
        num_batches=12,
    )
    absolute_start_sample = 437
    samples = torch.ones(500, 1, dtype=torch.complex128)
    complete, _, _ = apply_tdl_channel_continuous(
        samples,
        matrix,
        config,
        absolute_start_sample=torch.tensor(absolute_start_sample),
        absolute_start_batch=(absolute_start_sample // config.batch_samples),
        start_offset_in_batch=(absolute_start_sample % config.batch_samples),
        matrix_start_batch=matrix_start_batch,
    )
    assert complete.shape == (500, config.output_antennas)
    assert torch.isfinite(complete).all()


def test_batched_continuous_tdl_retains_each_ue_state() -> None:
    config = _config()
    matrix = derive_tdl_matrix(
        config,
        device="cpu",
        dtype=torch.complex128,
        stable_ray_reduction=True,
    )
    matrices = torch.stack((matrix, matrix))
    samples = torch.randn(
        900, 2, dtype=torch.complex128, generator=torch.Generator().manual_seed(8)
    )
    complete, complete_fir, complete_delay = apply_tdl_channels_batched_continuous(
        samples,
        matrices,
        (config, config),
        absolute_start_sample=torch.tensor(0),
        start_offset_in_batch=0,
    )
    split = 357
    first, fir_state, delay_state = apply_tdl_channels_batched_continuous(
        samples[:split],
        matrices,
        (config, config),
        absolute_start_sample=torch.tensor(0),
        start_offset_in_batch=0,
    )
    second, split_fir, split_delay = apply_tdl_channels_batched_continuous(
        samples[split:],
        matrices[..., split // config.batch_samples :],
        (config, config),
        absolute_start_sample=torch.tensor(split),
        start_offset_in_batch=split % config.batch_samples,
        fir_state=fir_state,
        delay_state=delay_state,
    )
    torch.testing.assert_close(torch.cat((first, second)), complete)
    torch.testing.assert_close(split_fir, complete_fir)
    torch.testing.assert_close(split_delay, complete_delay)
