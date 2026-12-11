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

"""Pinned LLS TC7201 flat-channel and noise behavior."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aerial_lls.channel import (
    add_awgn,
    add_awgn_interference,
    apply_flat_channel,
    apply_time_impairments,
    bfp_roundtrip,
    derive_channel_matrix,
    fixed_point_roundtrip,
)
from aerial_lls.pusch import AwgnInterferenceConfig, PuschCaseConfig
from aerial_lls.runtime import ThreefryStream
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _config() -> PuschCaseConfig:
    manifest = json.loads(
        (
            ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_semantic_manifest.json"
        ).read_text()
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


def test_tc7201_channel_matrix_matches_lls_init_chan() -> None:
    expected = np.array(
        [
            [
                -0.2085988 + 0.9780013j,
                0.27811229 - 0.96054857j,
                0.70565916 + 0.70855145j,
                -0.77254093 - 0.63496497j,
            ],
            [
                -0.99606584 + 0.08861629j,
                -0.63947773 - 0.76880962j,
                0.52692135 + 0.84991405j,
                0.17865471 + 0.98391183j,
            ],
            [
                0.88990304 - 0.45614974j,
                -0.49480141 + 0.86900608j,
                -0.73532172 - 0.6777182j,
                -0.09753452 - 0.99523214j,
            ],
            [
                0.2404189 + 0.97066923j,
                0.89002302 - 0.45591559j,
                -0.01697597 - 0.9998559j,
                -0.99821253 - 0.0597641j,
            ],
        ],
        dtype=np.complex128,
    )
    actual = derive_channel_matrix(_config().channel, device="cpu").numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=8e-9)


def test_flat_channel_and_awgn_preserve_lls_layout_and_stream_offset() -> None:
    config = _config()
    grid = torch.zeros((3, 2, 4), dtype=torch.complex128)
    grid[..., 0] = torch.arange(6, dtype=torch.float64).reshape(3, 2)
    matrix = derive_channel_matrix(config.channel, device="cpu")
    clean = apply_flat_channel(grid, matrix, gain=config.channel.gain)
    torch.testing.assert_close(clean, grid[..., :1] * matrix[:1, :], rtol=0, atol=0)
    stream = ThreefryStream(7201, device="cpu")
    stream.reset()
    stream.payload_bits(config.coding.transport_block_size)
    before = int(stream.offset)
    noise, noisy = add_awgn(clean, config.channel.snr_db, stream)
    assert int(stream.offset) == before + 2 * clean.numel()
    torch.testing.assert_close(noisy, clean + noise, rtol=0, atol=0)


def test_awgn_interference_matches_lls_stream_and_spatial_order() -> None:
    config = AwgnInterferenceConfig(
        count=1,
        sir_db=24.131746756198822,
        input_antennas=4,
        output_antennas=2,
        matrix_rng_seed=7491,
        matrix_rng_offset=18501,
        gain=1.0,
    )
    values = torch.zeros((3, 2), dtype=torch.complex128)
    stream = ThreefryStream(7491, device="cpu")
    stream.offset.fill_(144 + 2 * values.numel())
    interference, received = add_awgn_interference(values, config, stream)
    expected = torch.tensor(
        [
            [
                0.016024130249765761 + 0.012725850849323872j,
                0.046798305572062708 - 0.10633117537849654j,
            ],
            [
                0.056671450725775403 + 0.06903983642158823j,
                0.058945154634382158 + 0.024526152429710582j,
            ],
            [
                -0.16171116052310019 + 0.14863661852988497j,
                0.047890072760542635 - 0.004000114015755965j,
            ],
        ],
        dtype=torch.complex128,
    )
    torch.testing.assert_close(interference, expected, rtol=0, atol=1e-15)
    torch.testing.assert_close(received, expected, rtol=0, atol=1e-15)
    assert int(stream.offset) == 144 + 2 * values.numel() + 2 * 3 * 4


def test_bfp_roundtrip_retains_shape_and_device() -> None:
    values = torch.complex(
        torch.linspace(-1, 1, 24, dtype=torch.float64),
        torch.linspace(1, -1, 24, dtype=torch.float64),
    ).reshape(3, 2, 4)
    projected = bfp_roundtrip(values)
    assert projected.shape == values.shape
    assert projected.device == values.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_bfp_roundtrip_uses_exact_power_of_two_block_exponent() -> None:
    values = torch.zeros((24, 1, 1), dtype=torch.complex128, device="cuda")
    # With the default UL beta the real component scales to exactly 8192.
    # This block must use exponent one even when CUDA log2 rounds downward.
    values[0, 0, 0] = 1.9990234375 + 0.1737060546875j
    # Put an exponent-four block after it. The second value scales to a
    # mantissa that is exactly divisible by 16, exercising the binary scale
    # used before the BFP floor operation.
    values[12, 0, 0] = 16 + 0j
    values[13, 0, 0] = 0.2734375 + 0j

    projected = bfp_roundtrip(values, iq_width=14)

    expected = torch.tensor(
        1.9990234375 + 0.17325520515441895j,
        dtype=torch.complex128,
        device="cuda",
    )
    torch.testing.assert_close(projected[0, 0, 0], expected, rtol=0, atol=0)
    assert projected[13, 0, 0].real.item() == 0.2733039855957031


def test_fixed_point_roundtrip_matches_lls_signed_rounding_and_clipping() -> None:
    values = torch.tensor(
        [-20 - 20j, -0.75 - 0.25j, 0.25 + 0.75j, 20 + 20j],
        dtype=torch.complex128,
    )
    projected = fixed_point_roundtrip(values)
    expected = torch.tensor(
        [
            -16 - 16j,
            -0.75 - 0.25j,
            0.25 + 0.75j,
            (32767 / 2048) + (32767 / 2048) * 1j,
        ],
        dtype=torch.complex128,
    )
    torch.testing.assert_close(projected, expected, rtol=0, atol=0)


def test_time_impairments_apply_integer_delay_before_cfo() -> None:
    samples = torch.tensor(
        [[1 + 0j], [2 + 0j], [3 + 0j], [4 + 0j]], dtype=torch.complex128
    )
    projected = apply_time_impairments(
        samples,
        delay_seconds=0.25,
        cfo_hz=1.0,
        sample_period_seconds=0.25,
    )
    expected = torch.tensor(
        [[4 + 0j], [0 + 1j], [-2 + 0j], [0 - 3j]], dtype=torch.complex128
    )
    torch.testing.assert_close(projected, expected, rtol=0, atol=1e-15)
