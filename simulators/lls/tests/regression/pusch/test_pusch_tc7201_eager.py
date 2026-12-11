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

"""TC7201 eager transmit parity against frozen LLS semantic boundaries."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig, first_trace_divergence, transmit_eager
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _configuration() -> PuschCaseConfig:
    manifest = json.loads(
        (
            ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_semantic_manifest.json"
        ).read_text()
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


def _oracle() -> dict[str, np.ndarray]:
    with np.load(
        ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_tx_trace.npz",
        allow_pickle=False,
    ) as values:
        return {name: values[name].copy() for name in values.files}


@pytest.mark.gpu
def test_tc7201_eager_matches_every_frozen_boundary() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    oracle = _oracle()
    payload = torch.from_numpy(oracle["transport_block_crc"][:-24].copy()).cuda()
    result = transmit_eager(_configuration(), payload)
    assert first_trace_divergence(result.trace, oracle) is None
    assert result.resource_grid.data_ptr() == result.trace["resource_grid"].data_ptr()
    assert (
        result.time_waveform.data_ptr() == result.trace["ofdm_time_waveform"].data_ptr()
    )


def test_first_divergence_is_deterministic_and_semantic() -> None:
    oracle = _oracle()
    actual = {name: torch.from_numpy(value.copy()) for name, value in oracle.items()}
    actual["transport_block_crc"][0] ^= 1
    divergence = first_trace_divergence(actual, oracle)
    assert divergence is not None
    assert divergence.name == "transport_block_crc"
    assert divergence.reason == "exact value mismatch"


def test_tc7201_cpu_eager_matches_through_the_frequency_grid() -> None:
    oracle = _oracle()
    payload = torch.from_numpy(oracle["transport_block_crc"][:-24].copy())
    result = transmit_eager(_configuration(), payload)
    frequency_trace = {
        name: value
        for name, value in result.trace.items()
        if name != "ofdm_time_waveform"
    }
    frequency_oracle = {
        name: value for name, value in oracle.items() if name != "ofdm_time_waveform"
    }
    assert (
        first_trace_divergence(
            frequency_trace,
            frequency_oracle,
            trace_order=tuple(frequency_trace),
        )
        is None
    )
