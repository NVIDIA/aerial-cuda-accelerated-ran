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

"""Exact CDL FIR consumes the owning realization and the selected matrix window."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.channel import cdl
from aerial_lls.interop.matlab.structure import struct


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_exact_fir_reuses_realization_and_matrix_geometry(monkeypatch, device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    generator = torch.Generator().manual_seed(17)
    samples = torch.randn((12, 2), generator=generator, dtype=torch.complex128).to(
        device
    )
    matrix = torch.randn((2, 3, 3, 4), generator=generator, dtype=torch.complex128).to(
        device
    )
    realization = cdl.CdlRealization(
        # Deliberately distinct: the accepted per-symbol path uses matrix FIR geometry.
        path_filters=torch.ones((7, 1), device=device),
        ray_initial=torch.empty(0, device=device),
        ray_doppler_hz=torch.empty(0, device=device),
        batched_matrix=matrix,
        batch_samples=4,
    )
    original_samples = samples.clone()
    original_matrix = matrix.clone()
    configuration = struct(
        sample_period_seconds=1.0, gain=1.0, delay_seconds=0.0, cfo_hz=0.0
    )
    apply_exact = cdl._accumulate_exact_per_symbol_cdl_fir
    observed = []

    def observe(**kwargs):
        assert kwargs["realization"] is realization
        assert kwargs["source_samples"] is samples
        assert kwargs["input_samples"].data_ptr() == samples.data_ptr()
        assert kwargs["start_batch"] == 1
        assert kwargs["batch_count"] == 3
        assert kwargs["received_samples"].data_ptr() != samples.data_ptr()
        observed.append(realization)
        return apply_exact(**kwargs)

    monkeypatch.setattr(cdl, "_accumulate_exact_per_symbol_cdl_fir", observe)
    actual = cdl.apply_cdl_channel_per_symbol(
        samples, realization, configuration, current_time_seconds=4.0, fast=False
    )
    expected = cdl.apply_cdl_channel_per_symbol(
        samples, realization, configuration, current_time_seconds=4.0, fast=True
    )
    assert observed == [realization]
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(samples, original_samples, rtol=0, atol=0)
    torch.testing.assert_close(matrix, original_matrix, rtol=0, atol=0)
