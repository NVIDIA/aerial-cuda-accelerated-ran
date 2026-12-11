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

"""General PUSCH RX parity with the frozen LLS TC7201 boundaries."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aerial_lls.fronthaul.compression import fp16nv
from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan
from aerial_lls.runtime import ExecutionPolicy
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


@pytest.mark.gpu
def test_tc7201_general_irc_equalizer_and_soft_demapper_match_oracle() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = PuschCaseConfig.from_semantic_manifest(
        json.loads(
            (
                ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json"
            ).read_text()
        )
    )
    result = PuschCasePlan(
        config, ExecutionPolicy(device="cuda", fidelity="exact", precision="fp64")
    ).run(None)
    equalizer = result.receiver.equalizer
    # The receive grid crosses LLS's complex64 quantization boundary, but
    # exact channel estimation/equalization resumes in complex128.
    assert result.receiver.receive_grid.dtype is torch.complex64
    assert result.receiver.channel_estimate.estimate.dtype is torch.complex128
    assert equalizer.covariance.dtype is torch.complex128
    assert equalizer.weights.dtype is torch.complex128
    with np.load(ROOT / "tests/fixtures/tc7201/tc7201_lls_rx_trace.npz") as oracle:
        covariance = (
            equalizer.covariance[:, :, :, 0].permute(2, 1, 0).to(torch.complex64)
        )
        weights = equalizer.weights.permute(3, 2, 1, 0).to(torch.complex64)
        symbols = equalizer.symbols[:, :, 0].T.to(torch.complex64)
        assert torch.equal(
            covariance, torch.from_numpy(oracle["reference_nCov0"]).cuda()
        )
        assert torch.equal(
            weights, torch.from_numpy(oracle["reference_Eq_coef0"]).cuda()
        )
        assert torch.equal(symbols, torch.from_numpy(oracle["reference_X_est0"]).cuda())

        stored = np.zeros((8, 1, config.carrier.subcarriers, 13), dtype=np.float64)
        demapper = result.receiver.soft_demapper.grid.detach().cpu().numpy()
        stored[: demapper.shape[0]] = demapper
        stored = fp16nv(stored, config.channel.fp16_algorithm).transpose(3, 2, 1, 0)
        assert np.array_equal(stored, oracle["reference_eqOutLLRs0"])
        descrambled = result.receiver.trace["descrambled_llrs"].float().cpu().numpy()
        assert np.array_equal(descrambled.reshape(1, -1), oracle["reference_LLR_descr"])


@pytest.mark.parametrize(
    "device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu))
)
@pytest.mark.parametrize("mode", (0, 1, 2))
def test_demapper_uses_noise_pages_for_selected_tdi_mode(device, mode) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from dataclasses import replace

    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
    from aerial_lls.pusch.demapper import soft_demap_pusch

    original = pusch_gentv_case(7208).configs[0]
    config = replace(
        original,
        allocation=replace(
            original.allocation,
            start_prb_one_based=1,
            rb_size=1,
            layers=1,
            data_symbols=(1, 2, 4),
        ),
        coding=replace(original.coding, modulation_order=2),
        receiver=replace(original.receiver, tdi_mode=mode),
        dmrs=replace(
            original.dmrs, symbols=(3, 5), max_length=1, cdm_groups_without_data=2
        ),
    )
    values = torch.ones((12, 3, 1), dtype=torch.complex128, device=device)
    pages = (1.0,) if mode == 0 else (1.0, 2.0) if mode == 1 else (1.0, 2.0, 4.0)
    residual = torch.tensor(pages, dtype=torch.float64, device=device).expand(1, 12, -1)
    if mode == 0:
        residual = residual[..., 0]
    result = soft_demap_pusch(config, values, residual)
    denominators = (
        (1.0, 1.0, 1.0) if mode == 0 else (1.0, 1.0, 2.0) if mode == 1 else pages
    )
    expected = torch.tensor(
        [2.0 * 2.0**0.5 / noise for noise in denominators],
        dtype=torch.float64,
        device=device,
    )
    torch.testing.assert_close(result.grid[0, 0, 0], expected, rtol=1e-15, atol=0)


@pytest.mark.parametrize("rank", (2, 3))
def test_tdi2_rejects_missing_residual_pages(rank: int) -> None:
    from dataclasses import replace

    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
    from aerial_lls.pusch.demapper import soft_demap_pusch

    original = pusch_gentv_case(7208).configs[0]
    config = replace(original, receiver=replace(original.receiver, tdi_mode=2))
    symbols = len(config.receiver_symbols)
    values = torch.ones(
        (config.carrier.subcarriers, symbols, 1), dtype=torch.complex128
    )
    residual = torch.ones(
        (1, config.carrier.subcarriers, symbols - 1), dtype=torch.float64
    )
    if rank == 2:
        residual = residual[..., 0]
    with pytest.raises(ValueError, match="TDI mode 2.*per.symbol"):
        soft_demap_pusch(config, values, residual)


@pytest.mark.gpu
def test_tdi2_native_performance_receiver_matches_qpsk_noise_formula() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.pusch import PuschPerformancePlan, performance_case_config

    config = performance_case_config(7992, frame_count=1)
    assert config.receiver.tdi_mode == 2
    assert config.coding.modulation_order == 2
    plan = PuschPerformancePlan(
        config,
        ExecutionPolicy(device="cuda:0", fidelity="fast", precision="fp32"),
        slot_count=1,
    )
    try:
        receiver = plan.run(None).slots[0].receiver
        first = 12 * (config.allocation.start_prb_one_based - 1)
        count = 12 * config.allocation.rb_size
        values = receiver.equalized_symbols[first : first + count]
        noise = receiver.residual_errors[:, first : first + count].real.permute(1, 2, 0)
        assert noise.shape == values.shape
        metrics = (
            torch.stack((values.real, values.imag), dim=-1)
            * (2.0 * 2.0**0.5)
            / noise[..., None]
        )
        expected = metrics.permute(1, 0, 2, 3).reshape(-1)
        torch.testing.assert_close(
            receiver.scrambled_llrs, expected, rtol=1e-6, atol=1e-6
        )
    finally:
        plan.close()


@pytest.mark.gpu
def test_tdi2_demapper_replays_changed_noise_in_cuda_graph() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from dataclasses import replace

    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
    from aerial_lls.pusch.demapper import soft_demap_pusch

    original = pusch_gentv_case(7208).configs[0]
    config = replace(original, receiver=replace(original.receiver, tdi_mode=2))
    count = len(config.receiver_symbols)
    values = torch.ones(
        (config.carrier.subcarriers, count, 1), dtype=torch.complex128, device="cuda:0"
    )
    noise = (
        torch.arange(1, count + 1, dtype=torch.float64, device="cuda:0")
        .expand(1, config.carrier.subcarriers, -1)
        .clone()
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            expected = soft_demap_pusch(config, values, noise).grid.clone()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = soft_demap_pusch(config, values, noise)
    noise.mul_(2)
    graph.replay()
    torch.testing.assert_close(result.grid, expected / 2, rtol=0, atol=0)
