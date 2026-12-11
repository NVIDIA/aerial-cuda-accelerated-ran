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

"""LLS PUSCH selector-2 RKHS configuration and tables."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig, derive_pusch_rkhs_tables
from aerial_lls.pusch.catalogs.performance import pusch_performance_case
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.pusch.rkhs import PuschRkhsEstimator


def test_tc7374_resolves_selector2_rkhs_case() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7374))
    assert config.receiver.channel_estimator == 2
    assert config.receiver.tdi_mode == 1
    assert config.allocation.rb_size == 64
    assert config.allocation.layers == 2
    assert config.dmrs.symbols == (3, 12)
    assert config.dmrs.cdm_groups_without_data == 1
    assert config.receiver_symbols == tuple(range(1, 15))


def test_273_prb_rkhs_uses_matlab_overlapping_edge_block() -> None:
    config = pusch_performance_case(7911).config(channel_estimator=2)
    config = replace(
        config,
        dmrs=replace(
            config.dmrs,
            symbols=config.dmrs.symbols[: config.dmrs.max_length],
        ),
    )
    estimator = PuschRkhsEstimator(config, device="cpu", complex_dtype=torch.complex64)

    assert [
        (input_prb, output_prb, count)
        for (input_prb, output_prb, count, _block) in estimator._blocks
    ] == [
        (0, 0, 64),
        (64, 64, 64),
        (128, 128, 64),
        (192, 192, 64),
        (209, 256, 17),
    ]
    assert [
        (seam_prb, input_prb)
        for (seam_prb, input_prb, _block) in estimator._seam_blocks
    ] == [
        (64, 32),
        (128, 96),
        (192, 160),
        (256, 209),
    ]
    assert estimator._seam_blocks[-1][2] is estimator._blocks[-1][3]
    assert all(
        child.eigenvectors is estimator._blocks[0][3].eigenvectors
        for _input_prb, _output_prb, _count, child in estimator._blocks
    )
    assert all(
        child.correlation is estimator._blocks[0][3].correlation
        for _seam_prb, _input_prb, child in estimator._seam_blocks
    )


def test_273_prb_rkhs_reuses_identical_edge_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = pusch_performance_case(7911).config(channel_estimator=2)
    config = replace(config, dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]))
    estimator = PuschRkhsEstimator(config, device="cpu", complex_dtype=torch.complex64)
    calls: dict[int, int] = {}

    def stub(child: PuschRkhsEstimator) -> None:
        calls[id(child)] = 0

        def run_block(
            receive_grid: torch.Tensor,
            reference: torch.Tensor,
        ) -> torch.Tensor:
            del reference
            calls[id(child)] += 1
            return torch.zeros(
                (
                    config.channel.output_antennas,
                    config.allocation.layers,
                    config.carrier.subcarriers,
                ),
                dtype=receive_grid.dtype,
                device=receive_grid.device,
            )

        monkeypatch.setattr(child, "run", run_block)

    for _input_prb, _output_prb, _count, child in estimator._blocks:
        stub(child)
    for _seam_prb, _input_prb, child in estimator._seam_blocks[:-1]:
        stub(child)
    monkeypatch.setattr(
        estimator,
        "_refine_single_layer_high_snr",
        lambda estimate, received, reference: estimate,
    )
    receive_grid = torch.zeros(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
    )
    reference = torch.ones(
        (6 * config.allocation.rb_size, 1),
        dtype=torch.complex64,
    )
    estimator.run(receive_grid, reference)
    assert calls[id(estimator._blocks[-1][3])] == 1


@pytest.mark.parametrize("case_id", range(7911, 7919))
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_batched_rkhs_windows_match_serial_on_cuda(case_id: int) -> None:
    config = pusch_performance_case(case_id).config(channel_estimator=2)
    config = replace(config, dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]))
    estimator = PuschRkhsEstimator(
        config,
        device="cuda:0",
        complex_dtype=torch.complex64,
    )
    generator = torch.Generator(device="cuda:0").manual_seed(case_id)
    receive_grid = torch.randn(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
        device="cuda:0",
        generator=generator,
    )
    reference = torch.ones(
        (6 * config.allocation.rb_size, 1),
        dtype=torch.complex64,
        device="cuda:0",
    )
    estimator.batch_windows = False
    serial = estimator.run(receive_grid, reference)
    estimator.batch_windows = True
    batched = estimator.run(receive_grid, reference)
    torch.testing.assert_close(batched, serial, rtol=5e-6, atol=3e-8)


@pytest.mark.parametrize("resource_blocks", (65, 128, 200))
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_batched_rkhs_matches_serial_for_other_block_layouts(
    resource_blocks: int,
) -> None:
    config = pusch_performance_case(7911).config(channel_estimator=2)
    config = replace(
        config,
        allocation=replace(config.allocation, rb_size=resource_blocks),
        dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]),
    )
    estimator = PuschRkhsEstimator(
        config,
        device="cuda:0",
        complex_dtype=torch.complex64,
    )
    generator = torch.Generator(device="cuda:0").manual_seed(resource_blocks)
    receive_grid = torch.randn(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
        device="cuda:0",
        generator=generator,
    )
    reference = torch.ones(
        (6 * resource_blocks, 1),
        dtype=torch.complex64,
        device="cuda:0",
    )
    estimator.batch_windows = False
    serial = estimator.run(receive_grid, reference)
    estimator.batch_windows = True
    batched = estimator.run(receive_grid, reference)
    torch.testing.assert_close(batched, serial, rtol=5e-6, atol=3e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fp64_rkhs_keeps_serial_windows_by_default() -> None:
    config = pusch_performance_case(7916).config(channel_estimator=2)
    config = replace(config, dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]))
    estimator = PuschRkhsEstimator(
        config,
        device="cuda:0",
        complex_dtype=torch.complex128,
    )
    assert not estimator.batch_windows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_batched_rkhs_windows_are_graph_capturable() -> None:
    config = pusch_performance_case(7916).config(channel_estimator=2)
    config = replace(config, dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]))
    estimator = PuschRkhsEstimator(
        config,
        device="cuda:0",
        complex_dtype=torch.complex64,
    )
    receive_grid = torch.randn(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
        device="cuda:0",
    )
    reference = torch.ones(
        (6 * config.allocation.rb_size, 1),
        dtype=torch.complex64,
        device="cuda:0",
    )
    stream = torch.cuda.Stream(device="cuda:0")
    stream.wait_stream(torch.cuda.current_stream(device="cuda:0"))
    with torch.cuda.stream(stream):
        estimator.run(receive_grid, reference)
    torch.cuda.current_stream(device="cuda:0").wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = estimator.run(receive_grid, reference)
    graph.replay()
    torch.cuda.synchronize(device="cuda:0")
    expected = estimator.run(receive_grid, reference)
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


def test_rkhs_seam_windows_taper_over_32_prbs_on_each_side() -> None:
    config = pusch_performance_case(7911).config(channel_estimator=2)
    config = replace(config, dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]))
    estimator = PuschRkhsEstimator(config, device="cpu", complex_dtype=torch.complex64)

    class ConstantBlock:
        def __init__(self, value: float) -> None:
            self.value = value

        def run(
            self, receive_grid: torch.Tensor, reference: torch.Tensor
        ) -> torch.Tensor:
            del reference
            return torch.full(
                (
                    config.channel.output_antennas,
                    config.allocation.layers,
                    config.carrier.subcarriers,
                ),
                self.value,
                dtype=receive_grid.dtype,
                device=receive_grid.device,
            )

    estimator._blocks = tuple(
        (input_prb, output_prb, count, ConstantBlock(float(index + 1)))
        for index, (input_prb, output_prb, count, _block) in enumerate(
            estimator._blocks
        )
    )
    estimator._seam_blocks = tuple(
        (seam_prb, input_prb, ConstantBlock(100.0 + index))
        for index, (seam_prb, input_prb, _block) in enumerate(estimator._seam_blocks)
    )
    estimator._refine_single_layer_high_snr = lambda estimate, received, reference: (
        estimate
    )
    receive_grid = torch.zeros(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
    )
    reference = torch.ones((6 * config.allocation.rb_size, 1), dtype=torch.complex64)
    estimate = estimator.run(receive_grid, reference)
    first = 12 * (config.allocation.start_prb_one_based - 1)
    for seam_index, seam_prb in enumerate((64, 128, 192, 256)):
        low_prb = seam_prb - 32
        high_prb = min(seam_prb + 32, config.allocation.rb_size)
        positions = torch.arange(12 * low_prb, 12 * high_prb) / 12
        weight = (1 - (positions - (seam_prb - 0.5)).abs() / 32).clamp(0, 1)
        baseline = torch.where(
            positions < seam_prb,
            torch.as_tensor(seam_index + 1),
            torch.as_tensor(seam_index + 2),
        )
        expected = baseline * (1 - weight) + (100 + seam_index) * weight
        torch.testing.assert_close(
            estimate[0, 0, first + 12 * low_prb : first + 12 * high_prb].real,
            expected,
        )


def test_single_layer_rkhs_refinement_corrects_high_snr_bias_only() -> None:
    config = pusch_performance_case(7912).config(channel_estimator=2)
    config = replace(
        config,
        dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]),
    )
    estimator = PuschRkhsEstimator(config, device="cpu", complex_dtype=torch.complex128)
    n_sc = 12 * config.allocation.rb_size
    frequency = torch.arange(n_sc, dtype=torch.float64)
    truth = 1 + 0.2 * torch.exp(
        -2j * torch.pi * frequency * 3.7 / config.carrier.fft_size
    )
    reference = torch.ones(n_sc // 2, 1, dtype=torch.complex128)
    symbol = config.dmrs.symbols[0] - 1
    estimate = torch.zeros((4, 1, config.carrier.subcarriers), dtype=torch.complex128)
    estimate[:, 0, :n_sc] = truth + 0.1

    clean = torch.zeros((config.carrier.subcarriers, 14, 4), dtype=torch.complex128)
    clean[:n_sc:2, symbol, :] = (2**0.5) * truth[::2, None]
    refined = estimator._refine_single_layer_high_snr(
        estimate.clone(), clean, reference
    )
    torch.testing.assert_close(
        refined[:, 0, :n_sc], truth.expand(4, -1), atol=1e-12, rtol=0
    )

    generator = torch.Generator().manual_seed(7912)
    noisy = clean.clone()
    noisy[:n_sc, symbol, :] += (
        torch.randn((n_sc, 4), generator=generator)
        + 1j * torch.randn((n_sc, 4), generator=generator)
    ) / 2**0.5
    unchanged = estimator._refine_single_layer_high_snr(
        estimate.clone(), noisy, reference
    )
    torch.testing.assert_close(unchanged, estimate, atol=0, rtol=0)


def test_single_layer_rkhs_uses_shorter_smoother_for_selective_channels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = pusch_performance_case(7913).config(channel_estimator=2)
    config = replace(
        config,
        dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]),
    )
    estimator = PuschRkhsEstimator(config, device="cpu", complex_dtype=torch.complex128)
    monkeypatch.setattr(
        estimator,
        "_smooth_pilot_residual",
        lambda residual, window: torch.ones_like(residual) * window,
    )
    n_sc = 12 * config.allocation.rb_size
    frequencies = torch.arange(n_sc, dtype=torch.float64)
    channels = (
        torch.ones(n_sc, dtype=torch.complex128),
        torch.exp(1j * torch.pi * frequencies / 48),
    )
    reference = torch.ones(n_sc // 2, 1, dtype=torch.complex128)
    symbol = config.dmrs.symbols[0] - 1
    for channel, expected_window in zip(channels, (25, 17), strict=True):
        estimate = torch.zeros(
            (4, 1, config.carrier.subcarriers), dtype=torch.complex128
        )
        estimate[:, 0, :n_sc] = channel
        received = torch.zeros(
            (config.carrier.subcarriers, 14, 4), dtype=torch.complex128
        )
        received[:n_sc:2, symbol, :] = (2**0.5) * (channel[::2, None] + 0.1)
        refined = estimator._refine_single_layer_high_snr(
            estimate.clone(), received, reference
        )
        torch.testing.assert_close(
            refined[:, 0, :n_sc],
            (channel[None, :] + expected_window).expand(4, -1),
            atol=1e-10,
            rtol=0,
        )


def test_two_layer_rkhs_refinement_separates_focc_residuals() -> None:
    config = pusch_performance_case(7916).config(channel_estimator=2)
    config = replace(
        config,
        dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]),
    )
    estimator = PuschRkhsEstimator(config, device="cpu", complex_dtype=torch.complex128)
    n_sc = 12 * config.allocation.rb_size
    frequency = torch.arange(n_sc, dtype=torch.float64)
    truth = torch.stack(
        (
            1
            + 0.2
            * torch.exp(-2j * torch.pi * frequency * 3.7 / config.carrier.fft_size),
            0.5
            + 0.1
            * torch.exp(-2j * torch.pi * frequency * 2.8 / config.carrier.fft_size),
        )
    )
    estimate = torch.zeros((4, 2, config.carrier.subcarriers), dtype=torch.complex128)
    estimate[:, :, :n_sc] = (
        truth + torch.tensor((0.1, 0.05), dtype=torch.complex128)[None, :, None]
    )
    reference = torch.ones(n_sc // 2, 1, dtype=torch.complex128)
    received = torch.zeros((config.carrier.subcarriers, 14, 4), dtype=torch.complex128)
    focc_sign = torch.ones(n_sc // 2, dtype=torch.float64)
    focc_sign[1::2] = -1
    symbol = config.dmrs.symbols[0] - 1
    received[:n_sc:2, symbol, :] = (2**0.5) * (
        truth[0, ::2] + focc_sign * truth[1, ::2]
    )[:, None]

    refined = estimator._refine_two_layer_high_snr(
        estimate.clone(), received, reference
    )
    before = torch.mean(torch.abs(estimate[:, :, :n_sc] - truth) ** 2)
    after = torch.mean(torch.abs(refined[:, :, :n_sc] - truth) ** 2)
    assert after < before / 100

    generator = torch.Generator().manual_seed(7916)
    noisy = received.clone()
    noisy[:n_sc, symbol, :] += (
        torch.randn((n_sc, 4), generator=generator)
        + 1j * torch.randn((n_sc, 4), generator=generator)
    ) / 2**0.5
    unchanged = estimator._refine_two_layer_high_snr(estimate.clone(), noisy, reference)
    torch.testing.assert_close(unchanged, estimate, atol=0, rtol=0)


def test_two_layer_rkhs_flat_pilot_guard_rejects_multipath() -> None:
    config = pusch_performance_case(7915).config(channel_estimator=2)
    config = replace(
        config,
        allocation=replace(config.allocation, rb_size=64),
        dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]),
    )
    estimator = PuschRkhsEstimator(config, device="cpu", complex_dtype=torch.complex128)
    n_sc = 12 * config.allocation.rb_size
    n_pilots = n_sc // 2
    reference = torch.ones(n_pilots, 1, dtype=torch.complex128)
    generator = torch.Generator().manual_seed(7915)
    noise = (
        torch.randn((n_sc, 4), generator=generator)
        + 1j * torch.randn((n_sc, 4), generator=generator)
    ) * (0.03 / 2**0.5)
    focc = torch.ones(n_pilots, dtype=torch.float64)
    focc[1::2] = -1
    flat_layers = torch.tensor(
        [[1.0, 0.5], [0.5, 1.0], [0.8, 0.3], [0.3, 0.8]],
        dtype=torch.complex128,
    )
    flat = noise.clone()
    flat[::2] += 2**0.5 * (
        flat_layers[:, 0][None, :] + focc[:, None] * flat_layers[:, 1][None, :]
    )
    assert bool(estimator._flat_two_layer_pilots(flat, reference))

    frequency = torch.arange(n_pilots, dtype=torch.float64)
    selective_layers = flat_layers.T[:, None, :] * torch.exp(
        -2j * torch.pi * frequency[None, :, None] / 128
    )
    selective = noise.clone()
    selective[::2] += 2**0.5 * (
        selective_layers[0] + focc[:, None] * selective_layers[1]
    )
    assert not bool(estimator._flat_two_layer_pilots(selective, reference))

    low_snr = flat + 20 * noise
    assert not bool(estimator._flat_two_layer_pilots(low_snr, reference))


def test_rkhs_64_prb_tables_match_lls_dimensions_and_spectrum() -> None:
    tables = derive_pusch_rkhs_tables()
    assert len(tables.prb_parameters) == 64
    assert len(tables.fft_parameters) == 6
    parameters = tables.prb_parameters[63]
    assert parameters.n_zp_dmrs_sc == 1024
    assert parameters.zp_index == 5
    assert parameters.n_cp_intervals == 141
    assert tables.correlations[63].shape == (3, 3, 141)
    assert tables.eigenvector_basis_changes[63].shape == (3, 6)
    assert tables.interpolation_basis[63].shape == (6, 3)
    assert tables.padded_eigenvectors[5].shape == (6, 1024)
    assert tables.interpolation_vectors[5].shape == (2049, 6)
    np.testing.assert_allclose(
        tables.eigenvalues[63],
        [369.7068559, 14.2020041, 0.0909070297],
        rtol=5e-9,
        atol=0,
    )
    np.testing.assert_allclose(
        parameters.sum_eigenvalues, 383.99976719482976, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("prbs", [1, 64])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_batched_rkhs_interpolation_matches_scalar_reconstruction(
    prbs: int,
    dtype: torch.dtype,
) -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7374))
    config = replace(
        config,
        allocation=replace(config.allocation, rb_size=prbs),
        dmrs=replace(config.dmrs, symbols=config.dmrs.symbols[:1]),
    )
    estimator = PuschRkhsEstimator(config, device="cpu", complex_dtype=dtype)
    rng = np.random.default_rng(7374)
    shape = (
        3,
        config.channel.output_antennas,
        config.allocation.layers,
        estimator.n_cp,
    )
    coefficients = torch.as_tensor(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        dtype=dtype,
    )
    intervals = torch.arange(estimator.n_cp - 1, -1, -1)
    grids = (0, 1)

    expected = torch.zeros(
        (config.allocation.layers, config.channel.output_antennas, 12 * prbs),
        dtype=dtype,
    )
    for layer, grid in enumerate(grids):
        frequency = estimator.interpolation_frequencies[grid]
        rows = estimator.interpolation_rows[grid]
        for antenna in range(config.channel.output_antennas):
            for index, interval in enumerate(intervals):
                wave = torch.exp(-2j * torch.pi * frequency * interval / estimator.n_zp)
                interpolation = (
                    estimator.interpolation_basis
                    @ coefficients[:, antenna, layer, index]
                )
                expected[layer, antenna] += wave * (rows @ interpolation)

    actual = estimator._interpolate(coefficients, intervals, grids)
    tolerance = 2e-4 if dtype == torch.complex64 else 1e-10
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
