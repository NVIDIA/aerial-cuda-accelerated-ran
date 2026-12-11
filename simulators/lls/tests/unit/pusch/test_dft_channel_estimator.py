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

"""Synthetic DFT PUSCH reference vectors and receiver routing."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from aerial_lls.pusch.catalogs.performance import pusch_performance_case
from aerial_lls.pusch.channel_estimator import PuschChannelEstimator
from aerial_lls.pusch.receiver_performance import (
    _correct_cfo_estimates,
    _estimate_channels,
    _estimate_covariance,
    prepare_performance_channel_estimators,
)
from tests._paths import TEST_ROOT

FIXTURES = TEST_ROOT / "fixtures/pusch_dft"


@pytest.mark.parametrize("rb_size", (1, 2, 3))
def test_dft_small_allocations_disable_virtual_extension(rb_size: int) -> None:
    base = pusch_performance_case(7911).config(channel_estimator=4)
    config = replace(
        base,
        allocation=replace(base.allocation, rb_size=rb_size),
        dmrs=replace(base.dmrs, symbols=(3,)),
    )
    estimator = PuschChannelEstimator(
        config, device="cpu", complex_dtype=torch.complex64
    )
    assert estimator.dft is not None
    assert not estimator.dft.use_virtual
    grid = torch.ones(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
    )
    reference = torch.ones((6 * rb_size, 1), dtype=torch.complex64)
    result = estimator.run(grid, reference)
    assert torch.isfinite(result.estimate).all()


def test_dft_double_symbol_positions_align_measurements() -> None:
    base = pusch_performance_case(7911).config(channel_estimator=4)
    config = replace(
        base,
        allocation=replace(base.allocation, rb_size=8),
        dmrs=replace(
            base.dmrs, symbols=(3, 4, 11, 12), max_length=2, port_indices=(1,)
        ),
    )
    grid = torch.ones(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
    )
    reference = torch.ones((48, 4), dtype=torch.complex64)
    estimates = _estimate_channels(config, grid, reference)
    assert len(estimates) == 2
    corrected = _correct_cfo_estimates(config, estimates, torch.zeros(1))
    assert len(corrected) == 2
    covariance, noise = _estimate_covariance(config, grid, reference, corrected)
    assert torch.isfinite(covariance).all()
    assert torch.isfinite(noise).all()


@pytest.mark.parametrize("layers", (1, 2))
@pytest.mark.parametrize("virtual", (False, True))
def test_dft_reference_vectors(layers: int, virtual: bool) -> None:
    """Reference covers LS, timing, delay taps, and interpolated channels."""
    with np.load(FIXTURES / f"ls{layers}_virtual{int(virtual)}.npz") as fixture:
        reference = {key: fixture[key] for key in fixture.files}
    base = pusch_performance_case(7911).config(channel_estimator=4)
    config = replace(
        base,
        allocation=replace(base.allocation, rb_size=8, layers=layers),
        dmrs=replace(base.dmrs, symbols=(3,), port_indices=tuple(range(1, layers + 1))),
        receiver=replace(base.receiver, dft_use_virtual_prbs=virtual),
    )
    rx = torch.zeros(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
    )
    rx[:96, 2, :] = torch.from_numpy(reference["receive_dmrs"])
    estimator = PuschChannelEstimator(
        config, device="cpu", complex_dtype=torch.complex64
    )
    result = estimator.run(rx, torch.from_numpy(reference["dmrs_sequence"]))
    expected = torch.from_numpy(reference["estimate"])
    torch.testing.assert_close(
        result.estimate[:, :, :96], expected, atol=4e-6, rtol=4e-6
    )
    torch.testing.assert_close(
        result.delay_mean[0],
        torch.from_numpy(reference["delay"]).mean(),
        atol=1e-7,
        rtol=0,
    )
    torch.testing.assert_close(
        estimator.dft.run(rx, torch.from_numpy(reference["dmrs_sequence"]))[3],
        torch.from_numpy(reference["ls"]),
        atol=1e-7,
        rtol=0,
    )
    assert torch.count_nonzero(result.estimate[:, :, 96:]) == 0
    assert torch.isfinite(torch.from_numpy(reference["delay_domain"])).all()
    assert torch.isfinite(torch.from_numpy(reference["noise_variance"]))


@pytest.mark.parametrize(
    "variant,ports,symbols",
    (
        ("time", (1, 5), (3, 4)),
        ("grid", (1, 3), (3,)),
    ),
)
def test_dft_occ_reference_vectors(
    variant: str, ports: tuple[int, ...], symbols: tuple[int, ...]
) -> None:
    with np.load(FIXTURES / f"{variant}.npz") as fixture:
        reference = {key: fixture[key] for key in fixture.files}
    base = pusch_performance_case(7911).config(channel_estimator=4)
    config = replace(
        base,
        allocation=replace(base.allocation, rb_size=8, layers=2),
        dmrs=replace(
            base.dmrs, symbols=symbols, max_length=len(symbols), port_indices=ports
        ),
    )
    rx = torch.zeros(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
    )
    rx[:96, 2:4, :] = torch.from_numpy(reference["receive_dmrs"])
    estimator = PuschChannelEstimator(
        config, device="cpu", complex_dtype=torch.complex64
    )
    result = estimator.run(rx, torch.from_numpy(reference["dmrs_sequence"]))
    torch.testing.assert_close(
        result.estimate[:, :, :96],
        torch.from_numpy(reference["estimate"]),
        atol=4e-6,
        rtol=4e-6,
    )
    torch.testing.assert_close(
        estimator.dft.run(rx, torch.from_numpy(reference["dmrs_sequence"]))[3],
        torch.from_numpy(reference["ls"]),
        atol=1e-7,
        rtol=0,
    )


def test_performance_path_uses_one_dft_pass_per_dmrs_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = pusch_performance_case(7911).config(channel_estimator=4)
    config = replace(
        config,
        allocation=replace(config.allocation, rb_size=8),
        receiver=replace(config.receiver, dft_use_virtual_prbs=False),
    )
    estimators = prepare_performance_channel_estimators(
        config,
        device="cpu",
        complex_dtype=torch.complex64,
    )
    calls = [0] * len(estimators)
    for index, estimator in enumerate(estimators):
        original = estimator.run

        def counted(
            *args: object, _index: int = index, _original=original, **kwargs: object
        ):
            calls[_index] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(estimator, "run", counted)
    grid = torch.zeros(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
    )
    references = torch.ones((48, len(config.dmrs.symbols)), dtype=torch.complex64)
    result = _estimate_channels(config, grid, references, estimators)
    assert len(result) == len(estimators)
    assert calls == [1] * len(estimators)


def test_mmimo_dft_uses_full_allocation() -> None:
    config = pusch_performance_case(7721).config(channel_estimator=4)
    assert all(value.receiver.channel_estimator == 4 for value in config.pusch)
    for value in config.pusch:
        local = replace(value, dmrs=replace(value.dmrs, symbols=value.dmrs.symbols[:1]))
        estimator = PuschChannelEstimator(
            local, device="cpu", complex_dtype=torch.complex64
        )
        assert estimator.dft is not None
        assert not estimator._prg_estimators
        assert estimator.dft.config.allocation.rb_size == value.allocation.rb_size


@pytest.mark.gpu
def test_dft_estimator_captures_and_replays_cuda_graph() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with np.load(FIXTURES / "ls1_virtual1.npz") as fixture:
        received = torch.from_numpy(fixture["receive_dmrs"].copy())
        sequence = torch.from_numpy(fixture["dmrs_sequence"].copy())
    base = pusch_performance_case(7911).config(channel_estimator=4)
    config = replace(
        base,
        allocation=replace(base.allocation, rb_size=8),
        dmrs=replace(base.dmrs, symbols=(3,)),
    )
    grid = torch.zeros(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        device="cuda",
        dtype=torch.complex64,
    )
    grid[:96, 2, :] = received.to("cuda")
    sequence = sequence.to("cuda")
    estimator = PuschChannelEstimator(
        config, device="cuda", complex_dtype=torch.complex64
    )
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            expected = estimator.run(grid, sequence).estimate
    torch.cuda.current_stream().wait_stream(warmup)
    expected = expected.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = estimator.run(grid, sequence).estimate
    graph.replay()
    torch.testing.assert_close(captured, expected, atol=4e-6, rtol=4e-6)
