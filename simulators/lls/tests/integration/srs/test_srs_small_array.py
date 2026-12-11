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

"""Four-port SRS estimation with genuine small-array spatial processing."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
import torch

from aerial_lls.srs.config import SrsCaseConfig, resolve_gentv_case
from aerial_lls.srs.cuphy_receiver import detect_srs_cuphy
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.transmitter import transmit_srs


@pytest.fixture(autouse=True)
def restore_torch_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _small_config(estimator: int, shifts: tuple[int, ...]) -> SrsCaseConfig:
    base = resolve_gentv_case(8559)
    pdus = tuple(
        replace(
            base.pdus[0],
            ue_index=index,
            antenna_ports=1,
            cyclic_shift=shift,
            total_ue_antennas=1,
            resource_set_ue_antennas=1,
            sampled_ue_antennas=1,
            frequency_shift=0,
            prg_size=4,
        )
        for index, shift in enumerate(shifts)
    )
    return replace(
        base,
        carrier=replace(
            base.carrier, gnb_antennas=4, gnb_srs_antennas=4, ue_antennas=1
        ),
        pdus=pdus,
        channels=tuple(base.channels[0] for _ in shifts),
        scheduled_ue_count=len(shifts),
        algorithm=replace(base.algorithm, estimator=estimator),
    )


@pytest.mark.parametrize(
    "device_name", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize("estimator", [1, 2])
@pytest.mark.parametrize("shifts", [(0,), (0, 6), (0, 3, 6, 9)])
def test_four_rx_recovers_multiplexed_flat_channels(
    estimator: int,
    shifts: tuple[int, ...],
    device_name: str,
) -> None:
    """Catch rejected four-Rx inputs, spatial padding, and swapped antenna/user axes."""
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = _small_config(estimator, shifts)
    received = torch.zeros((3276, 14, 4), dtype=torch.complex64, device=device_name)
    channels = torch.tensor(
        [
            [1 + 0.2j, 0.7 - 0.4j, -0.3 + 0.9j, 0.5 + 0.6j],
            [0.4 - 0.7j, 1.1 + 0.2j, 0.8 + 0.1j, -0.6 - 0.2j],
            [0.6 + 0.4j, -0.5 + 0.8j, 1.2 - 0.4j, 0.3 - 0.9j],
            [-0.3 - 0.5j, 0.8 + 0.6j, 0.4 + 0.7j, 1.1 + 0.3j],
        ],
        dtype=torch.complex64,
        device=device_name,
    )
    for index, pdu in enumerate(config.pdus):
        transmitted = transmit_srs(
            pdu,
            config.carrier,
            slot_index=config.slot_index,
            device=device_name,
            dtype=torch.complex64,
        )
        received += transmitted.grid[:, :, 0, None] * channels[index]
    outputs, *_ = detect_srs_cuphy(received, config, derive_srs_receiver_tables())
    for index, output in enumerate(outputs):
        estimate = output.Hest[: output.nPrbGrps, :, 0]
        assert estimate.shape == (68, 4)
        # Finite delay windows leave spectral-edge bias in both array sizes.
        error = estimate - channels[index]
        assert error.abs().square().mean().sqrt() < 0.055
        torch.testing.assert_close(
            estimate[2:-2], channels[index].expand(64, 4), atol=0.09, rtol=0.01
        )
        assert torch.isfinite(output.widebandSnr)


def test_small_rkhs_bases_reconstruct_the_authored_spatial_kernel() -> None:
    """Catch using a truncated large-array eigensystem instead of the physical array."""
    from aerial_lls.srs.receiver_tables import derive_srs_rkhs_array_tables

    tables = derive_srs_rkhs_array_tables(4)
    for index, expected in enumerate(
        (np.ones((1, 1)), np.array([[1.0, 2 / np.pi], [2 / np.pi, 1.0]]))
    ):
        vectors = tables.eigenVecTable[index]
        values = tables.eigValTable[index]
        np.testing.assert_allclose(
            (vectors * values) @ vectors.conj().T, expected, atol=1e-14, rtol=1e-14
        )
    assert tables.eigenVecTable[0].shape == (1, 1)
    assert tables.eigenVecTable[1].shape == (2, 2)


@pytest.mark.parametrize("backend", ["numpy", "torch-block", "torch-batch"])
def test_mmse_physical_phase_report_preserves_existing_estimate(backend: str) -> None:
    """Restoring phase per tone must recover the physical complex channel."""
    from aerial_lls.srs.cuphy_receiver import (
        SrsReceiverPolicy,
        _parameters,
        _srs_compute_block_torch,
        computeSrsDescriptors,
        detect_srs_cuphy_reference,
        init_srs_rx_dataBase,
    )

    config = _small_config(0, (0,))
    diagnostic = replace(
        config, algorithm=replace(config.algorithm, report_physical_phase=True)
    )
    transmitted = transmit_srs(
        config.pdus[0],
        config.carrier,
        slot_index=config.slot_index,
        device="cpu",
        dtype=torch.complex128,
    )
    channel = torch.tensor(
        [1 + 0.3j, 0.6 - 0.4j, -0.8 + 0.2j, 0.5 + 0.9j], dtype=torch.complex128
    )
    # A real fractional delay causes the MMSE front end to remove a phase ramp.
    phase = torch.exp(-2j * torch.pi * torch.arange(3276) * 30e3 * 0.35e-6)
    received = transmitted.grid[:, :, 0, None] * phase[:, None, None] * channel
    table = derive_srs_receiver_tables()
    if backend == "numpy":
        baseline = detect_srs_cuphy_reference(received.numpy(), config, table)
        outputs = detect_srs_cuphy_reference(received.numpy(), diagnostic, table)
    elif backend == "torch-batch":
        baseline, *_ = detect_srs_cuphy(received, config, table)
        outputs, *_ = detect_srs_cuphy(received, diagnostic, table)
    else:
        parameters, cell = _parameters(config, 4)
        outputs, _ = init_srs_rx_dataBase(
            1, parameters, cell, torch.device("cpu"), torch.complex128
        )
        users, groups, _, blocks, *_ = computeSrsDescriptors(
            1, parameters, cell, table, outputs
        )
        outputs[0].HestPhysical = torch.zeros_like(outputs[0].Hest)
        policy = SrsReceiverPolicy(1, 32768.0, report_physical_phase=True)
        sliced = received[:, cell.srsStartSym : cell.srsEndSym + 1]
        for block in blocks:
            _srs_compute_block_torch(
                block, users, groups, outputs, sliced, table, policy
            )
        baseline, *_ = detect_srs_cuphy(received, config, table)
    expected = phase[::4][:816].reshape(68, 12).mean(dim=1)[:, None] * channel
    actual = torch.as_tensor(outputs[0].HestPhysical[:68, :, 0])
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    torch.testing.assert_close(
        torch.as_tensor(outputs[0].Hest),
        torch.as_tensor(baseline[0].Hest),
        atol=1e-12,
        rtol=1e-12,
    )


def test_four_rx_rkhs_scratch_uses_physical_spatial_dimensions() -> None:
    """Scratch reuse must clear coefficients without assuming three spatial eigenvectors."""
    from copy import deepcopy

    from aerial_lls.srs.cuphy_receiver import (
        _parameters,
        computeSrsDescriptors,
        init_srs_rx_dataBase,
    )
    from aerial_lls.srs.rkhs import RkhsSrsScratch, estimate_rkhs_srs

    config = _small_config(1, (0,))
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, 4)
    template, _ = init_srs_rx_dataBase(
        1, parameters, cell, torch.device("cpu"), torch.complex64
    )
    users, _, _, _, _, blocks, _ = computeSrsDescriptors(
        1, parameters, cell, table, template
    )
    shape = (3, 1, 2, 1, 2, 1024)
    scratch = RkhsSrsScratch(
        rx=torch.empty((816, 1, 2), dtype=torch.complex64),
        rx_cast=torch.empty((816, 1, 2), dtype=torch.complex64),
        impulse=torch.empty(shape, dtype=torch.complex64),
        reconstructed=torch.empty(shape, dtype=torch.complex64),
    )
    generator = torch.Generator().manual_seed(188)
    for samples in (
        torch.randn((3276, 1, 4), dtype=torch.complex64, generator=generator),
        torch.zeros((3276, 1, 4), dtype=torch.complex64),
    ):
        expected, actual = deepcopy(template[0]), deepcopy(template[0])
        estimate_rkhs_srs(samples, users[0], blocks[0], expected, table)
        estimate_rkhs_srs(samples, users[0], blocks[0], actual, table, scratch=scratch)
        torch.testing.assert_close(actual.Hest, expected.Hest)
        torch.testing.assert_close(
            actual.widebandNoiseEnergy, expected.widebandNoiseEnergy
        )


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_four_rx_rkhs_cuda_graph_uses_new_samples() -> None:
    """Four-Rx has only 460 projection boxes and must not use 620 padded positions."""
    from aerial_lls.runtime.channel_graph_cache import channel_graph_cache_scope
    from aerial_lls.srs.cuphy_receiver import (
        _parameters,
        computeSrsDescriptors,
        init_srs_rx_dataBase,
    )
    from aerial_lls.srs.rkhs import estimate_rkhs_srs

    device = torch.device("cuda:0")
    config = _small_config(1, (0,))
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, 4)
    template, _ = init_srs_rx_dataBase(1, parameters, cell, device, torch.complex64)
    users, _, _, _, _, blocks, _ = computeSrsDescriptors(
        1, parameters, cell, table, template
    )

    def estimate(samples: torch.Tensor) -> torch.Tensor:
        database, _ = init_srs_rx_dataBase(1, parameters, cell, device, torch.complex64)
        estimate_rkhs_srs(samples, users[0], blocks[0], database[0], table)
        return database[0].Hest

    generator = torch.Generator(device=device).manual_seed(8559)
    first = torch.randn(
        (3276, 1, 4), dtype=torch.complex64, device=device, generator=generator
    )
    second = torch.randn(
        first.shape, dtype=first.dtype, device=device, generator=generator
    )
    with channel_graph_cache_scope():
        expected_first, expected_second = (
            estimate(first).clone(),
            estimate(second).clone(),
        )
        capture_input = first.clone()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            estimate(capture_input)
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = estimate(capture_input)
        graph.replay()
        torch.testing.assert_close(actual, expected_first, atol=1e-5, rtol=1e-5)
        capture_input.copy_(second)
        graph.replay()
        torch.testing.assert_close(actual, expected_second, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("antennas", [4, 8, 16, 32, 128, 256])
@pytest.mark.parametrize("seed", [17, 41, 83])
def test_spatial_basis_signs_are_stable_under_kernel_roundoff(
    antennas: int, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiny symmetric perturbations must not flip spatial bases or cross terms."""
    from aerial_lls.srs import receiver_tables

    derive = receiver_tables.derive_srs_rkhs_array_tables
    original_eigh = np.linalg.eigh
    rng = np.random.default_rng(seed)

    def perturbed_eigh(kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        perturbation = rng.standard_normal(kernel.shape) * 1e-15
        return original_eigh(kernel + (perturbation + perturbation.T) / 2)

    derive.cache_clear()
    try:
        expected = derive(antennas)
        monkeypatch.setattr(np.linalg, "eigh", perturbed_eigh)
        derive.cache_clear()
        actual = derive(antennas)
        for index in (0, 1):
            basis = actual.eigenVecTable[index]
            for column in basis.T:
                pivot = np.flatnonzero(np.abs(column) > 1e-9 * np.abs(column).max())[0]
                assert column[pivot] > 0
            np.testing.assert_allclose(
                basis, expected.eigenVecTable[index], rtol=2e-11, atol=2e-12
            )
            np.testing.assert_allclose(
                actual.corrTable[index],
                expected.corrTable[index],
                rtol=2e-11,
                atol=2e-12,
            )
    finally:
        derive.cache_clear()


def test_64_port_rkhs_tables_retain_every_authored_array() -> None:
    """Spatial sign normalization must bypass the frozen MATLAB tables."""
    from aerial_lls.srs.receiver_tables import (
        _load_rkhs_tables,
        derive_srs_rkhs_array_tables,
    )

    expected = _load_rkhs_tables()
    actual = derive_srs_rkhs_array_tables(64)
    for name in (
        "eigenVecTable",
        "eigValTable",
        "corrTable",
        "secondStageTwiddleFactorsTable",
        "secondStageFourierPermTable",
        "corrTableFp16",
        "secondStageTwiddleFactorsTableFp16",
    ):
        for left, right in zip(
            getattr(actual, name), getattr(expected, name), strict=True
        ):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("antennas", [4, 8, 16, 32, 128, 256])
def test_derived_rkhs_correlations_cover_all_spatial_subtraction_lags(
    antennas: int,
) -> None:
    """Exhaust every signed spatial lag against a direct Fourier sum."""
    from aerial_lls.common.antenna_arrays import canonical_bs_panel
    from aerial_lls.srs.receiver_tables import derive_srs_rkhs_array_tables
    from aerial_lls.srs.rkhs import _prepare_subtraction_matrices

    dimensions = canonical_bs_panel(antennas)
    tables = derive_srs_rkhs_array_tables(antennas)
    coordinates = torch.cartesian_prod(
        torch.arange(1), *(torch.arange(s) for s in dimensions)
    )
    correlations = tuple(torch.as_tensor(tables.corrTable[i]) for i in (2, 0, 1))
    prepared = _prepare_subtraction_matrices(
        coordinates, (1, *dimensions), correlations
    )
    for axis, size in enumerate(dimensions):
        assert tables.corrTable[axis].shape[-1] == size
        difference = (
            coordinates[:, axis + 1].numpy()[None, :] - np.arange(size)[:, None]
        )
        phase = np.exp(2j * np.pi * difference[..., None] * np.arange(size) / size)
        basis = tables.eigenVecTable[axis]
        expected = np.einsum("ki,kj,abk->abij", basis.conj(), basis, phase)
        np.testing.assert_allclose(
            prepared[axis + 1].numpy(), expected, rtol=1e-12, atol=1e-12
        )
