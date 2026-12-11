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

"""Synthetic reference parity and CUDA graph capture for SRS DFT estimation."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from aerial_lls.srs.config import resolve_gentv_case
from aerial_lls.srs.cuphy_receiver import (
    _parameters,
    computeSrsDescriptors,
    detect_srs_cuphy,
    init_srs_rx_dataBase,
)
from aerial_lls.srs.dft import estimate_dft_srs_group, prepare_dft_srs_group
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.transmitter import transmit_srs
from tests._paths import TEST_ROOT


def _reference_input(dtype: torch.dtype, device: str) -> tuple[object, torch.Tensor]:
    config = resolve_gentv_case(8559)
    config = replace(config, algorithm=replace(config.algorithm, estimator=2))
    rng = np.random.default_rng(5101)
    shape = (config.carrier.subcarriers, 1, 64)
    samples = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 0.1
    grid = torch.zeros(
        (config.carrier.subcarriers, 14, 64),
        dtype=dtype,
        device=device,
    )
    grid[:, config.pdus[0].start_symbol, :] = torch.as_tensor(
        samples[:, 0, :],
        dtype=dtype,
        device=device,
    )
    return config, grid


def test_srs_dft_matches_synthetic_reference() -> None:
    config, received = _reference_input(torch.complex64, "cpu")
    outputs, *_ = detect_srs_cuphy(
        received,
        config,
        derive_srs_receiver_tables(),
    )
    path = TEST_ROOT / "fixtures/srs_dft_reference.npz"
    with np.load(path) as fixture:
        reference = fixture["hest"]
        expected = torch.from_numpy(
            np.stack((reference[:, :32], reference[:, 32:]), axis=2).reshape(
                reference.shape[0], 64, reference.shape[2]
            )
        )
    torch.testing.assert_close(outputs[0].Hest, expected, atol=3e-6, rtol=3e-5)
    assert torch.isfinite(outputs[0].widebandSnr)
    assert torch.count_nonzero(outputs[0].Hest) > 0


def test_srs_dft_matches_two_user_reference() -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case

    config = pusch_performance_case(7720).config(srs_channel_estimator=2).srs
    rng = np.random.default_rng(5101)
    symbols = config.carrier.subcarriers
    _, cell = _parameters(config, 64)
    received = torch.zeros((symbols, 14, 64), dtype=torch.complex64)
    count = cell.srsEndSym - cell.srsStartSym + 1
    samples = (
        rng.standard_normal((symbols, count, 64))
        + 1j * rng.standard_normal((symbols, count, 64))
    ) * 0.1
    received[:, cell.srsStartSym : cell.srsEndSym + 1] = torch.as_tensor(
        samples,
        dtype=torch.complex64,
    )
    outputs, *_ = detect_srs_cuphy(
        received,
        config,
        derive_srs_receiver_tables(),
    )
    path = TEST_ROOT / "fixtures/srs_dft_two_ue_reference.npz"
    with np.load(path) as fixture:
        for index, output in enumerate(outputs):
            reference = fixture[f"arr_{index}"]
            expected = torch.from_numpy(
                np.stack((reference[:, :32], reference[:, 32:]), axis=2).reshape(
                    reference.shape
                )
            ).to(output.Hest.dtype)
            torch.testing.assert_close(
                output.Hest,
                expected,
                atol=3e-6,
                rtol=3e-5,
            )


def test_srs_dft_recovers_two_user_transmitted_srs() -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case

    config = pusch_performance_case(7720).config(srs_channel_estimator=2).srs
    received = torch.zeros(
        (config.carrier.subcarriers, 14, 64),
        dtype=torch.complex64,
    )
    for pdu in config.pdus[: config.ue_count]:
        transmitted = transmit_srs(
            pdu,
            config.carrier,
            slot_index=config.slot_index,
            device="cpu",
            dtype=torch.complex64,
        )
        received += transmitted.grid[:, :, 0, None]

    outputs, *_ = detect_srs_cuphy(
        received,
        config,
        derive_srs_receiver_tables(),
    )
    for output in outputs:
        estimate = output.Hest[: output.nPrbGrps, :, 0]
        assert torch.sqrt(torch.mean(torch.abs(estimate - 1).square())) < 0.05


@pytest.mark.gpu
def test_srs_dft_cuda_graph_replays() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config, received = _reference_input(torch.complex64, "cuda")
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, 64)
    database, _ = init_srs_rx_dataBase(
        config.ue_count,
        parameters,
        cell,
        torch.device("cuda"),
        torch.complex64,
    )
    users, groups, *_ = computeSrsDescriptors(
        config.ue_count,
        parameters,
        cell,
        table,
        database,
    )
    sliced = received[:, cell.srsStartSym : cell.srsEndSym + 1]
    plan = prepare_dft_srs_group(users, groups[0], table, sliced)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            expected, _, _ = estimate_dft_srs_group(sliced, plan, 0)
    torch.cuda.current_stream().wait_stream(warmup)
    expected = expected.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual, _, _ = estimate_dft_srs_group(sliced, plan, 0)
    graph.replay()
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
