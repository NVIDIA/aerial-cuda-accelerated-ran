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

"""Focused gates for the authored SRS selector-1 RKHS cases."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from aerial_lls.regression.applications.gentv.testCompGenTV_srs import _parse
from aerial_lls.runtime.channel_graph_cache import channel_graph_cache_scope
from aerial_lls.srs.cdl_channel import project_srs_cdl_channel
from aerial_lls.srs.config import (
    LLS_SRS_INITIAL_RNG_OFFSET,
    gentv_case_ids,
    resolve_gentv_case,
)
from aerial_lls.srs.cuphy_receiver import (
    _parameters,
    computeSrsDescriptors,
    detect_srs_cuphy,
    init_srs_rx_dataBase,
)
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.rkhs import (
    RkhsSrsScratch,
    _prepare_subtraction_matrices,
    _subtract_box,
    estimate_rkhs_srs,
)
from aerial_lls.srs.workflow import _matrix_setup_end_offset


@pytest.fixture(autouse=True)
def restore_torch_threads():
    """Keep thread-count changes in these CPU-heavy tests local to each test."""
    previous = torch.get_num_threads()
    try:
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "case_id,ports,prg,snr",
    [
        (8559, 1, 2, 0),
        (8560, 2, 2, 0),
        (8561, 4, 2, 0),
        (8562, 1, 1, 0),
        (8563, 2, 1, 0),
        (8564, 4, 1, 0),
        (8565, 1, 2, -30),
        (8566, 1, 2, 30),
    ],
)
def test_rkhs_cases_remain_enabled_and_have_authored_config(
    case_id: int,
    ports: int,
    prg: int,
    snr: int,
) -> None:
    assert case_id in gentv_case_ids()
    assert case_id in gentv_case_ids(include_disabled=True)
    assert case_id in _parse(["8559-8566"])
    config = resolve_gentv_case(case_id)
    assert config.algorithm.estimator == 1
    assert config.pdus[0].antenna_ports == ports
    assert config.pdus[0].prg_size == prg
    assert config.channels[0].snr_db == snr
    projected = project_srs_cdl_channel(config.channels[0], config.carrier)
    assert projected.profile == "CDL-B"
    assert projected.fixture_rng_offset == LLS_SRS_INITIAL_RNG_OFFSET
    assert projected.natural_ray_coupling
    assert projected.ue_array_size == (1, 2, 2)
    assert projected.gnb_array_size == (4, 8, 2)


def test_rkhs_estimate_is_finite_and_leaves_matlab_l2_buffer_empty() -> None:
    torch.manual_seed(8559)
    torch.set_num_threads(1)
    config = resolve_gentv_case(8559)
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, config.carrier.gnb_antennas)
    database, _ = init_srs_rx_dataBase(
        config.ue_count,
        parameters,
        cell,
        torch.device("cpu"),
        torch.complex128,
    )
    users, _groups, _count, _blocks, _rkhs_count, rkhs_blocks, database = (
        computeSrsDescriptors(config.ue_count, parameters, cell, table, database)
    )
    samples = torch.randn((config.carrier.subcarriers, 1, 64), dtype=torch.complex128)
    estimate_rkhs_srs(samples, users[0], rkhs_blocks[0], database[0], table)
    assert torch.isfinite(database[0].Hest).all()
    assert torch.isfinite(database[0].HestToL2Inner).all()
    assert torch.count_nonzero(database[0].Hest[:136, ::2, 0]) > 0
    assert torch.count_nonzero(database[0].HestToL2Inner) == 0


@pytest.mark.parametrize(
    "device_name",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.gpu),
    ],
)
def test_rkhs_eager_scratch_reuses_buffers_without_stale_blocks(
    device_name: str,
) -> None:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device(device_name)
    torch.manual_seed(8559)
    torch.set_num_threads(1)
    config = resolve_gentv_case(8559)
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, config.carrier.gnb_antennas)
    database, _ = init_srs_rx_dataBase(
        config.ue_count,
        parameters,
        cell,
        device,
        torch.complex128,
    )
    users, _groups, _count, _blocks, _rkhs_count, blocks, database = (
        computeSrsDescriptors(config.ue_count, parameters, cell, table, database)
    )
    shape = (3, 3, 3, 4, 8, 1024)
    scratch = RkhsSrsScratch(
        rx=torch.empty((816, 4, 8), dtype=torch.complex64, device=device),
        rx_cast=torch.empty((816, 4, 8), dtype=torch.complex128, device=device),
        impulse=torch.empty(shape, dtype=torch.complex128, device=device),
        reconstructed=torch.empty(shape, dtype=torch.complex128, device=device),
    )
    pointers = tuple(
        tensor.data_ptr()
        for tensor in (
            scratch.rx,
            scratch.rx_cast,
            scratch.impulse,
            scratch.reconstructed,
        )
    )
    for samples in (
        torch.randn(
            (config.carrier.subcarriers, 1, 64), dtype=torch.complex128, device=device
        ),
        torch.zeros(
            (config.carrier.subcarriers, 1, 64), dtype=torch.complex128, device=device
        ),
    ):
        expected = deepcopy(database[0])
        actual = deepcopy(database[0])
        estimate_rkhs_srs(samples, users[0], blocks[0], expected, table)
        estimate_rkhs_srs(samples, users[0], blocks[0], actual, table, scratch=scratch)
        torch.testing.assert_close(actual.Hest, expected.Hest)
        torch.testing.assert_close(
            actual.widebandNoiseEnergy, expected.widebandNoiseEnergy
        )
        torch.testing.assert_close(
            actual.widebandSignalEnergy, expected.widebandSignalEnergy
        )
        assert pointers == tuple(
            tensor.data_ptr()
            for tensor in (
                scratch.rx,
                scratch.rx_cast,
                scratch.impulse,
                scratch.reconstructed,
            )
        )


def test_prepared_subtraction_matches_direct_correlations() -> None:
    generator = torch.Generator().manual_seed(8559)
    coordinate_shape = (4, 3, 3)
    coordinates = torch.tensor([[0, 0, 0], [1, 2, 1], [3, 1, 2]], dtype=torch.long)
    projections = torch.randn((3, 3, 3, 3), dtype=torch.complex64, generator=generator)
    correction = torch.randn((3, 3, 3), dtype=torch.complex64, generator=generator)
    correlations = tuple(
        torch.randn((3, 3, axis_size), dtype=torch.complex64, generator=generator)
        for axis_size in coordinate_shape
    )
    prepared = _prepare_subtraction_matrices(
        coordinates, coordinate_shape, correlations
    )
    for chosen in coordinates:
        direct = _subtract_box(
            projections, correction, coordinates, chosen, correlations
        )
        cached = _subtract_box(
            projections,
            correction,
            coordinates,
            chosen,
            correlations,
            prepared,
        )
        torch.testing.assert_close(cached, direct, rtol=0, atol=0)


def test_rkhs_rejects_incompatible_receive_geometry() -> None:
    config = resolve_gentv_case(8559)
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, config.carrier.gnb_antennas)
    database, _ = init_srs_rx_dataBase(config.ue_count, parameters, cell)
    users, _groups, _count, _blocks, _rkhs_count, rkhs_blocks, database = (
        computeSrsDescriptors(config.ue_count, parameters, cell, table, database)
    )
    with pytest.raises(ValueError, match="canonical"):
        estimate_rkhs_srs(
            torch.zeros((3276, 1, 12), dtype=torch.complex128),
            users[0],
            rkhs_blocks[0],
            database[0],
            table,
        )


def test_rkhs_rejects_multiple_frequency_hops() -> None:
    config = resolve_gentv_case(8559)
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, config.carrier.gnb_antennas)
    database, _ = init_srs_rx_dataBase(config.ue_count, parameters, cell)
    users, _groups, _count, _blocks, _rkhs_count, rkhs_blocks, database = (
        computeSrsDescriptors(config.ue_count, parameters, cell, table, database)
    )
    descriptor = deepcopy(users[0])
    descriptor.nUniqueHops = 2
    with pytest.raises(ValueError, match="only one frequency hop"):
        estimate_rkhs_srs(
            torch.zeros((3276, 1, 64), dtype=torch.complex128),
            descriptor,
            rkhs_blocks[0],
            database[0],
            table,
        )


def test_srs_matrix_offset_counts_later_cdl_link() -> None:
    config = resolve_gentv_case(8559)
    from dataclasses import replace

    from aerial_lls.channel.cdl_parameters import CDL_PARAM

    two_ues = replace(
        config,
        pdus=(config.pdus[0], replace(config.pdus[0], ue_index=1)),
        channels=(config.channels[0], config.channels[0]),
        scheduled_ue_count=2,
    )
    first_awgn = 2 * config.carrier.ue_antennas * config.carrier.gnb_antennas
    cdl_draws = 2 * len(CDL_PARAM["DPA_B"]) * 20 * 4 * 2
    offset = _matrix_setup_end_offset(two_ues, (None, object()))
    assert (
        offset
        == config.execution_compatibility.initial_matrix_rng_offset
        + first_awgn
        + cdl_draws
    )
    assert _matrix_setup_end_offset(two_ues, (None, None)) == (
        config.execution_compatibility.initial_matrix_rng_offset + 2 * first_awgn
    )
    assert _matrix_setup_end_offset(two_ues, (object(), object())) == (
        config.execution_compatibility.initial_matrix_rng_offset + 2 * cdl_draws
    )


def test_rkhs_cyclic_shift_metric_is_defined() -> None:
    config = resolve_gentv_case(8559)
    received = torch.zeros(
        (config.carrier.subcarriers, 14, config.carrier.gnb_antennas),
        dtype=torch.complex64,
    )
    outputs, *_ = detect_srs_cuphy(received, config, derive_srs_receiver_tables())
    assert torch.isfinite(outputs[0].widebandCsCorrRatioDb)
    assert outputs[0].widebandCsCorrRatioDb == 0


def test_rkhs_follows_nonzero_srs_start_prb() -> None:
    """Moving an SRS waveform by one PRB must not change its estimate."""

    torch.manual_seed(7736)
    torch.set_num_threads(1)
    config = resolve_gentv_case(8559)
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, config.carrier.gnb_antennas)
    database, _ = init_srs_rx_dataBase(
        config.ue_count,
        parameters,
        cell,
        torch.device("cpu"),
        torch.complex128,
    )
    users, _groups, _count, _blocks, _rkhs_count, rkhs_blocks, database = (
        computeSrsDescriptors(config.ue_count, parameters, cell, table, database)
    )
    samples = torch.randn((3276, 1, 64), dtype=torch.complex128)
    shifted_samples = torch.zeros_like(samples)
    shifted_samples[12:] = samples[:-12]
    shifted_descriptor = deepcopy(users[0])
    shifted_descriptor.hopStartPrbs[0] = 1
    base_output = deepcopy(database[0])
    shifted_output = deepcopy(database[0])

    estimate_rkhs_srs(
        samples,
        users[0],
        rkhs_blocks[0],
        base_output,
        table,
    )
    estimate_rkhs_srs(
        shifted_samples,
        shifted_descriptor,
        rkhs_blocks[0],
        shifted_output,
        table,
    )

    torch.testing.assert_close(shifted_output.Hest, base_output.Hest)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_rkhs_cuda_graph_replay_matches_eager_for_changed_samples() -> None:
    """The captured pursuit must use replay inputs, not warm-up decisions."""

    torch.manual_seed(8559)
    config = resolve_gentv_case(8559)
    table = derive_srs_receiver_tables()
    parameters, cell = _parameters(config, config.carrier.gnb_antennas)
    device = torch.device("cuda:0")
    template, _ = init_srs_rx_dataBase(
        config.ue_count,
        parameters,
        cell,
        device,
        torch.complex64,
    )
    users, _groups, _count, _blocks, _rkhs_count, rkhs_blocks, _database = (
        computeSrsDescriptors(config.ue_count, parameters, cell, table, template)
    )

    def estimate(samples: torch.Tensor) -> torch.Tensor:
        database, _ = init_srs_rx_dataBase(
            config.ue_count,
            parameters,
            cell,
            device,
            torch.complex64,
        )
        estimate_rkhs_srs(
            samples,
            users[0],
            rkhs_blocks[0],
            database[0],
            table,
        )
        return database[0].Hest

    first = torch.randn(
        (config.carrier.subcarriers, 1, 64),
        dtype=torch.complex64,
        device=device,
    )
    second = torch.randn_like(first) * 1.5
    with channel_graph_cache_scope():
        expected_first = estimate(first).clone()
        expected_second = estimate(second).clone()
        capture_input = first.clone()
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(capture_stream):
            estimate(capture_input)  # Stage host-owned receiver tables.
        torch.cuda.current_stream(device).wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            captured = estimate(capture_input)
        graph.replay()
        torch.testing.assert_close(captured, expected_first, rtol=1e-5, atol=1e-5)
        capture_input.copy_(second)
        graph.replay()
        torch.testing.assert_close(captured, expected_second, rtol=1e-5, atol=1e-5)
