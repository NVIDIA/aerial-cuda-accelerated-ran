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

from copy import deepcopy
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aerial_lls.runtime.cuda_graph import CudaGraphRunner
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.srs import detect_srs, resolve_gentv_case, transmit_srs
from aerial_lls.srs.cuphy_receiver import (
    _parameters,
    _prime_reference_phase_torch,
    _reference_conjugate,
    _reference_conjugate_torch,
    detect_srs_cuphy,
    detect_srs_cuphy_reference,
)
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables


def test_mmse_physical_phase_diagnostic_recovers_delay_ramp() -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = resolve_gentv_case(8559)
        config = replace(config, algorithm=replace(config.algorithm, estimator=0))
        transmitted = transmit_srs(
            config.pdus[0],
            config.carrier,
            slot_index=config.slot_index,
            device="cpu",
            dtype=torch.complex64,
        )
        subcarriers = torch.arange(config.carrier.subcarriers)
        channel = torch.exp(-0.013j * subcarriers)
        received = transmitted.grid[:, :, [0]].expand(-1, -1, 64).clone()
        received *= channel[:, None, None]
        tables = derive_srs_receiver_tables()
        baseline = detect_srs_cuphy(received, config, tables)[0][0]
        diagnostic_config = replace(
            config,
            algorithm=replace(config.algorithm, report_physical_phase=True),
        )
        diagnostic = detect_srs_cuphy(received, diagnostic_config, tables)[0][0]

        assert not hasattr(baseline, "HestPhysical")
        torch.testing.assert_close(diagnostic.Hest, baseline.Hest, rtol=0, atol=0)
        truth = channel[12 : 12 + 272 * 12].reshape(136, 24).mean(dim=1)
        physical = diagnostic.HestPhysical[:136, 0, 0]
        normal = diagnostic.Hest[:136, 0, 0]
        physical_nmse = torch.sum(abs(physical - truth) ** 2) / torch.sum(
            abs(truth) ** 2
        )
        normal_nmse = torch.sum(abs(normal - truth) ** 2) / torch.sum(abs(truth) ** 2)
        assert physical_nmse < 0.04
        assert physical_nmse < normal_nmse / 5
        reference = detect_srs_cuphy_reference(
            received.numpy(),
            diagnostic_config,
            tables,
        )[0]
        np.testing.assert_allclose(
            reference.HestPhysical[:136, 0, 0],
            physical.numpy(),
            rtol=1e-2,
            atol=1e-2,
        )
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("estimator", [1, 2])
def test_srs_prg_average_diagnostic_preserves_beamforming_estimate(
    estimator: int,
) -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = resolve_gentv_case(8559)
        config = replace(
            config, algorithm=replace(config.algorithm, estimator=estimator)
        )
        transmitted = transmit_srs(
            config.pdus[0],
            config.carrier,
            slot_index=config.slot_index,
            device="cpu",
            dtype=torch.complex64,
        )
        subcarriers = torch.arange(config.carrier.subcarriers)
        channel = torch.exp(-0.013j * subcarriers)
        received = transmitted.grid[:, :, [0]].expand(-1, -1, 64).clone()
        received *= channel[:, None, None]
        tables = derive_srs_receiver_tables()
        baseline = detect_srs_cuphy(received, config, tables)[0][0]
        diagnostic_config = replace(
            config,
            algorithm=replace(config.algorithm, report_physical_phase=True),
        )
        diagnostic = detect_srs_cuphy(received, diagnostic_config, tables)[0][0]

        assert not hasattr(baseline, "HestPhysical")
        torch.testing.assert_close(diagnostic.Hest, baseline.Hest, rtol=0, atol=0)
        physical = diagnostic.HestPhysical[:136, 0, 0]
        assert torch.isfinite(physical).all()
        assert torch.count_nonzero(physical) > 0
        assert not torch.allclose(physical, diagnostic.Hest[:136, 0, 0])
        pdu = config.pdus[0]
        prg = int(diagnostic.prgSize)
        prbs = int(diagnostic.nPrbsPerHop)
        start = 12 * int(diagnostic.hopStartPrbs[0])
        truth = (
            channel[start : start + 12 * prbs]
            .reshape(prbs // prg, prg, 12)[:, :, pdu.comb_offset :: pdu.comb_size]
            .reshape(prbs // prg, prg * (12 // pdu.comb_size))
            .mean(dim=1)
        )
        physical_nmse = torch.sum(abs(physical - truth) ** 2) / torch.sum(
            abs(truth) ** 2
        )
        assert physical_nmse < 0.04
    finally:
        torch.set_num_threads(previous_threads)


def test_rkhs_shifted_srs_places_physical_estimate_at_prg_one() -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = resolve_gentv_case(8562)
        config = replace(
            config,
            pdus=(replace(config.pdus[0], frequency_shift=1),),
            algorithm=replace(
                config.algorithm, estimator=1, report_physical_phase=True
            ),
        )
        transmitted = transmit_srs(
            config.pdus[0],
            config.carrier,
            slot_index=config.slot_index,
            device="cpu",
            dtype=torch.complex64,
        )
        received = transmitted.grid[:, :, [0]].expand(-1, -1, 64).clone()
        diagnostic = detect_srs_cuphy(received, config, derive_srs_receiver_tables())[
            0
        ][0]
        assert diagnostic.startValidPrg == 1
        assert torch.count_nonzero(diagnostic.HestPhysical[:1]) == 0
        assert torch.count_nonzero(diagnostic.HestPhysical[1:273]) > 0
        assert torch.count_nonzero(diagnostic.Hest[:1]) == 0
        assert torch.count_nonzero(diagnostic.Hest[1:273]) > 0
    finally:
        torch.set_num_threads(previous_threads)


def _srs_detector_inputs(case_id, device):
    config = resolve_gentv_case(case_id)
    reference = transmit_srs(
        config.pdus[0],
        config.carrier,
        slot_index=config.slot_index,
        device=device,
        dtype=torch.complex128,
    )
    signal = reference.grid.sum(dim=2, keepdim=True).repeat(
        1, 1, config.carrier.gnb_srs_antennas
    )
    return config.carrier, reference, signal


def _assert_srs_detection(actual, expected):
    assert type(actual.resource_blocks_per_estimate) is int
    assert actual.detected == expected.detected
    for field in fields(expected):
        value, wanted = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(wanted, torch.Tensor):
            torch.testing.assert_close(value, wanted, rtol=0, atol=0, equal_nan=True)
        else:
            assert value == wanted


@pytest.mark.parametrize("case_id,geometry", [(8001, 2), (8035, 4)])
@pytest.mark.parametrize("backend", ["original", "prepared", "graph", "auto"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_srs_zero_metadata_retains_matlab_sentinel(case_id, geometry, backend, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    carrier, reference, signal = _srs_detector_inputs(case_id, device)
    with RuntimeConfig.create(
        device=device, fidelity="exact", precision="fp64", backend=backend
    ).activated():
        zero = detect_srs(torch.zeros_like(signal), reference, carrier)
        ordinary = detect_srs(signal, reference, carrier)
    assert type(zero.resource_blocks_per_estimate) is int
    assert zero.resource_blocks_per_estimate == 0
    assert not zero.detected
    assert ordinary.resource_blocks_per_estimate == geometry
    assert ordinary.detected


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("case_id", [8001, 8035])
@pytest.mark.parametrize("backend", ["graph", "auto"])
@pytest.mark.parametrize("stable_inputs", [False, True])
def test_srs_graph_metadata_tracks_alternating_inputs(case_id, backend, stable_inputs):
    carrier, reference, signal = _srs_detector_inputs(case_id, "cuda")
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(caller):
        inputs = torch.zeros_like(signal)
        runner = CudaGraphRunner(
            lambda values: {"detections": (detect_srs(values, reference, carrier),)},
            stream=caller,
            warmup=0,
            stable_inputs=stable_inputs,
        )
        try:
            for amplitude in (0, 1, 0, 2, 0):
                inputs.copy_(signal * amplitude)
                with RuntimeConfig.create(
                    device="cuda",
                    fidelity="exact",
                    precision="fp64",
                    backend="original",
                ).activated():
                    expected = detect_srs(inputs, reference, carrier)
                with RuntimeConfig.create(
                    device="cuda", fidelity="exact", precision="fp64", backend=backend
                ).activated():
                    actual = runner(inputs)["detections"][0]
                _assert_srs_detection(actual, expected)
            assert runner.telemetry.snapshot().counters["graph_capture_count"] == 1
        finally:
            caller.synchronize()
            runner.reset()


def test_receiver_parameters_follow_the_actual_srs_grid_width() -> None:
    pdu = SimpleNamespace(
        antenna_ports=1,
        symbols=1,
        repetitions=1,
        comb_size=4,
        start_symbol=13,
        sequence_id=3,
        configuration_index=63,
        bandwidth_index=0,
        comb_offset=1,
        cyclic_shift=3,
        frequency_position=2,
        frequency_shift=1,
        frequency_hopping=3,
        resource_type=0,
        periodicity=1,
        offset=0,
        group_or_sequence_hopping=1,
        prg_size=2,
        rnti=0,
    )
    config = SimpleNamespace(
        carrier=SimpleNamespace(
            numerology=1,
            slots_per_frame=20,
            sfn_start=0,
            grid_resource_blocks=273,
            gnb_srs_antennas=4,
        ),
        slot_index=0,
        pdus=(pdu,),
        ue_count=1,
    )

    _pdus, cell = _parameters(config, received_antennas=64)

    assert cell.nRxAntSrs == 64


def test_prime_length_reference_preserves_fp64_phase() -> None:
    descriptor = SimpleNamespace(
        lowPaprTableIdx=255,
        lowPaprPrime=811,
        q=np.asarray([26.0]),
        alphaCommon=0,
    )
    z_indices = np.arange(24, dtype=np.int64) + 252
    sc_indices = np.arange(24, dtype=np.int64)
    phase = _prime_reference_phase_torch(
        desc=descriptor,
        symbol=0,
        z_index=torch.from_numpy(z_indices),
        sc_index=torch.from_numpy(sc_indices),
        device=torch.device("cpu"),
        real_dtype=torch.float64,
    )
    expected_phase = (
        -np.pi
        * descriptor.q[0]
        * (z_indices % descriptor.lowPaprPrime)
        * ((z_indices % descriptor.lowPaprPrime) + 1)
        / descriptor.lowPaprPrime
    )
    assert phase.dtype == torch.float64
    np.testing.assert_allclose(phase.numpy(), expected_phase, rtol=0, atol=1e-13)

    reference = _reference_conjugate_torch(
        desc=descriptor,
        symbol=0,
        z_index=torch.from_numpy(z_indices),
        sc_index=torch.from_numpy(sc_indices),
        table=SimpleNamespace(),
        device=torch.device("cpu"),
        real_dtype=torch.float64,
    )
    expected = _reference_conjugate(
        desc=descriptor,
        symbol=0,
        z_index=z_indices,
        sc_index=sc_indices,
        table=SimpleNamespace(),
    )
    assert reference.dtype == torch.complex128
    np.testing.assert_allclose(reference.numpy(), expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("q", (78, 785))
def test_prime_length_fp32_reference_matches_transmitted_root(q: int) -> None:
    descriptor = SimpleNamespace(
        lowPaprTableIdx=255,
        lowPaprPrime=811,
        q=np.asarray([q]),
        alphaCommon=0,
    )
    indices = torch.arange(811, dtype=torch.long)
    reference = _reference_conjugate_torch(
        desc=descriptor,
        symbol=0,
        z_index=indices,
        sc_index=indices,
        table=SimpleNamespace(),
        device=torch.device("cpu"),
        real_dtype=torch.float32,
    )
    m = np.arange(811, dtype=np.float64)
    transmitted = np.exp(-1j * np.pi * q * m * (m + 1) / 811)
    assert reference.dtype == torch.complex64
    np.testing.assert_allclose(
        reference.numpy(), np.conj(transmitted), rtol=0, atol=1e-6
    )


def test_dft_and_rkhs_have_no_common_rotation_for_high_srs_root() -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = pusch_performance_case(7720).config(srs_channel_estimator=2).srs
        received = torch.zeros(
            (config.carrier.subcarriers, 14, 64), dtype=torch.complex64
        )
        for pdu in config.pdus[: config.ue_count]:
            transmitted = transmit_srs(
                pdu,
                config.carrier,
                slot_index=config.slot_index,
                device="cpu",
                dtype=torch.complex64,
            )
            received += transmitted.grid[:, :, [0]].expand(-1, -1, 64)
        table = derive_srs_receiver_tables()
        for estimator in (1, 2):
            selected = replace(
                config, algorithm=replace(config.algorithm, estimator=estimator)
            )
            outputs, *_ = detect_srs_cuphy(received, selected, table)
            for output in outputs:
                estimate = output.Hest[: output.nPrbGrps, :, 0]
                assert abs(torch.angle(estimate.mean()).item()) < 0.002
    finally:
        torch.set_num_threads(previous_threads)


def test_mode7_compatibility_retains_lls_default_dtype_phase() -> None:
    descriptor = SimpleNamespace(
        lowPaprPrime=811,
        q=np.asarray([26]),
        alphaCommon=0,
    )
    z_indices = torch.arange(24, dtype=torch.int64) + 252
    sc_indices = torch.arange(24, dtype=torch.int64)

    phase = _prime_reference_phase_torch(
        desc=descriptor,
        symbol=0,
        z_index=z_indices,
        sc_index=sc_indices,
        device=torch.device("cpu"),
        real_dtype=torch.float64,
        legacy=True,
    )

    assert phase.dtype == torch.float32


@pytest.mark.parametrize("case_id", (8559, 7720))
@pytest.mark.parametrize("gapped", (False, True))
@pytest.mark.parametrize("antenna_start", (0, 32))
def test_srs_batch_placement_and_measurements_match_individual_blocks(
    case_id,
    gapped,
    antenna_start,
) -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case
    from aerial_lls.srs.config import resolve_gentv_case
    from aerial_lls.srs.cuphy_receiver import (
        SrsReceiverPolicy,
        _srs_compute_block_torch,
        _srs_compute_blocks_torch,
        computeSrsDescriptors,
        init_srs_rx_dataBase,
    )
    from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables

    config = (
        pusch_performance_case(case_id).config().srs
        if case_id == 7720
        else resolve_gentv_case(case_id)
    )
    parameters, cell = _parameters(config, 64)
    table = derive_srs_receiver_tables()
    database, _ = init_srs_rx_dataBase(
        config.ue_count,
        parameters,
        cell,
        torch.device("cpu"),
        torch.complex128,
    )
    users, groups, _count, blocks, *_ = computeSrsDescriptors(
        config.ue_count,
        parameters,
        cell,
        table,
        database,
    )
    expected = deepcopy(database)
    eligible = [
        block for block in blocks if block.ueGroupIdx == 0 and block.blockStartAnt == 0
    ]
    selected = eligible[:6:2] if gapped else eligible[:3]
    assert len(selected) == 3
    selected = deepcopy(selected)
    for block in selected:
        block.blockStartAnt = antenna_start
        block.nRxAnts = 32
    generator = torch.Generator().manual_seed(6198)
    samples = torch.randn(
        config.carrier.subcarriers,
        cell.srsEndSym - cell.srsStartSym + 1,
        64,
        dtype=torch.complex128,
        generator=generator,
    )
    policy = SrsReceiverPolicy(
        normalization=config.algorithm.normalization,
        constant_scaler=config.algorithm.constant_scaler,
    )
    _srs_compute_blocks_torch(selected, users, groups, database, samples, table, policy)
    for block in selected:
        _srs_compute_block_torch(block, users, groups, expected, samples, table, policy)
    for actual, reference in zip(database, expected, strict=True):
        for field in ("Hest", "HestToL2Inner"):
            torch.testing.assert_close(
                getattr(actual, field),
                getattr(reference, field),
                rtol=0,
                atol=0,
            )
        # Scalar and batched kernels use different floating point reduction
        # paths; compare measured energies within their rounding precision.
        for field in (
            "rbSnrs",
            "widebandNoiseEnergy",
            "widebandSignalEnergy",
            "widebandScCorr",
            "widebandCsCorrUse",
            "widebandCsCorrNotUse",
        ):
            torch.testing.assert_close(
                getattr(actual, field),
                getattr(reference, field),
                rtol=1e-6,
                atol=1e-9,
            )
