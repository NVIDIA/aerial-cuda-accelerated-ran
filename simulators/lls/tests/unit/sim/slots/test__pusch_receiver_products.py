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

"""Borrowed receiver products retain real producer storage and snapshots."""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
from dataclasses import replace

import numpy as np
import pytest
import torch

from aerial_lls.common.table_loader import loadTable
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pusch.pusch_ChEst_LS_delayEst_MMSE import derive_chest_mmse_coeff
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.artifact_request import capture_artifact_requests
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.sim.slots._pusch_receiver_products import (
    _PuschChannelProducts,
    _PuschEqualizerOptions,
    _PuschEqualizerTraces,
    _PuschGridLayout,
    _PuschNoiseProducts,
    _PuschSynchronizationProducts,
)

receiver = importlib.import_module("aerial_lls.sim.slots.pdsch_pusch_receiver")


def _receiver_stage_inputs(backend, start_prb=1):
    """Run real DMRS, LS/MMSE and noise/snapshot producers on a small grid."""
    tensor = backend == "torch"
    table = loadTable()
    table.update(derive_chest_mmse_coeff(0, 0.0))
    table.SimCtrl = struct(alg=struct(tdi1_alg="linInterp"), subslot_proc_option=0)
    parameters = struct(
        Nf=48,
        Nt=14,
        nPrb=1,
        startPrb=start_prb,
        nl=1,
        portIdx=[1],
        n_scid=0,
        slotNumber=0,
        N_dmrs_id=1,
        symIdx_dmrs=[3, 10],
        Nt_dmrs=1,
        symIdx_data=[4, 5, 6, 7, 8, 9, 11, 12],
        maxLength=1,
        AdditionalPosition=1,
        delta_f=15000,
        numDmrsCdmGrpsNoData=2,
        enableTfPrcd=0,
        N_slot_frame=10,
        N_symb_slot=14,
        puschIdentity=1,
        groupOrSequenceHopping=0,
        energy=1,
        enableCfoCorrection=0,
        enableToCorrection=1,
        subslot_proc_option=0,
    )
    generator = np.random.default_rng(37)
    received = generator.normal(size=(48, 14, 2)) + 1j * generator.normal(
        size=(48, 14, 2)
    )
    if tensor:
        received = torch.from_numpy(received)
    groups = [[3], [10]]
    dmrs = receiver._generate_pusch_detector_dmrs(
        PuschParams=parameters,
        use_torch_frontend=tensor,
        torch_device=torch.device("cpu"),
        Nf=48,
        startPrb=start_prb,
        nPrb=1,
        symIdx_dmrs=[3, 10],
        Nt=14,
    )
    estimates, delay_mean, delay_spread, debug = (
        receiver._estimate_pusch_detector_channel(
            Xtf=received,
            puschTable=table,
            carrier=struct(mu=0),
            selector=0,
            layout=_PuschGridLayout(
                subcarrier_count=48,
                prb_count=1,
                start_prb_one_based=start_prb,
                aggregate_layer_count=1,
                dmrs_symbols=parameters.symIdx_dmrs,
                dmrs_groups=groups,
            ),
            PuschParams=parameters,
            Nt=14,
            portIdx=[1],
            vec_scid=[0],
            Nt_dmrs=1,
            use_torch_frontend=tensor,
            maxLength=1,
            r_dmrs=dmrs,
            np=np,
            AdditionalPosition=1,
            PuschParamsUeg=struct(PuschParams=[parameters]),
        )
    )
    covariance, variance, variance_per_dmrs, saved = (
        receiver._estimate_pusch_detector_noise(
            Xtf=received,
            puschTable=table,
            use_torch_frontend=tensor,
            r_dmrs=dmrs,
            H_est=estimates,
            PuschParams=parameters,
            dmrsIdx=groups,
            symIdx_dmrs=[3, 10],
            nl=1,
            portIdx=[1],
            AdditionalPosition=1,
            np=np,
        )
    )
    return struct(
        backend=backend,
        received=received,
        table=table,
        parameters=parameters,
        groups=groups,
        estimates=estimates,
        saved=saved,
        delay_mean=delay_mean,
        delay_spread=delay_spread,
        debug=debug,
        covariance=covariance,
        variance=variance,
        variance_per_dmrs=variance_per_dmrs,
    )


@pytest.fixture(params=["numpy", "torch"])
def receiver_stage(request):
    with RuntimeConfig.create(
        device="cpu",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
    ).activated():
        yield _receiver_stage_inputs(request.param)


def _channel_products(stage):
    return _PuschChannelProducts(
        estimates=stage.estimates,
        saved_estimates=stage.saved,
        delay_mean_microseconds=stage.delay_mean,
        delay_spread_microseconds=stage.delay_spread,
        debug=stage.debug,
    )


def _array_digest(value):
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
    return hashlib.sha256(array.tobytes()).hexdigest()


def _equalize_stage_products(stage, tdi_mode, irc_enabled, genie=False):
    parameters = stage.parameters
    tensor = stage.backend == "torch"
    tracking_arguments = (
        stage.estimates,
        parameters,
        1,
        1,
        1,
        parameters.startPrb,
        stage.groups,
        [slice(0, 1)],
    )
    if tensor:
        cfo_hz, phase, rotation, timing, microseconds, _ = (
            receiver.estimate_cfo_to_torch(
                *tracking_arguments,
                [parameters],
                stage.variance,
            )
        )
    else:
        cfo_hz, phase, rotation, timing, microseconds, _ = receiver._estimate_cfo_to(
            H_est=stage.estimates,
            PuschParams=parameters,
            AdditionalPosition=1,
            nl=1,
            Nf=48,
            nPrb=1,
            startPrb=parameters.startPrb,
            symIdx_dmrs=parameters.symIdx_dmrs,
            dmrsIdx=stage.groups,
            noiseVar=stage.variance,
            ue_layer_slices=[slice(0, 1)],
        )
    trajectory = receiver._pusch_detector_cfo_trajectory(
        use_torch_frontend=tensor,
        cfoAngle=phase,
        np=np,
        PuschParams=parameters,
        AdditionalPosition=1,
        dmrs_last_symbols=[3, 10],
    )
    traces = _PuschEqualizerTraces(coefficients=[], residuals=[], dmrs_weights=[])
    stage.table.SimCtrl.collectDmrsEvm = 1
    stage.table.SimCtrl.alg.enable_use_genie_channel_for_equalizer = int(genie)
    genie_symbols = (
        [stage.estimates[0] * (1 + symbol * 0.01) for symbol in range(14)]
        if genie
        else None
    )
    result = receiver._equalize_pusch_detector(
        received_grid=stage.received,
        table=stage.table,
        parameters=parameters,
        layout=_PuschGridLayout(
            subcarrier_count=48,
            prb_count=1,
            start_prb_one_based=parameters.startPrb,
            aggregate_layer_count=1,
            dmrs_symbols=parameters.symIdx_dmrs,
            dmrs_groups=stage.groups,
        ),
        options=_PuschEqualizerOptions(
            tdi_mode=tdi_mode,
            additional_dmrs_position=1,
            irc_enabled=irc_enabled,
            torch_frontend=tensor,
            subslot_option=0,
        ),
        channel=_channel_products(stage),
        noise=_PuschNoiseProducts(
            covariance=stage.covariance,
            variance=stage.variance,
            variance_per_dmrs=stage.variance_per_dmrs,
        ),
        synchronization=_PuschSynchronizationProducts(
            cfo_hz=cfo_hz,
            cfo_phase=phase,
            cfo_rotation=rotation,
            timing=timing,
            timing_microseconds=microseconds,
            symbol_cfo_trajectory=trajectory,
        ),
        traces=traces,
        genie_symbols=genie_symbols,
        numpy_module=np,
    )
    return result, traces


def test_product_construction_borrows_tensor_and_array_storage(receiver_stage):
    stage = receiver_stage
    channel = _channel_products(stage)
    noise = _PuschNoiseProducts(
        covariance=stage.covariance,
        variance=stage.variance,
        variance_per_dmrs=stage.variance_per_dmrs,
    )
    assert channel.estimates is stage.estimates
    assert channel.saved_estimates is stage.saved
    assert noise.covariance is stage.covariance
    if stage.backend == "torch":
        assert noise.variance.data_ptr() == stage.variance.data_ptr()
        noise.variance.add_(3)
    else:
        assert np.shares_memory(noise.variance, stage.variance)
        noise.variance[:] += 3
    assert float(stage.variance[0, 0]) >= 3


def test_saved_estimates_remain_independent_of_live_corrections(receiver_stage):
    stage = receiver_stage
    channel = _channel_products(stage)
    saved_before = [_array_digest(value) for value in channel.saved_estimates]
    live_before = [_array_digest(value) for value in channel.estimates]
    timing = np.full((2, 1), 0.001)
    if stage.backend == "torch":
        timing = torch.from_numpy(timing)
        assert channel.saved_estimates[0].data_ptr() != channel.estimates[0].data_ptr()
    else:
        assert not np.shares_memory(channel.saved_estimates[0], channel.estimates[0])
    receiver._correct_pusch_detector_channel_timing(
        Xtf=stage.received,
        H_est=channel.estimates,
        toEst=timing,
        use_torch_frontend=stage.backend == "torch",
        np=np,
        AdditionalPosition=1,
        nl=1,
        PuschParams=stage.parameters,
    )
    assert [_array_digest(value) for value in channel.saved_estimates] == saved_before
    assert [_array_digest(value) for value in channel.estimates] != live_before


def test_dmrs_weight_aliases_are_retained(receiver_stage):
    stage = receiver_stage
    product, traces = _equalize_stage_products(stage, 0, True)
    assert len(product.dmrs_weights) == 2
    assert product.dmrs_weights[0] is product.dmrs_weights[1] is product.weights
    assert product.weights is traces.coefficients[0]
    assert product.residual_error is traces.residuals[0]


def _expected_equalizer(stage, channel, dmrs_position, irc_enabled):
    tensor = stage.backend == "torch"
    if irc_enabled:
        derive = (
            receiver.derive_equalizer_mmse_irc_torch
            if tensor
            else receiver.derive_equalizer_mmse_irc
        )
        return derive(
            channel,
            stage.covariance,
            1,
            48,
            dmrs_position,
            stage.parameters.startPrb,
            1,
            0,
        )
    derive = receiver.derive_equalizer_torch if tensor else receiver.derive_equalizer
    return derive(channel, stage.variance.reshape(-1, 1), 1, 48, dmrs_position, 0)


def _assert_array_close(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "tdi_mode,genie", [(0, False), (1, False), (2, False), (2, True)]
)
@pytest.mark.parametrize("irc_enabled", [False, True])
def test_equalizer_products_preserve_tdi_results_and_trace_identity(
    receiver_stage,
    tdi_mode,
    genie,
    irc_enabled,
):
    stage = receiver_stage
    result, traces = _equalize_stage_products(
        stage=stage,
        tdi_mode=tdi_mode,
        irc_enabled=irc_enabled,
        genie=genie,
    )
    data_symbols = stage.parameters.symIdx_data
    at_dmrs = [
        _expected_equalizer(
            stage=stage,
            channel=channel,
            dmrs_position=position + 1,
            irc_enabled=irc_enabled,
        )
        for position, channel in enumerate(stage.estimates)
    ]
    if tdi_mode == 0:
        expected_weights, expected_residual = at_dmrs[0]
        symbol_weights = [expected_weights] * len(data_symbols)
        assert result.weights is traces.coefficients[0]
    else:
        interpolated = []
        for symbol in data_symbols:
            alpha = (symbol - 3) / 7
            if tdi_mode == 1:
                interpolated.append((1 - alpha) * at_dmrs[0][0] + alpha * at_dmrs[1][0])
            else:
                channel = (
                    stage.estimates[0] * (1 + (symbol - 1) * 0.01)
                    if genie
                    else (1 - alpha) * stage.estimates[0] + alpha * stage.estimates[1]
                )
                interpolated.append(
                    _expected_equalizer(
                        stage=stage,
                        channel=channel,
                        dmrs_position=1,
                        irc_enabled=irc_enabled,
                    )
                )
        symbol_weights = (
            interpolated if tdi_mode == 1 else [pair[0] for pair in interpolated]
        )
        residuals = [pair[1] for pair in (at_dmrs if tdi_mode == 1 else interpolated)]
        expected_residual = (
            torch.stack(residuals, dim=-1)
            if stage.backend == "torch"
            else np.stack(residuals, axis=-1)
        )
        assert isinstance(result.weights, list)
        for actual, expected in zip(result.weights, symbol_weights, strict=True):
            _assert_array_close(actual, expected)
        if tdi_mode == 2:
            assert result.weights is traces.coefficients
            assert result.dmrs_weights is traces.dmrs_weights
    _assert_array_close(result.residual_error, expected_residual)
    expected_symbols = []
    for symbol, weights in zip(data_symbols, symbol_weights, strict=True):
        expected_symbols.append(
            [
                weights[:, :, frequency] @ stage.received[frequency, symbol - 1, :]
                for frequency in range(48)
            ]
        )
    expected_symbols = (
        torch.stack([torch.stack(values) for values in expected_symbols], dim=1)
        if stage.backend == "torch"
        else np.stack(expected_symbols, axis=1)
    )
    _assert_array_close(result.symbols, expected_symbols)
    assert len(traces.coefficients) == (
        1 if tdi_mode == 0 else 2 if tdi_mode == 1 else 8
    )
    assert len(result.dmrs_weights) == 2
    if tdi_mode == 1:
        assert result.dmrs_weights[0] is traces.coefficients[0]


@pytest.mark.parametrize("start_prb", [1, 3])
def test_layout_preserves_one_based_prb_start(receiver_stage, start_prb):
    stage = receiver_stage
    layout = _PuschGridLayout(
        subcarrier_count=48,
        prb_count=1,
        start_prb_one_based=start_prb,
        aggregate_layer_count=1,
        dmrs_symbols=stage.parameters.symIdx_dmrs,
        dmrs_groups=stage.groups,
    )
    allocated = receiver._allocated_sc_indices(
        struct(
            startPrb=layout.start_prb_one_based,
            nPrb=layout.prb_count,
        )
    )
    assert (allocated[0], allocated[-1]) == ((0, 11) if start_prb == 1 else (24, 35))
    assert layout.dmrs_groups is stage.groups


class _DetectorInputsCaptured(Exception):
    """Stop fixture preparation at the real receiver's input boundary."""


@pytest.fixture
def detector_owner_inputs(tmp_path, monkeypatch):
    from aerial_lls.artifacts.config_yaml import write_config_document
    from aerial_lls.interop.matlab.structure import to_plain
    from aerial_lls.pdsch.config_catalog import build_pdsch_system, config_row
    from aerial_lls.regression.runsim_application import runSim
    from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view

    system = build_pdsch_system(config_row(3350))
    control = system.SimCtrl
    control.N_frame = control.N_slot_run = 1
    control.timeDomainSim = control.enableUeRx = control.usePuschRxForPdsch = 1
    for flag in ("enable", "enableUE", "cuPHY", "FAPI", "genYamlCfg"):
        setattr(control.genTV, flag, 0)
    system.Chan[0].SNR = 40.0
    path = tmp_path / "receiver-input.yaml"
    write_config_document(path, to_plain(syspar_yaml_view(system)))
    captured = {}
    owner = receiver.detPusch_cuphy
    outer = receiver._det_pusch

    def capture_owner(*args, **kwargs):
        captured["owner"] = dict(
            inspect.signature(owner).bind(*args, **kwargs).arguments
        )
        raise _DetectorInputsCaptured()

    def capture_outer(*args, **kwargs):
        captured["outer"] = dict(
            inspect.signature(outer).bind(*args, **kwargs).arguments
        )
        return outer(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(receiver, "detPusch_cuphy", capture_owner)
        patch.setattr(receiver, "_det_pusch", capture_outer)
        with pytest.raises(_DetectorInputsCaptured):
            runSim(
                path,
                _policy=ExecutionPolicy(
                    device="cpu",
                    fidelity="exact",
                    precision="fp64",
                    noise_backend="threefry",
                    torch_threads=1,
                ),
            )
    return captured


def _two_user_detector_inputs(captured):
    inputs = dict(captured["owner"])
    inputs.pop("data_reference_symbols", None)
    inputs["PuschParamsUeg"] = copy.deepcopy(inputs["PuschParamsUeg"])
    inputs["puschTable"] = struct(**inputs["puschTable"])
    control = copy.deepcopy(inputs["puschTable"].SimCtrl)
    inputs["puschTable"].SimCtrl = control
    control.subslot_proc_option = 2
    control.collectDmrsEvm = control.enable_get_genie_channel_matrix = 0
    control.alg.enable_get_genie_meas = 0
    control.puschHARQ = struct(EnableAutoHARQ=1, MinTransmissions=3, MaxTransmissions=4)
    first = inputs["PuschParamsUeg"].PuschParams[0]
    assert first.AdditionalPosition == 1
    first.TdiMode, first.subslot_proc_option, first.enableIrc = 1, 2, 0
    first.enableCfoEstimation = first.enableCfoCorrection = 0
    first.enableToEstimation = first.enableToCorrection = 0
    first.nlUeg = 2
    first.foCompensationBuffer = 11 + 1j
    second = copy.deepcopy(first)
    second.portIdx = [2]
    second.n_rnti = int(first.n_rnti) + 1
    second.harqProcessID = int(first.harqProcessID) + 1
    second.idxUE = int(first.idxUE) + 1
    second.foCompensationBuffer = 23 + 2j
    inputs["PuschParamsUeg"].PuschParams = [first, second]
    inputs["harqState"] = struct()
    return inputs


def test_product_field_bindings_preserve_backend_outputs_and_state(
    detector_owner_inputs,
    monkeypatch,
):
    inputs = _two_user_detector_inputs(detector_owner_inputs)
    state = inputs["harqState"]
    backend = receiver._detPusch_cuphy_backend
    equalize = receiver._equalize_pusch_detector
    average = receiver._average_pusch_detector_subslot_covariance
    observed, backend_outputs = {}, []

    def observe_equalizer(**kwargs):
        observed["inputs"] = kwargs
        observed["equalization"] = equalize(**kwargs)
        return observed["equalization"]

    def observe_average(*args):
        observed["averaged"] = average(*args)
        return observed["averaged"]

    def observe_backend(*args, **kwargs):
        values = inspect.signature(backend).bind(*args, **kwargs).arguments
        products = observed["inputs"]
        channel, noise = products["channel"], products["noise"]
        synchronization = products["synchronization"]
        equalization = observed["equalization"]
        for key, value in {
            "H_est": channel.estimates,
            "H_est_save": channel.saved_estimates,
            "delay_mean_microsec": channel.delay_mean_microseconds,
            "delay_spread_microsec": channel.delay_spread_microseconds,
            "dbg_chest": channel.debug,
            "nCov": noise.covariance,
            "noiseVar": noise.variance,
            "noiseVar_perDmrs": noise.variance_per_dmrs,
            "cfoEstHz": synchronization.cfo_hz,
            "cfoAngle": synchronization.cfo_phase,
            "cfoRot": synchronization.cfo_rotation,
            "toEst": synchronization.timing,
            "toEstMicroSec": synchronization.timing_microseconds,
            "W": equalization.weights,
            "X_est": equalization.symbols,
            "eqCoef_for_tv": products["traces"].coefficients,
            "Ree": observed["averaged"][0],
            "Ree_for_tv": observed["averaged"][1],
        }.items():
            assert values[key] is value, key
        offset = values["nl_offset"]
        assert offset in (0, 1)
        assert (
            complex(values["foCompensationBufferOutput"]) == (11 + 1j, 23 + 2j)[offset]
        )
        assert values["PuschParams"] is inputs["PuschParamsUeg"].PuschParams[offset]
        assert values["harqState"] is state
        assert values["Ree"] is not equalization.residual_error
        assert values["AdditionalPosition"] == 1 and values["TdiMode"] == 1
        result = backend(*args, **kwargs)
        assert len(result) == 6 and result[4] is state
        backend_outputs.append(result)
        return result

    monkeypatch.setattr(receiver, "_equalize_pusch_detector", observe_equalizer)
    monkeypatch.setattr(
        receiver, "_average_pusch_detector_subslot_covariance", observe_average
    )
    monkeypatch.setattr(receiver, "_detPusch_cuphy_backend", observe_backend)
    with RuntimeConfig.create(
        device="cpu",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
    ).activated():
        for attempt in (1, 2):
            result = receiver.detPusch_cuphy(**inputs)
            assert result[4] is state
            for user, backend_result in enumerate(backend_outputs[-2:]):
                for result_index, backend_index in (
                    (0, 0),
                    (1, 1),
                    (2, 2),
                    (3, 3),
                    (5, 5),
                ):
                    assert result[result_index][user] is backend_result[backend_index]
            assert len(state) == 2
            assert {entry.rxAttemptCount for entry in state.values()} == {attempt}


def test_receiver_failure_keeps_partial_harq_state_without_publishing(
    detector_owner_inputs,
    monkeypatch,
):
    owner = receiver.detPusch_cuphy
    inputs = _two_user_detector_inputs(detector_owner_inputs)
    inputs["PuschParamsUeg"].PuschParams[1].qam = 3
    outer = dict(detector_owner_inputs["outer"])
    outer["harqState"] = inputs["harqState"]
    control = inputs["puschTable"].SimCtrl
    outer["table"] = inputs["puschTable"]
    control.genTV.enable = control.genTV.cuPHY = 1
    control.genTV.slotIdx = [int(outer["carrier"].idxSlotInFrame)]
    index_before = control.genTV.idx

    def receive_two_users(*_args, **_kwargs):
        return owner(**inputs)

    with (
        RuntimeConfig.create(
            device="cpu",
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
            torch_threads=1,
        ).activated(),
        capture_artifact_requests() as requests,
    ):
        with monkeypatch.context() as patch:
            patch.setattr(receiver, "detPusch_cuphy", receive_two_users)
            with pytest.raises(ValueError, match="qam is not supported"):
                receiver._det_pusch(**outer)
        assert requests == []
        assert control.genTV.idx == index_before
        assert len(inputs["harqState"]) == 1
        assert next(iter(inputs["harqState"].values())).rxAttemptCount == 1
        # The same real publication path accepts a successful single-user run.
        receiver._det_pusch(**outer)
        assert [request.kind for request in requests] == ["pusch.receiver"]
        assert control.genTV.idx == index_before + 1


@pytest.mark.gpu
def test_borrowed_products_support_cuda_capture_and_changed_input_replay(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with RuntimeConfig.create(
        device="cpu",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
    ).activated():
        stage = _receiver_stage_inputs("torch")
        stage.parameters.enableToCorrection = 0
    for name in ("received", "covariance", "variance", "variance_per_dmrs"):
        stage[name] = stage[name].cuda()
    for name in ("estimates", "saved"):
        stage[name] = [value.cuda() for value in stage[name]]
    captured_inputs = {}
    equalize = receiver._equalize_pusch_detector

    def observe_equalizer(**kwargs):
        captured_inputs.update(kwargs)
        return equalize(**kwargs)

    with RuntimeConfig.create(
        device="cuda",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
    ).activated():
        with monkeypatch.context() as patch:
            patch.setattr(receiver, "_equalize_pusch_detector", observe_equalizer)
            equalization, _ = _equalize_stage_products(stage, 0, False)
        original = {
            name: captured_inputs[name]
            for name in (
                "layout",
                "options",
                "channel",
                "noise",
                "synchronization",
                "traces",
            )
        }
        original["equalization"] = equalization
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            acc_events=True,
        ) as profile:
            with torch.profiler.record_function("receiver.product_construction"):
                borrowed = {name: replace(value) for name, value in original.items()}
        assert any(
            event.name == "receiver.product_construction" for event in profile.events()
        )
        assert not [
            event.name for event in profile.events() if event.name.startswith("aten::")
        ]
        assert borrowed["channel"].estimates is stage.estimates
        assert borrowed["equalization"].weights is equalization.weights
        assert borrowed["equalization"].dmrs_weights is equalization.dmrs_weights
        data_indices = (
            torch.as_tensor(
                stage.parameters.symIdx_data,
                device=stage.received.device,
            )
            - 1
        )

        def apply_borrowed_products():
            products = {name: replace(value) for name, value in original.items()}
            # Prepared graph consumers hoist static device indices before capture.
            weights = (
                products["equalization"]
                .weights.unsqueeze(0)
                .expand(
                    len(stage.parameters.symIdx_data),
                    -1,
                    -1,
                    -1,
                )
                .permute(0, 3, 1, 2)
            )
            received = stage.received[:, data_indices, :].permute(1, 0, 2)
            symbols = torch.einsum("tfla,tfa->tfl", weights, received).permute(1, 0, 2)
            return replace(products["equalization"], symbols=symbols)

        initial = stage.received.clone()
        apply_borrowed_products()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay_result = apply_borrowed_products()
        output_pointer = replay_result.symbols.data_ptr()
        retained = []
        first_digest = None
        for scale in (1.0, 0.75):
            stage.received.copy_(initial * scale)
            # Control producer completion explicitly; stream-ordering repair is separate.
            torch.cuda.synchronize()
            graph.replay()
            retained.append(replay_result.symbols.clone())
            if first_digest is None:
                first_digest = _array_digest(retained[0])
            synchronization = original["synchronization"]
            expected = receiver.apply_equalizer_tdi_torch(
                Y=stage.received,
                W=equalization.weights,
                data_symbols=stage.parameters.symIdx_data,
                dmrs_symbols=stage.parameters.symIdx_dmrs,
                nl=1,
                n_f=48,
                cfo_symbols=synchronization.symbol_cfo_trajectory,
                to_est=synchronization.timing,
                enable_cfo=0,
                enable_to=0,
                tdi_mode=0,
                cdm_groups=2,
            )
            assert torch.equal(retained[-1], expected)
            assert replay_result.symbols.data_ptr() == output_pointer
        assert not torch.equal(retained[0], retained[1])
        assert _array_digest(retained[0]) == first_digest
        assert replay_result.weights is equalization.weights
        assert replay_result.dmrs_weights[0] is replay_result.weights


def test_tdi2_collector_reuses_owner_records(receiver_stage, monkeypatch):
    observed = []
    collect = receiver._collect_pusch_detector_tdi2_dmrs_weights

    def capture(*, layout, options, channel, noise, traces):
        original_weights = traces.dmrs_weights
        assert channel.estimates is receiver_stage.estimates
        assert channel.saved_estimates is receiver_stage.saved
        assert noise.covariance is receiver_stage.covariance
        assert noise.variance is receiver_stage.variance
        assert layout.dmrs_groups is receiver_stage.groups
        assert options.tdi_mode == 2
        collect(
            layout=layout, options=options, channel=channel, noise=noise, traces=traces
        )
        assert traces.dmrs_weights is original_weights
        observed.append(traces)

    monkeypatch.setattr(receiver, "_collect_pusch_detector_tdi2_dmrs_weights", capture)
    product, traces = _equalize_stage_products(receiver_stage, 2, True)
    assert observed == [traces]
    assert product.dmrs_weights is traces.dmrs_weights
    assert len(traces.dmrs_weights) == len(receiver_stage.estimates)
