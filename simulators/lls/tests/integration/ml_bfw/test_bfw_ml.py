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

"""Numerical acceptance and input checks for the packaged M3 beamformer."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.bfw import BfwCaseConfig, BfwCaseResult
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw
from aerial_lls.runtime import ExecutionPolicy
from ml.bf.m3 import (
    MlBfwEstimator,
    group_layout,
    read_bundle,
    validate_ml_bfw_inputs,
)
from ml.bf.m3.adapter import EstimatorModel, normalize_precoder
from ml.bf.m3.estimator import scale_channel_to_snr


def assert_precoder_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Apply the same prediction budget to CPU, CUDA and independent goldens.
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
    # Also bound each sample's total error: the absolute allowance above must
    # not hide coherent drift across many small coefficients.
    error = torch.linalg.vector_norm(actual - expected, dim=(-2, -1))
    scale = torch.linalg.vector_norm(expected, dim=(-2, -1))
    assert torch.all(error <= 1e-3 * scale), (error / scale).tolist()


@pytest.fixture(scope="module")
def estimator() -> MlBfwEstimator:
    torch.set_num_threads(1)
    return MlBfwEstimator(device="cpu")


def policy() -> ExecutionPolicy:
    return ExecutionPolicy(
        device="cpu", precision="fp64", fidelity="exact", noise_backend="threefry"
    )


def _run_mlbf_boundary(config: BfwCaseConfig) -> BfwCaseResult:
    from aerial_lls.bfw import BfwCasePlan

    plan = BfwCasePlan(config, policy(), beamformer=EstimatorModel().estimate)
    try:
        return plan.run(None)
    finally:
        plan.close()


def test_bundle_is_inference_only_and_provenance_matches_alpha_v364() -> None:
    bundle = read_bundle()
    manifest = bundle.manifest
    assert manifest["parameters"] == 17993
    assert (
        manifest["checkpoint"]["sha256"]
        == "947fad236782477b133119125c3e9f1a9095a42e041d03ecc0635f2629965b3a"
    )
    assert manifest["checkpoint"]["tensor_set"] == "model_state_dict"
    assert manifest["checkpoint"]["use_ema"] is False
    assert (
        manifest["checkpoint"]["commit"] == "766bbcbb4b439081e596a066e44c31d7048ce5ce"
    )
    assert manifest["name"] == "m3"
    assert manifest["version"] == "3.6.4"
    assert manifest["training"] == {"loss": "alpha", "alpha": 0.1}
    assert manifest["runtime"]["rzf_lambda_c"] == 0.3
    assert manifest["runtime"]["rzf_fp16_boundary"] is True
    assert manifest["runtime"]["body"] == "fp32_tanh_gelu"
    assert (
        manifest["golden_generation"]["source_commit"]
        == manifest["checkpoint"]["commit"]
    )
    state = torch.load(bundle.file("weights"), weights_only=True)
    assert len(state) == 38 and sum(t.numel() for t in state.values()) == 17993
    assert "optimizer_state_dict" not in state
    assert (
        hashlib.sha256(bundle.file("golden").read_bytes()).hexdigest()
        == manifest["sha256"]["golden"]
    )


@pytest.mark.parametrize("case_index", range(5))
def test_source_golden_precoders_match_fp32_reference(
    estimator: MlBfwEstimator, case_index: int
) -> None:
    fixture = torch.load(estimator.bundle.file("golden"), weights_only=True)[case_index]
    h, snr = fixture["channel"].clone(), fixture["snr_db"].clone()
    actual = estimator.predict(h, snr, fixture["ranks"])
    assert_precoder_close(actual, fixture["precoder"])
    torch.testing.assert_close(h, fixture["channel"], rtol=0, atol=0)
    torch.testing.assert_close(snr, fixture["snr_db"], rtol=0, atol=0)


@pytest.mark.parametrize("corruption", ["gain", "phase", "stream_order", "nonfinite"])
def test_golden_comparison_rejects_output_drift(
    estimator: MlBfwEstimator, corruption: Any
) -> None:
    expected = torch.load(estimator.bundle.file("golden"), weights_only=True)[1][
        "precoder"
    ]
    actual = expected.clone()
    if corruption == "gain":
        # A small output passes the elementwise absolute allowance, but a
        # coherent 0.5% gain error must still fail the per-sample norm bound.
        expected = expected * 1e-3
        actual = expected * 1.005
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
    elif corruption == "phase":
        actual *= complex(np.cos(0.005), np.sin(0.005))
    elif corruption == "stream_order":
        actual[..., [0, 1]] = actual[..., [1, 0]]
    else:
        actual[0, 0, 0] = complex(float("nan"), 0)
    with pytest.raises(AssertionError):
        assert_precoder_close(actual, expected)


def test_snr_clamps_without_rescaling_channel(estimator: MlBfwEstimator) -> None:
    h = torch.randn(2, 64, 4, dtype=torch.complex64)
    actual = estimator.predict(h, [-100.0, 100.0], [2, 2])
    expected = estimator.predict(h, [-10.0, 40.0], [2, 2])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_standalone_estimator_preserves_fractional_snr(
    estimator: MlBfwEstimator, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml.bf.m3 import estimator as estimator_module

    observed = []

    def capture(
        network: Any,
        solver: Any,
        utils: Any,
        channel: torch.Tensor,
        snr: Any,
        layout: Any,
    ) -> torch.Tensor:
        observed.append(snr.clone())
        return channel.clone()

    monkeypatch.setattr(estimator_module, "infer_precoder", capture)
    channel = torch.ones(1, 64, 4, dtype=torch.complex64)
    estimator.predict(channel, [12.3, -3.25], [2, 2])
    torch.testing.assert_close(
        observed[0], torch.tensor([[12.3, -3.25]]), rtol=0, atol=0
    )


def test_preparation_preserves_global_rng() -> None:
    before = torch.random.get_rng_state()
    MlBfwEstimator()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("algorithm", [0, 1])
def test_batched_normalization_matches_existing_bfw(algorithm: int) -> None:
    from aerial_lls.bfw.workflow import _normalize

    weights = torch.randn(3, 64, 7, dtype=torch.complex64)
    expected = torch.stack([_normalize(w.clone(), algorithm) for w in weights])
    torch.testing.assert_close(normalize_precoder(weights, algorithm), expected)


@pytest.mark.parametrize(
    "algorithm,defect",
    [(0, "batch"), (1, "batch"), (1, "column"), (0, "nan"), (1, "inf")],
)
def test_normalization_rejects_zero_or_nonfinite_scales(
    algorithm: int, defect: str
) -> None:
    weights = torch.ones(2, 64, 4, dtype=torch.complex64)
    if defect == "batch":
        weights[1] = 0
    elif defect == "column":
        weights[1, :, 0] = 0
    else:
        weights[1, 0, 0] = float(defect)
    with pytest.raises(RuntimeError, match="finite, positive norms"):
        normalize_precoder(weights, algorithm)


def test_frobenius_normalization_keeps_valid_zero_columns() -> None:
    weights = torch.ones(1, 64, 4, dtype=torch.complex64)
    weights[:, :, 0] = 0
    actual = normalize_precoder(weights, 0)
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[:, :, 0]) == 0
    torch.testing.assert_close(torch.linalg.vector_norm(actual), torch.tensor(1.0))


@pytest.mark.parametrize("algorithm", [0, 1])
@pytest.mark.parametrize("failure", ["zero_output", "nonfinite_projection"])
def test_generation_rejects_invalid_coefficients(
    config: BfwCaseConfig, monkeypatch: pytest.MonkeyPatch, algorithm: int, failure: Any
) -> None:
    config = replace(config, power_normalization_algorithm=algorithm)
    if failure == "zero_output":
        monkeypatch.setattr(
            MlBfwEstimator,
            "predict",
            lambda self, channel, snr, ranks: torch.zeros_like(channel),
        )
        message = "finite, positive norms"
    else:
        from aerial_lls.bfw import workflow

        project = workflow.complex_fp16nv
        shape = (64, 4, 3)

        def corrupt(value: Any, *args: Any) -> Any:
            return (
                torch.full_like(value, float("nan"))
                if tuple(value.shape) == shape
                else project(value, *args)
            )

        monkeypatch.setattr(workflow, "complex_fp16nv", corrupt)
        message = "non-finite after coefficient projection"
    with pytest.raises((RuntimeError, ValueError), match=message):
        _run_mlbf_boundary(config)


@pytest.mark.parametrize(
    "snr",
    [
        None,
        (float("nan"), 3.0),
        (float("inf"), 3.0),
    ],
)
def test_missing_or_nonfinite_snr_is_an_error(config: BfwCaseConfig, snr: Any) -> None:
    groups = (
        config.groups[0],
        replace(config.groups[0], group_index=1, target_snr_db=snr),
    )
    with pytest.raises(ValueError, match="finite target SNR"):
        validate_ml_bfw_inputs(groups, config.estimate_buffers)


@pytest.mark.parametrize("target", [12.3, 12.25, -0.25, -64.5, 63.5])
def test_tv_rejects_lossy_fapi_targets_before_inference(
    config: BfwCaseConfig, monkeypatch: pytest.MonkeyPatch, target: float
) -> None:
    config = replace(
        config, groups=(replace(config.groups[0], target_snr_db=(target, 20.0)),)
    )
    model = EstimatorModel()
    monkeypatch.setattr(
        model.estimator,
        "predict",
        lambda *args: pytest.fail("invalid FAPI targets must fail before inference"),
    )
    from aerial_lls.bfw import BfwCasePlan

    plan = BfwCasePlan(config, policy(), beamformer=model.estimate)
    try:
        with pytest.raises(ValueError, match="0.5 dB FAPI grid"):
            plan.run(None)
    finally:
        plan.close()


def test_unsupported_geometry_and_uplink_are_errors(config: BfwCaseConfig) -> None:
    group = config.groups[0]
    with pytest.raises(ValueError, match="64 antennas"):
        validate_ml_bfw_inputs((replace(group, receive_antennas=32),))
    with pytest.raises(ValueError, match="downlink groups only"):
        validate_ml_bfw_inputs((replace(group, placement="ul"),))


def test_invalid_srs_in_later_group_is_an_error(config: BfwCaseConfig) -> None:
    groups = (
        config.groups[0],
        replace(config.groups[0], group_index=1, ue_indices=(999,) * 4),
    )
    with pytest.raises(ValueError, match="invalid SRS buffer"):
        validate_ml_bfw_inputs(groups, config.estimate_buffers)


def test_bad_snr_vector_is_an_error(config: BfwCaseConfig) -> None:
    with pytest.raises(ValueError, match="unique UE order"):
        validate_ml_bfw_inputs((replace(config.groups[0], target_snr_db=(1.0,)),))


def test_duplicate_group_indices_are_an_error(config: BfwCaseConfig) -> None:
    with pytest.raises(ValueError, match="group indices must be unique"):
        validate_ml_bfw_inputs((config.groups[0], config.groups[0]))


@pytest.mark.parametrize("prg_size", [1, 3])
def test_unsupported_srs_prg_mapping_is_an_error(
    config: BfwCaseConfig, prg_size: Any
) -> None:
    with pytest.raises(ValueError, match="multiple of the SRS PRG size"):
        validate_ml_bfw_inputs(
            (replace(config.groups[0], prg_size=prg_size),), config.estimate_buffers
        )


def test_model_validation_does_not_apply_cuda_canvas_capacity(
    config: BfwCaseConfig,
) -> None:
    # Ten rank-3 UEs are a valid PyTorch model layout (30 active streams),
    # regardless of the deployment's padded graph capacity.
    group = replace(
        config.groups[0],
        layer_count=30,
        ue_indices=tuple(ue for ue in range(10) for _ in range(3)),
        ue_layer_indices=(0, 1, 2) * 10,
        target_snr_db=(10.0,) * 10,
    )
    validate_ml_bfw_inputs((group,))


def test_gather_clamping_and_interleaved_layer_order(config: BfwCaseConfig) -> None:
    from aerial_lls.bfw.workflow import _group_channels

    group = replace(
        config.groups[0],
        ue_indices=(0, 1, 0, 1),
        ue_layer_indices=(0, 0, 1, 1),
        start_prb=4,
        prb_count=8,
        prb_group_count=4,
    )
    assert group_layout(group) == ((0, 1), (2, 2), (0, 2, 1, 3))
    buffers = tuple(torch.randn(4, 64, 2, dtype=torch.complex64) for _ in range(2))
    channel = _group_channels(
        group,
        config,
        buffers,
        torch.arange(group.prb_group_count, dtype=torch.float64),
        torch.empty(4, 4, 64, dtype=torch.complex64),
    ).transpose(1, 2)
    model = EstimatorModel()
    actual = model.estimate(channel, config=config, group=group)
    h = torch.stack(
        [
            buffers[0][2, :, 0],
            buffers[0][2, :, 1],
            buffers[1][2, :, 0],
            buffers[1][2, :, 1],
        ],
        -1,
    ).expand(4, -1, -1)
    snr = torch.tensor(group.target_snr_db, dtype=torch.float32).expand(4, -1)
    h = scale_channel_to_snr(h, snr, (2, 2))
    expected = model.estimator.predict(h, group.target_snr_db, (2, 2))[
        :, :, [0, 2, 1, 3]
    ]
    expected = normalize_precoder(
        expected, config.power_normalization_algorithm
    ).permute(1, 2, 0)
    torch.testing.assert_close(actual, expected)


def test_broken_bundle_is_an_error(tmp_path: Path, config: BfwCaseConfig) -> None:
    path = tmp_path / "bundle"
    shutil.copytree(read_bundle().path, path)
    (path / "weights.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        EstimatorModel(path)


@pytest.mark.parametrize("golden_state", ["missing", "corrupt"])
def test_runtime_loading_and_inference_ignore_reference_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    golden_state: str,
) -> None:
    bundle = read_bundle()
    cases = torch.load(bundle.file("golden"), map_location="cpu", weights_only=True)
    baseline = MlBfwEstimator()
    expected = [
        baseline.predict(case["channel"], case["snr_db"], case["ranks"])
        for case in cases
    ]
    path = tmp_path / "runtime"
    shutil.copytree(bundle.path, path)
    if golden_state == "missing":
        (path / "golden.pt").unlink()
    else:
        (path / "golden.pt").write_bytes(b"corrupt reference")
    original = Path.read_bytes

    def read(file: Path) -> bytes:
        if file.name == "golden.pt":
            pytest.fail("runtime loading must not read the golden fixture")
        return original(file)

    monkeypatch.setattr(Path, "read_bytes", read)
    estimator = MlBfwEstimator(path)
    for case, reference in zip(cases, expected, strict=True):
        actual = estimator.predict(case["channel"], case["snr_db"], case["ranks"])
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("targets", [(5.0, 20.0), (-3.5, -3.5), (-64.0, 63.0)])
def test_generator_emits_ml_coefficients_and_snr_metadata(
    config: BfwCaseConfig, tmp_path: Path, targets: Any
) -> None:
    config = replace(config, groups=(replace(config.groups[0], target_snr_db=targets),))
    expected_snr = list(targets)
    weights = _run_mlbf_boundary(config).groups[0].weights
    assert weights.shape == (64, 4, 3) and torch.isfinite(weights).all()
    paths = gen_ml_tv_bfw(
        9054,
        configuration=config,
        beamformer=EstimatorModel().estimate,
        device="cpu",
        output_dir=tmp_path,
    )
    with h5py.File(paths.gnb_cuphy) as f:
        np.testing.assert_array_equal(f["cuphyBfwUeGrpPrm"]["snrDb"][0], expected_snr)
        stored = f["bfwMlUeGrp0"][()]
        assert "bfwMlCompUeGrp0" not in f
        np.testing.assert_array_equal(stored, f["bfwBuf0"][()])
        decoded = stored["re"] + 1j * stored["im"]
        np.testing.assert_array_equal(decoded, weights.numpy().transpose(2, 1, 0))
    with h5py.File(paths.gnb_fapi) as f:
        np.testing.assert_array_equal(f["PDU1"]["snrDb"][0], expected_snr)


def test_ml_request_without_snr_fails_and_classical_still_runs(
    config: BfwCaseConfig,
    tmp_path: Path,
) -> None:
    missing = replace(config, groups=(replace(config.groups[0], target_snr_db=None),))
    with pytest.raises(ValueError, match="finite target SNR"):
        gen_ml_tv_bfw(
            9054,
            configuration=missing,
            beamformer=EstimatorModel().estimate,
            device="cpu",
            output_dir=tmp_path / "custom",
        )
    classical = gen_ml_tv_bfw(
        9054, configuration=missing, device="cpu", output_dir=tmp_path / "baseline"
    )
    with h5py.File(classical.gnb_cuphy) as artifact:
        weights = artifact["bfwBuf0"][()]
        assert np.isfinite(weights["re"]).all() and np.isfinite(weights["im"]).all()


def test_two_estimators_do_not_share_mutable_networks(
    estimator: MlBfwEstimator,
) -> None:
    other = MlBfwEstimator()
    assert other.network is not estimator.network
    for first, second in zip(
        estimator.network.parameters(), other.network.parameters(), strict=True
    ):
        assert first.data_ptr() != second.data_ptr()


def test_bound_callable_reuses_network(config: BfwCaseConfig) -> None:
    from aerial_lls.bfw import BfwCasePlan

    model = EstimatorModel()
    network = model.estimator.network
    plan = BfwCasePlan(config, policy(), beamformer=model.estimate)
    try:
        first = plan.run(None).groups[0].weights.clone()
        second = plan.run(None).groups[0].weights
        assert model.estimator.network is network
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    finally:
        plan.close()


def test_variable_ue_counts_use_variable_length_snr_vectors(tmp_path: Path) -> None:
    from aerial_lls.artifacts.bfw import _write_bfw_group_summaries
    from aerial_lls.artifacts.pucch import _compound

    rows = [_compound([("nBfLayers", "u1", 4)]), _compound([("nBfLayers", "u1", 6)])]
    with h5py.File(tmp_path / "snr.h5", "w") as artifact:
        _write_bfw_group_summaries(artifact, rows, [(5.0, 10.0), (0.0, 10.0, 20.0)])
    with h5py.File(tmp_path / "snr.h5") as artifact:
        np.testing.assert_array_equal(
            artifact["cuphyBfwUeGrpPrm"]["snrDb"][1], [0.0, 10.0, 20.0]
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is unavailable")
@pytest.mark.parametrize("case_index", range(5))
def test_pytorch_cuda_matches_cpu_reference(
    estimator: MlBfwEstimator, case_index: int
) -> None:
    """Run PyTorch on both devices; no native cuPHY model is invoked."""
    fixture = torch.load(estimator.bundle.file("golden"), weights_only=True)[case_index]
    cuda = MlBfwEstimator(device="cuda")
    actual = cuda.predict(
        fixture["channel"].cuda(), fixture["snr_db"].cuda(), fixture["ranks"]
    )
    cpu = estimator.predict(fixture["channel"], fixture["snr_db"], fixture["ranks"])
    assert_precoder_close(actual.cpu(), cpu)
    assert_precoder_close(actual.cpu(), fixture["precoder"])


def test_input_snr_scale_sets_each_ue_to_its_saturated_target() -> None:
    torch.manual_seed(20261201)
    ranks = (2, 1, 2)
    amplitude = torch.tensor([0.7, 2.3, 1.1, 3.1, 0.4])
    channel = torch.randn(3, 64, 5, dtype=torch.complex64) * amplitude
    channel[1, :, 2] = 0  # UE 1 carries no energy in entry 1
    snr = torch.tensor([10.0, 55.0, -3.0]).expand(3, -1)
    scaled = scale_channel_to_snr(channel, snr, ranks)
    power = scaled.abs().square().to(torch.float64)
    expected_db = (10.0, 40.0, -3.0)  # 55 dB saturates at the model's bound
    start = 0
    for ue, rank in enumerate(ranks):
        mean = power[..., start : start + rank].mean(dim=(-2, -1))
        target = torch.full((3,), 10.0 ** (expected_db[ue] / 10.0), dtype=torch.float64)
        if ue == 1:
            target[1] = 0.0
        torch.testing.assert_close(mean, target, rtol=1e-5, atol=0.0)
        start += rank
    # One gain per UE: the ratio between a UE's own columns is preserved.
    before = (
        channel[0, :, 0].abs().square().sum() / channel[0, :, 1].abs().square().sum()
    )
    after = scaled[0, :, 0].abs().square().sum() / scaled[0, :, 1].abs().square().sum()
    torch.testing.assert_close(after, before, rtol=1e-5, atol=0.0)


def test_adapter_input_settings_follow_the_runtime_options(
    config: BfwCaseConfig,
) -> None:
    group = config.groups[0]
    channel = 0.05 * torch.randn(4, 64, group.layer_count, dtype=torch.complex64)
    default = EstimatorModel()
    assert default.input_settings == {"input_snr_scale": True, "rzf_lambda_c": 0.3}
    unscaled = EstimatorModel(input_snr_scale=False)
    adaptive = EstimatorModel(input_snr_scale=False, rzf_lambda_c="adaptive")
    assert adaptive.input_settings == {
        "input_snr_scale": False,
        "rzf_lambda_c": "adaptive",
    }
    outputs = [
        model.estimate(channel, config=config, group=group)
        for model in (default, unscaled, adaptive)
    ]
    assert not torch.allclose(outputs[0], outputs[1])
    assert not torch.allclose(outputs[1], outputs[2])
    with pytest.raises(ValueError, match="requires input_snr_scale=False"):
        EstimatorModel(rzf_lambda_c="adaptive")
    for invalid in (-0.3, 0.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and strictly positive"):
            EstimatorModel(rzf_lambda_c=invalid)
