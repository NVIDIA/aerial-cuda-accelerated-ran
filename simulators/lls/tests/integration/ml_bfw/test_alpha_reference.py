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


"""Alpha initialization, estimator ownership and versioned artifact identity."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import h5py
import pytest
import torch

from ml.bf.m3 import MlBfwEstimator, read_bundle
from ml.bf.m3.adapter import EstimatorModel


@pytest.fixture(scope="module")
def estimator() -> MlBfwEstimator:
    return MlBfwEstimator(device="cpu")


def test_alpha_reference_rounds_rzf_before_initial_aux(
    estimator: MlBfwEstimator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first AUX update must consume the FP16-stored rZF result."""
    from ml.bf.m3 import solver

    fixture = torch.load(estimator.bundle.file("golden"), weights_only=True)[0]
    observed = []
    auxiliary = solver.wmmse_aux_torch_fast

    def capture(channel: Any, precoder: Any, *args: Any) -> Any:
        observed.append(precoder.clone())
        return auxiliary(channel, precoder, *args)

    monkeypatch.setattr(solver, "wmmse_aux_torch_fast", capture)
    estimator.predict(fixture["channel"], fixture["snr_db"], fixture["ranks"])
    initial = observed[0]
    torch.testing.assert_close(
        initial.real, initial.real.half().float(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        initial.imag, initial.imag.half().float(), rtol=0, atol=0
    )
    full_precision = solver.compute_rzf_torch(
        fixture["channel"], sum(fixture["ranks"]), lambda_c=0.3
    )
    assert not torch.equal(initial, full_precision)


def test_alpha_initializer_matches_mmse_regularization() -> None:
    """Check lambda=0.3*K against an independent higher-precision solve."""
    from ml.bf.m3 import solver

    channel = torch.zeros(1, 64, 2, dtype=torch.complex64)
    channel[0, :2] = torch.tensor([[1, 0.8j], [0.2, 0.1]], dtype=torch.complex64)
    matrix = channel.to(torch.complex128).transpose(-1, -2)
    gram = matrix @ matrix.mH
    expected = torch.linalg.solve(
        gram + 0.6 * torch.eye(2, dtype=torch.complex128), matrix
    ).mH
    expected = expected / (
        2**0.5 * torch.linalg.vector_norm(expected, dim=1, keepdim=True)
    )
    expected = expected / torch.linalg.vector_norm(expected, dim=(-2, -1), keepdim=True)
    actual = solver.compute_rzf_torch(channel, 2, lambda_c=0.3)
    torch.testing.assert_close(
        actual, expected.to(torch.complex64), rtol=2e-5, atol=2e-6
    )
    assert not torch.allclose(
        actual, solver.compute_rzf_torch(channel, 2, lambda_c=0.01)
    )


def test_adaptive_initializer_handles_zero_energy_entry() -> None:
    from ml.bf.m3 import solver
    from ml.bf.m3.estimator import ADAPTIVE_RZF, _initial_rzf

    channel = torch.zeros(2, 64, 2, dtype=torch.complex64)
    channel[1, :2] = torch.eye(2)
    weights = _initial_rzf(solver, channel, 2, ADAPTIVE_RZF)
    torch.testing.assert_close(weights[0], torch.zeros_like(weights[0]), rtol=0, atol=0)
    torch.testing.assert_close(
        weights[1:], solver.compute_rzf_torch(channel[1:], 2, lambda_c=0.25)
    )


def _write_bundle_with_regularizer(path: Path, lambda_c: float | str) -> None:
    bundle = read_bundle()
    shutil.copy(bundle.file("weights"), path / "weights.pt")
    kwargs = json.loads(bundle.file("model_kwargs").read_text())
    kwargs["rzf_lambda_c"] = lambda_c
    arguments = path / "model_kwargs.json"
    arguments.write_text(json.dumps(kwargs))
    manifest = json.loads((bundle.path / "manifest.json").read_text())
    manifest["sha256"]["model_kwargs"] = hashlib.sha256(
        arguments.read_bytes()
    ).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_estimators_keep_their_own_regularizers(
    estimator: MlBfwEstimator, tmp_path: Path
) -> None:
    """Loading another bundle must not change an existing model's initializer."""
    case = torch.load(estimator.bundle.file("golden"), weights_only=True)[0]
    before = estimator.predict(case["channel"], case["snr_db"], case["ranks"])
    _write_bundle_with_regularizer(tmp_path, 0.01)
    other = MlBfwEstimator(tmp_path, device="cpu")
    alternative = other.predict(case["channel"], case["snr_db"], case["ranks"])
    after = estimator.predict(case["channel"], case["snr_db"], case["ranks"])
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert not torch.equal(alternative, before)


def test_adapter_validates_the_inherited_adaptive_regularizer(tmp_path: Path) -> None:
    _write_bundle_with_regularizer(tmp_path, "adaptive")

    with pytest.raises(ValueError, match="requires input_snr_scale=False"):
        EstimatorModel(tmp_path)

    unscaled = EstimatorModel(tmp_path, input_snr_scale=False)
    assert unscaled.input_settings == {
        "input_snr_scale": False,
        "rzf_lambda_c": "adaptive",
    }

    fixed_override = EstimatorModel(tmp_path, rzf_lambda_c=0.3)
    assert fixed_override.input_settings == {
        "input_snr_scale": True,
        "rzf_lambda_c": 0.3,
    }


@pytest.mark.parametrize(
    ("output_path_kind", "adaptive"),
    [
        pytest.param("absolute", False, id="absolute"),
        pytest.param("tilde", False, id="tilde"),
        pytest.param("absolute", True, id="adaptive"),
    ],
)
def test_current_model_generates_tv9890_with_manifest_identity(
    tmp_path: Path, output_path_kind: str, adaptive: bool
) -> None:
    """A stable callable name still records the model version and weight identity."""
    from ml.bf.m3 import generate

    # Exercise real tilde expansion while keeping every artifact under tmp_path.
    output = (
        Path("~") / os.path.relpath(tmp_path, Path.home())
        if output_path_kind == "tilde"
        else tmp_path
    )
    overrides = (
        ["--no-input-snr-scale", "--rzf-lambda-c", "adaptive"] if adaptive else []
    )
    generate.main(["9890", "--device", "cpu", "--output-dir", str(output), *overrides])
    metadata = json.loads((tmp_path / "generation.json").read_text())
    assert metadata["base_case_id"] == 9890
    assert metadata["beamformer"] == "ml.bf.m3.adapter.EstimatorModel.estimate"
    manifest = read_bundle().manifest
    assert metadata["model"] == {
        "name": "m3",
        "version": "3.6.4",
        "weights_sha256": manifest["sha256"]["weights"],
        "source_sha256": manifest["source_sha256"],
        "input_snr_scale": not adaptive,
        "rzf_lambda_c": "adaptive" if adaptive else 0.3,
    }
    for name in ["TVnr_9890_BFW_gNB_CUPHY_s0.h5", "TVnr_9890_gNB_FAPI_s0.h5"]:
        assert (tmp_path / "GPU_test_input" / name).is_file()
    with h5py.File(
        tmp_path / "GPU_test_input/TVnr_9890_BFW_gNB_CUPHY_s0.h5"
    ) as artifact:
        assert "bfwBuf0" in artifact and "bfwCompBuf0" in artifact
        assert "bfwMlUeGrp0" in artifact
        assert "bfwMlCompUeGrp0" not in artifact
