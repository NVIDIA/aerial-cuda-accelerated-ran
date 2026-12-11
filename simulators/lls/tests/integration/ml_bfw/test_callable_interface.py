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

"""Core callable injection, variant identity, and unchanged baseline behavior."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.bfw import (
    BfwCaseConfig,
    BfwCasePlan,
    BfwCaseResult,
    BfwGroupConfig,
    resolve_gentv_case,
)
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig


def coefficients(
    channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
) -> torch.Tensor:
    power = group.layer_count
    if config.power_normalization_algorithm == 0:
        power *= group.receive_antennas
    return torch.ones_like(channel).permute(1, 2, 0) / power**0.5


def run(
    config: BfwCaseConfig, beamformer: Callable[..., torch.Tensor] | None
) -> BfwCaseResult:
    plan = BfwCasePlan(
        config,
        ExecutionPolicy(device="cpu", precision="fp64", fidelity="exact"),
        beamformer=beamformer,
    )
    try:
        return plan.run(None)
    finally:
        plan.close()


def test_plain_function_and_bound_method_are_supported(config: BfwCaseConfig) -> None:
    calls = []

    class Model:
        def estimate(
            self, channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
        ) -> torch.Tensor:
            assert channel.shape == (3, 64, 4)
            assert channel.dtype == torch.complex64
            assert group.target_snr_db == (5.0, 20.0)
            calls.append(group.group_index)
            return coefficients(channel, config=config, group=group)

    first = run(config, coefficients)
    second = run(config, Model().estimate)
    assert calls == [0]
    torch.testing.assert_close(
        first.groups[0].weights, second.groups[0].weights, rtol=0, atol=0
    )


def test_generation_preserves_catalog_acceptance(tmp_path: Path) -> None:
    expected = resolve_gentv_case(9054)
    seen = []

    def estimate(
        channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
    ) -> torch.Tensor:
        assert config == expected
        seen.append(config.acceptance)
        return coefficients(channel, config=config, group=group)

    artifacts = gen_ml_tv_bfw(
        9054, beamformer=estimate, device="cpu", output_dir=tmp_path
    )
    assert seen and all(value == expected.acceptance for value in seen)
    assert all(path.is_file() for path in artifacts.paths)


def test_baseline_generation_matches_catalog(tmp_path: Path) -> None:
    from aerial_lls.bfw.catalogs.gentv import BfwGentvCase

    def compare_arrays(
        first: np.ndarray[Any, Any], second: np.ndarray[Any, Any]
    ) -> None:
        assert first.dtype == second.dtype and first.shape == second.shape
        if first.dtype.names:
            for field in first.dtype.names:
                compare_arrays(first[field], second[field])
        elif first.dtype.hasobject:
            for a, b in zip(first.flat, second.flat, strict=True):
                compare_arrays(np.asarray(a), np.asarray(b))
        else:
            np.testing.assert_array_equal(first, second)

    case = BfwGentvCase(9054)
    expected = case.emit_tv(case.run(device="cpu"), tmp_path / "catalog")
    actual = gen_ml_tv_bfw(9054, device="cpu", output_dir=tmp_path / "helper")
    for want, got in zip(expected.paths, actual.paths, strict=True):
        with h5py.File(want) as first, h5py.File(got) as second:

            def compare(name: str, value: h5py.Group | h5py.Dataset) -> None:
                if isinstance(value, h5py.Dataset):
                    assert value.dtype == second[name].dtype
                    compare_arrays(value[()], second[name][()])

            first.visititems(compare)
    custom = gen_ml_tv_bfw(
        9054, beamformer=coefficients, device="cpu", output_dir=tmp_path / "custom"
    )
    with h5py.File(expected.gnb_cuphy) as first, h5py.File(custom.gnb_cuphy) as second:
        names = [name for name in first if name.startswith("chEstBufHalf")]
        assert names
        for name in names:
            np.testing.assert_array_equal(first[name][()], second[name][()])
        assert "bfwMlCompUeGrp0" not in second
        np.testing.assert_array_equal(second["bfwMlUeGrp0"][()], second["bfwBuf0"][()])
        assert not any(name.startswith("bfwMl") for name in first)


def test_generation_rejects_conflicting_dependency_inputs(
    config: BfwCaseConfig, tmp_path: Path
) -> None:
    from aerial_lls.bfw import BfwEstimateInput

    with pytest.raises(ValueError, match="estimates or dependency_tv_dir"):
        gen_ml_tv_bfw(
            9054,
            beamformer=coefficients,
            configuration=config,
            estimates=BfwEstimateInput(()),
            dependency_tv_dir=tmp_path / "srs",
            device="cpu",
            output_dir=tmp_path / "output",
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("captured", [False, True])
def test_custom_generation_requires_and_loads_srs(
    config: BfwCaseConfig, tmp_path: Path, captured: bool
) -> None:
    config = replace(config, groups=(replace(config.groups[0], source_srs_tv=763),))
    source = tmp_path / "srs"
    if captured:
        source.mkdir()
        fields = [
            (name, "<u4")
            for name in (
                "RNTI",
                "srsChestBufferIndex",
                "configIndex",
                "bandwidthIndex",
                "frequencyPosition",
                "frequencyShift",
                "frequencyHopping",
                "prgSize",
            )
        ]
        with h5py.File(source / "TVnr_0763_gNB_FAPI_s0.h5", "w") as artifact:
            for index, buffer in enumerate(config.estimate_buffers):
                pdu = np.zeros(1, dtype=fields)
                pdu["RNTI"] = index + 1
                pdu["srsChestBufferIndex"] = index
                pdu["prgSize"] = 2
                artifact[f"PDU{index + 1}"] = pdu
                artifact[f"IND{index + 1}_Hest"] = np.full(
                    (buffer.ue_antennas, buffer.gnb_antennas, 137),
                    1 + 2j,
                    dtype=np.complex128,
                )

    def estimate(
        channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
    ) -> torch.Tensor:
        assert torch.all(channel == 1 + 2j)
        return coefficients(channel, config=config, group=group)

    if not captured:
        with pytest.raises(ValueError, match="requires captured SRS"):
            gen_ml_tv_bfw(
                9054,
                configuration=config,
                beamformer=estimate,
                device="cpu",
                output_dir=tmp_path / "output",
            )
        assert not (tmp_path / "output").exists()
    else:
        artifacts = gen_ml_tv_bfw(
            9054,
            configuration=config,
            beamformer=estimate,
            dependency_tv_dir=source,
            device="cpu",
            output_dir=tmp_path / "output",
        )
        assert all(path.is_file() for path in artifacts.paths)


@pytest.mark.parametrize("defect", ["type", "shape", "dtype", "device", "finite"])
def test_callback_output_is_checked(config: BfwCaseConfig, defect: str) -> None:
    def invalid(channel: torch.Tensor, **kwargs: Any) -> Any:
        value = coefficients(channel, **kwargs)
        if defect == "type":
            return value.numpy()
        if defect == "shape":
            return value[..., :1]
        if defect == "dtype":
            return value.to(torch.complex128)
        if defect == "device":
            return value.to("meta")
        return value * float("nan")

    with pytest.raises((ValueError, TypeError), match="beamformer"):
        run(config, invalid)


@pytest.mark.parametrize("algorithm", [0, 1])
@pytest.mark.parametrize("defect", ["zero", "zero_prg", "zero_layer", "large", "small"])
def test_generation_rejects_invalid_callback_power_before_export(
    config: BfwCaseConfig, tmp_path: Path, algorithm: int, defect: str
) -> None:
    config = replace(config, power_normalization_algorithm=algorithm)

    def invalid(
        channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
    ) -> torch.Tensor:
        weights = coefficients(channel, config=config, group=group)
        if defect == "zero":
            weights.zero_()
        elif defect == "zero_prg":
            weights[..., 1].zero_()
        elif defect == "zero_layer":
            weights[:, 0, 1].zero_()
        elif defect == "large":
            weights[..., 1] *= 2
        else:
            weights[..., 1] *= 0.5
        return weights

    with pytest.raises(ValueError, match="beamformer.*power|beamformer.*normaliz"):
        gen_ml_tv_bfw(
            9054,
            output_dir=tmp_path,
            device="cpu",
            configuration=config,
            beamformer=invalid,
        )
    assert not list(tmp_path.rglob("*.h5"))
    assert not (tmp_path / "generation.json").exists()


@pytest.mark.parametrize("scale", [0.0, 2.0])
def test_custom_generation_checks_power_without_explicit_configuration(
    tmp_path: Path, scale: float
) -> None:
    def invalid(
        channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
    ) -> torch.Tensor:
        return coefficients(channel, config=config, group=group) * scale

    with pytest.raises(ValueError, match="beamformer.*power|beamformer.*normaliz"):
        gen_ml_tv_bfw(9054, output_dir=tmp_path, device="cpu", beamformer=invalid)
    assert not list(tmp_path.rglob("*.h5"))
    assert not (tmp_path / "generation.json").exists()


@pytest.mark.parametrize("fp16_algorithm", [0, 1, 2])
def test_generation_rejects_layer_lost_during_projection(
    config: BfwCaseConfig, tmp_path: Path, fp16_algorithm: int
) -> None:
    config = replace(
        config, power_normalization_algorithm=0, fp16_algorithm=fp16_algorithm
    )

    def estimate(
        channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
    ) -> torch.Tensor:
        weights = coefficients(channel, config=config, group=group)
        # Only one layer in the middle PRG underflows; other PRGs remain valid.
        weights[:, 0, 1] = 1e-10
        weights /= torch.linalg.vector_norm(weights, dim=(0, 1), keepdim=True)
        assert bool((weights.abs().square().sum(dim=0) > 0).all())
        torch.testing.assert_close(
            weights.abs().square().sum(dim=(0, 1)),
            torch.ones(group.prb_group_count, device=channel.device),
        )
        return weights

    with pytest.raises(
        ValueError, match="positive layer power after coefficient projection"
    ):
        gen_ml_tv_bfw(
            9054,
            output_dir=tmp_path,
            device="cpu",
            configuration=config,
            beamformer=estimate,
        )
    assert not list(tmp_path.rglob("*.h5"))
    assert not (tmp_path / "generation.json").exists()


@pytest.mark.parametrize("fp16_algorithm", [0, 1, 2])
@pytest.mark.parametrize("algorithm", [0, 1])
def test_callback_accepts_normalized_strided_weights_without_modification(
    config: BfwCaseConfig, algorithm: int, fp16_algorithm: int
) -> None:
    config = replace(
        config, power_normalization_algorithm=algorithm, fp16_algorithm=fp16_algorithm
    )
    group = config.groups[0]
    values = torch.eye(group.receive_antennas, group.layer_count, dtype=torch.complex64)
    if algorithm == 0:
        values /= group.layer_count**0.5
    phases = torch.tensor([1, 1j, -1], dtype=torch.complex64)
    weights = (phases[:, None, None] * values).permute(1, 2, 0)
    original = weights.clone()
    assert not weights.is_contiguous()

    def estimate(
        channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
    ) -> torch.Tensor:
        return weights

    result = run(config, estimate)
    torch.testing.assert_close(weights, original, rtol=0, atol=0)
    torch.testing.assert_close(result.groups[0].weights, original, rtol=0, atol=0)


@pytest.mark.parametrize("algorithm", [0, 1])
def test_callback_layer_power_matches_normalization_algorithm(
    config: BfwCaseConfig, algorithm: int
) -> None:
    config = replace(config, power_normalization_algorithm=algorithm)
    group = config.groups[0]
    values = torch.eye(group.receive_antennas, group.layer_count, dtype=torch.complex64)
    values[0, 0] = 2
    # Keep the required total or peak power while retaining unequal layer powers.
    values /= (group.layer_count + 3) ** 0.5 if algorithm == 0 else 2
    weights = values.unsqueeze(-1).expand(-1, -1, group.prb_group_count)

    def estimate(
        channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
    ) -> torch.Tensor:
        return weights

    if algorithm == 0:
        run(config, estimate)
    else:
        with pytest.raises(ValueError, match="beamformer.*normaliz"):
            run(config, estimate)


def test_inference_error_propagates_without_retry(config: BfwCaseConfig) -> None:
    calls = []

    def failing(channel: torch.Tensor, **kwargs: Any) -> Any:
        calls.append(channel.shape)
        raise RuntimeError("model failure")

    with pytest.raises(RuntimeError, match="model failure"):
        run(config, failing)
    assert len(calls) == 1


def test_non_callable_is_rejected(config: BfwCaseConfig) -> None:
    with pytest.raises(TypeError, match="callable"):
        run(config, "mlbf")


def test_custom_plan_rejects_graph(config: BfwCaseConfig) -> None:
    plan = BfwCasePlan(
        config, ExecutionPolicy(device="cpu", precision="fp64"), beamformer=coefficients
    )
    assert not plan.graph_supported and plan.graph_blockers
    runtime = RuntimeConfig.create(
        device="cpu", backend="graph", precision="fp64", fidelity="exact"
    )
    try:
        with (
            runtime.activated(),
            pytest.raises((ValueError, RuntimeError), match="graph|prepared"),
        ):
            plan.run(None)
    finally:
        plan.close()


def test_baseline_has_no_custom_graph_blockers(config: BfwCaseConfig) -> None:
    plan = BfwCasePlan(config, ExecutionPolicy(device="cpu", precision="fp64"))
    assert plan.graph_blockers == ()
    plan.close()


def test_generation_sidecar_and_same_case_baseline_cleanup(
    config: BfwCaseConfig, tmp_path: Path
) -> None:
    output = tmp_path / "9054-ML"
    artifacts = gen_ml_tv_bfw(
        9054,
        output_dir=output,
        device="cpu",
        configuration=config,
        beamformer=coefficients,
    )
    assert all(path.is_file() for path in artifacts.paths)
    assert json.loads((output / "generation.json").read_text()) == {
        "base_case_id": 9054,
        "variant": "9054-ML",
        "beamformer": f"{__name__}.coefficients",
    }
    gen_ml_tv_bfw(9054, output_dir=output, device="cpu", configuration=config)
    assert not (output / "generation.json").exists()


@pytest.mark.parametrize("custom", [True, False])
@pytest.mark.parametrize("identity", ["sidecar", "vector"])
def test_generation_rejects_conflicting_identity_before_execution(
    config: BfwCaseConfig, tmp_path: Path, custom: bool, identity: str
) -> None:
    if identity == "sidecar":
        sentinel = tmp_path / "generation.json"
        sentinel.write_text('{"base_case_id": 9000}')
    else:
        directory = tmp_path / "GPU_test_input"
        directory.mkdir()
        sentinel = directory / "TVnr_9000_BFW_gNB_CUPHY_s0.h5"
        sentinel.write_bytes(b"existing")
    original = sentinel.read_bytes()
    with pytest.raises(ValueError, match="another base case"):
        gen_ml_tv_bfw(
            9054,
            output_dir=tmp_path,
            device="cpu",
            configuration=config,
            beamformer=coefficients if custom else None,
        )
    assert sentinel.read_bytes() == original


def test_failed_generation_writes_no_artifacts(
    config: BfwCaseConfig, tmp_path: Path
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("inference failed")

    with pytest.raises(RuntimeError, match="inference failed"):
        gen_ml_tv_bfw(
            9054,
            output_dir=tmp_path,
            configuration=config,
            device="cpu",
            beamformer=fail,
        )
    assert not list(tmp_path.rglob("*.h5"))
    assert not (tmp_path / "generation.json").exists()


def test_normal_lls_import_does_not_import_optional_example() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import aerial_lls; import aerial_lls.bfw; import sys; assert not any(name.startswith('ml.bf') for name in sys.modules)",
        ],
        check=True,
    )


def test_example_lives_outside_wheel_source() -> None:
    root = Path(__file__).resolve().parents[3]
    assert (root / "ml/bf/example/generate.py").is_file()
    assert not (root / "src/aerial_lls/bfw/ml_bfw").exists()
    assert not (root / "src/aerial_lls/data/ml_bfw").exists()


def test_generation_keeps_callback_owners_independent(
    config: BfwCaseConfig, tmp_path: Path
) -> None:
    def negative(channel: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return -coefficients(channel, **kwargs)

    first = gen_ml_tv_bfw(
        9054,
        beamformer=coefficients,
        configuration=config,
        device="cpu",
        output_dir=tmp_path / "positive",
    )
    second = gen_ml_tv_bfw(
        9054,
        beamformer=negative,
        configuration=config,
        device="cpu",
        output_dir=tmp_path / "negative",
    )
    with h5py.File(first.gnb_cuphy) as a, h5py.File(second.gnb_cuphy) as b:
        for name in ("bfwBuf0", "bfwMlUeGrp0"):
            for field in ("re", "im"):
                np.testing.assert_array_equal(a[name][()][field], -b[name][()][field])


def test_su_and_ul_groups_keep_classical_coefficients(
    config: BfwCaseConfig, tmp_path: Path
) -> None:
    su = replace(
        config.groups[0], layer_count=2, ue_indices=(0, 0), ue_layer_indices=(0, 1)
    )
    ul = replace(
        config.groups[0], group_index=1, coefficient_buffer_index=1, placement="ul"
    )
    config = replace(config, groups=(su, ul))

    def unused(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("custom coefficient callback must not run for SU or UL groups")

    actual = run(config, unused)
    expected = run(config, None)
    for got, want in zip(actual.groups, expected.groups, strict=True):
        torch.testing.assert_close(got.weights, want.weights, rtol=0, atol=0)
    artifacts = gen_ml_tv_bfw(
        9054, configuration=config, beamformer=unused, device="cpu", output_dir=tmp_path
    )
    with h5py.File(artifacts.gnb_cuphy) as artifact:
        assert not any(name.startswith("bfwMl") for name in artifact)
