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

"""Generate real catalog vectors with an injected estimate callable."""

import json
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.catalogs.artifacts import PuschTvArtifacts
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.pusch.contracts import AcceptedPuschWorkflowAdapter
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_pusch
from aerial_lls.runtime import DeviceRuntime, ExecutionPolicy


def _estimate(pilots: torch.Tensor, *, config: PuschCaseConfig) -> torch.Tensor:
    value = pilots.new_zeros(
        (pilots.shape[2], pilots.shape[1], config.carrier.subcarriers)
    )
    first = 12 * (config.allocation.start_prb_one_based - 1)
    value[..., first : first + 12 * config.allocation.rb_size] = 2 + 1j
    return value


class Model:
    def __init__(self) -> None:
        self.calls = 0

    def estimate(
        self, pilots: torch.Tensor, *, config: PuschCaseConfig
    ) -> torch.Tensor:
        self.calls += 1
        return _estimate(pilots, config=config)


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> PuschTvArtifacts:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case = pusch_gentv_case(7201)
    root = tmp_path_factory.mktemp("baseline")
    execution = case.run(device="cuda:0")
    return case.emit_tv(execution, root)


@pytest.mark.gpu
@pytest.mark.parametrize("bound", [False, True])
def test_custom_output_reaches_real_hdf5_and_keeps_inputs(
    tmp_path: Path, baseline: PuschTvArtifacts, bound: bool
) -> None:
    model = Model()
    callback = model.estimate if bound else _estimate
    root = tmp_path / "7201-ML"
    artifacts = gen_ml_tv_pusch(7201, channel_estimator=callback, output_dir=root)
    assert artifacts.ue_cuphy and artifacts.gnb_cuphy and artifacts.gnb_fapi
    assert all(p.is_file() for p in artifacts.paths)
    with (
        h5py.File(artifacts.gnb_cuphy[0]) as custom,
        h5py.File(baseline.gnb_cuphy[0]) as original,
    ):
        estimate = custom["reference_H_est0"][()]
        assert np.all(estimate["re"] == 2)
        assert np.all(estimate["im"] == 1)
        np.testing.assert_array_equal(custom["DataRx"][()], original["DataRx"][()])
    with (
        h5py.File(artifacts.ue_cuphy[0]) as custom,
        h5py.File(baseline.ue_cuphy[0]) as original,
    ):
        assert set(custom) == set(original)
        for key in original:
            if isinstance(original[key], h5py.Dataset):
                np.testing.assert_array_equal(custom[key][()], original[key][()])
    metadata = json.loads((root / "generation.json").read_text())
    assert metadata["base_case_id"] == 7201
    assert metadata["variant"] == "7201-ML"
    assert "estimate" in metadata["channel_estimator"]
    if bound:
        assert model.calls == 1


@pytest.mark.gpu
def test_default_helper_matches_existing_catalog(
    tmp_path: Path, baseline: PuschTvArtifacts
) -> None:
    generated = gen_ml_tv_pusch(7201, output_dir=tmp_path)
    assert not (tmp_path / "generation.json").exists()
    with (
        h5py.File(generated.gnb_cuphy[0]) as actual,
        h5py.File(baseline.gnb_cuphy[0]) as expected,
    ):
        assert set(actual) == set(expected)
        for key in expected:
            if isinstance(expected[key], h5py.Dataset):
                np.testing.assert_array_equal(actual[key][()], expected[key][()])


def test_admission_argument_is_not_part_of_the_generator(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        gen_ml_tv_pusch(7201, output_dir=tmp_path, channel_estimator_admission=None)


def test_unknown_case_fails_before_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="catalog"):
        gen_ml_tv_pusch(-1, channel_estimator=_estimate, output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.gpu
@pytest.mark.parametrize("case_id", [7201, 7233, 7324, 7326, 7897])
def test_callback_error_does_not_emit_vector(tmp_path: Path, case_id: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def broken(pilots: torch.Tensor, *, config: PuschCaseConfig) -> torch.Tensor:
        raise RuntimeError("intentional inference failure")

    with pytest.raises(RuntimeError, match="intentional inference failure"):
        gen_ml_tv_pusch(case_id, channel_estimator=broken, output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.gpu
def test_external_model_generates_an_existing_harq_case(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = Model()
    artifacts = gen_ml_tv_pusch(
        7324, channel_estimator=model.estimate, output_dir=tmp_path
    )
    assert model.calls > 0 and artifacts.gnb_cuphy
    for path in artifacts.gnb_cuphy:
        with h5py.File(path) as artifact:
            estimates = [
                artifact[k][()] for k in artifact if k.startswith("reference_H_est")
            ]
            assert estimates
            for value in estimates:
                assert np.any(value["re"] == 2)
                assert np.all(np.isin(value["re"], [0, 2]))
                assert np.all(np.isin(value["im"], [0, 1]))
    assert (
        json.loads((tmp_path / "generation.json").read_text())["base_case_id"] == 7324
    )


def test_estimator_identity_scopes_the_plan_cache() -> None:
    runtime = DeviceRuntime(ExecutionPolicy(device="cpu"))
    config = pusch_gentv_case(7324).configs[0]
    first = AcceptedPuschWorkflowAdapter(runtime, config, channel_estimator=_estimate)
    same = AcceptedPuschWorkflowAdapter(runtime, config, channel_estimator=_estimate)
    other = AcceptedPuschWorkflowAdapter(
        runtime, config, channel_estimator=Model().estimate
    )
    baseline = AcceptedPuschWorkflowAdapter(runtime, config)
    assert first.signature == same.signature
    assert (
        len(
            {
                first.signature.cache_key,
                other.signature.cache_key,
                baseline.signature.cache_key,
            }
        )
        == 3
    )


@pytest.mark.gpu
@pytest.mark.parametrize("case_id", [7201, 7233, 7324, 7326, 7897])
def test_custom_estimator_rejects_graph_execution(case_id: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    runtime = DeviceRuntime(ExecutionPolicy(device="cuda:0", mode="graph"))
    adapter = AcceptedPuschWorkflowAdapter(
        runtime, pusch_gentv_case(case_id).workflow, channel_estimator=_estimate
    )
    with pytest.raises(RuntimeError, match="custom channel estimator"):
        adapter.prepare()


@pytest.mark.gpu
@pytest.mark.parametrize("all_builtin", [False, True])
def test_metadata_records_each_custom_and_builtin_position(
    tmp_path: Path, all_builtin: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def estimate(
        pilots: torch.Tensor, *, config: PuschCaseConfig
    ) -> torch.Tensor | None:
        return (
            None
            if all_builtin or config.ue_index == 0
            else _estimate(pilots, config=config)
        )

    gen_ml_tv_pusch(7233, channel_estimator=estimate, output_dir=tmp_path)
    metadata = json.loads((tmp_path / "generation.json").read_text())
    assert metadata["channel_estimator"].endswith(estimate.__qualname__)
    outcomes = metadata["channel_estimator_outcomes"]
    assert {row["ue_index"] for row in outcomes} == {0, 1}
    assert {row["used"] for row in outcomes} == (
        {"builtin"} if all_builtin else {"builtin", "custom"}
    )
    configs = pusch_gentv_case(7233).configs
    for row in outcomes:
        config = configs[row["ue_index"]]
        assert row["ue_group_index"] == config.ue_group_index
        assert row["slot_index"] == config.carrier.slot_index
        assert row["workflow_slot_index"] == 0
        assert row["dmrs_symbols"] and set(row["dmrs_symbols"]) <= set(
            config.dmrs.symbols
        )
        assert row["builtin_selector"] == (
            config.receiver.channel_estimator if row["used"] == "builtin" else None
        )


@pytest.mark.gpu
def test_baseline_reuse_clears_custom_identity(
    tmp_path: Path, baseline: PuschTvArtifacts
) -> None:
    gen_ml_tv_pusch(7201, channel_estimator=_estimate, output_dir=tmp_path)
    assert (tmp_path / "generation.json").is_file()
    artifacts = gen_ml_tv_pusch(7201, output_dir=tmp_path)
    assert not (tmp_path / "generation.json").exists()
    with (
        h5py.File(artifacts.gnb_cuphy[0]) as actual,
        h5py.File(baseline.gnb_cuphy[0]) as expected,
    ):
        np.testing.assert_array_equal(
            actual["reference_H_est0"][()], expected["reference_H_est0"][()]
        )


@pytest.mark.parametrize("channel_estimator", [None, _estimate])
def test_different_case_cannot_replace_root_identity(
    tmp_path: Path, channel_estimator: Callable[..., torch.Tensor] | None
) -> None:
    metadata = tmp_path / "generation.json"
    metadata.write_text(
        json.dumps(
            {"base_case_id": 7201, "variant": "custom", "channel_estimator": "first"}
        )
    )
    with pytest.raises(ValueError, match="output_dir"):
        gen_ml_tv_pusch(7202, channel_estimator=channel_estimator, output_dir=tmp_path)
    assert json.loads(metadata.read_text())["base_case_id"] == 7201
    assert not (tmp_path / "GPU_test_input").exists()


@pytest.mark.parametrize("contents", ["not json", "{}", "[]", '{"base_case_id": true}'])
def test_invalid_output_metadata_fails_before_generation(
    tmp_path: Path, contents: str
) -> None:
    metadata = tmp_path / "generation.json"
    metadata.write_text(contents)
    with pytest.raises(ValueError, match="generation metadata"):
        gen_ml_tv_pusch(7201, channel_estimator=_estimate, output_dir=tmp_path)
    assert metadata.read_text() == contents
    assert not (tmp_path / "GPU_test_input").exists()


@pytest.mark.gpu
def test_persistent_outcomes_identify_logical_slots(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def estimate(pilots: torch.Tensor, *, config: PuschCaseConfig) -> None:
        return None

    for _ in range(2):
        gen_ml_tv_pusch(7897, channel_estimator=estimate, output_dir=tmp_path)
        outcomes = json.loads((tmp_path / "generation.json").read_text())[
            "channel_estimator_outcomes"
        ]
        slots = [row["workflow_slot_index"] for row in outcomes]
        assert set(slots) == {0, 1, 2, 3}
        assert slots == sorted(slots)
        assert {row["slot_index"] for row in outcomes} == {0}
        assert {row["frame_slot_index"] for row in outcomes} == {None}
        assert all(row["used"] == "builtin" for row in outcomes)
