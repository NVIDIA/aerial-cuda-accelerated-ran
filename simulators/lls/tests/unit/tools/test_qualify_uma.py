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

"""Qualification catches mismatched populations without rejecting float atoms."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aerial_lls.channel.uma.config import UmaConfig
from aerial_lls.channel.uma.sampling import sample_uma
from tests._paths import PROJECT_ROOT

_PATH = PROJECT_ROOT / "tools" / "qualify_uma.py"
_SPEC = importlib.util.spec_from_file_location("uma_qualification", _PATH)
qualification = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qualification)


def _population(mean_shift: float = 0.0, scale: float = 1.0) -> list[dict[str, Any]]:
    base = np.linspace(-2, 2, 4096)
    native = [
        {
            "SF_db": float(x * scale + mean_shift),
            "log10_DS_ns": float(np.sin(x)),
            "pathloss_db": 83.1,
        }
        for x in base
    ]
    reference = [
        {"SF_db": float(x), "log10_DS_ns": float(np.sin(x)), "pathloss_db": 83.1000001}
        for x in base
    ]
    return [
        {
            "condition": "los",
            "data": {"native": native, "reference": reference},
            "covariances": {"native": [np.eye(4)], "reference": [np.eye(4)]},
            "temporal": {"native": [np.ones(3)], "reference": [np.ones(3)]},
            "energies": {"native": [np.ones(3)], "reference": [np.ones(3)]},
        }
    ]


def test_identical_distributions_and_float32_constant_tolerance_pass() -> None:
    report = qualification.evaluate(_population())
    assert report["passed"]
    constant = next(r for r in report["features"] if r["feature"] == "pathloss_db")
    assert constant["constant"]
    assert constant["absolute_difference"] > 0


@pytest.mark.parametrize("shift,scale", [(0.5, 1.0), (0.0, 1.3)])
def test_distinct_mean_or_variance_populations_fail(shift: float, scale: float) -> None:
    report = qualification.evaluate(_population(mean_shift=shift, scale=scale))
    assert not report["passed"]
    sf = next(r for r in report["features"] if r["feature"] == "SF_db")
    assert not sf["effect_sizes_pass"]
    assert not sf["passed"]


def test_retained_power_precision_policy_preserves_raw_statistics() -> None:
    r = sample_uma(UmaConfig(los=True), seed=3)
    c = replace(
        r.clusters, powers=r.clusters.powers / r.clusters.powers.sum() * (1 + 8e-8)
    )
    values, *_ = qualification.features(replace(r, clusters=c))
    assert values["retained_cluster_power"] == 1.0
    assert values["raw_retained_cluster_power"] == pytest.approx(1 + 8e-8, abs=1e-12)


@pytest.mark.parametrize("constant_backend", ["native", "reference"])
def test_one_population_zero_variance_is_recorded_as_failure(
    constant_backend: str,
) -> None:
    import json

    population = _population()
    for row in population[0]["data"][constant_backend]:
        row["SF_db"] = 0.0
    result = qualification.evaluate(population)
    assert not result["passed"]
    json.dumps(result, allow_nan=False)


def test_per_port_power_imbalance_cannot_hide_in_normalized_correlations() -> None:
    population = _population()
    population[0]["covariances"]["native"] = [np.diag([1.9, 0.1, 1.9, 0.1])]
    result = qualification.evaluate(population)
    assert not result["passed"]
    assert result["joint_statistics"][0][
        "receive_power_fraction_max_absolute_difference"
    ] == pytest.approx(0.225)


def test_skewed_population_variance_interval_uses_empirical_kurtosis() -> None:
    population = _population()
    for backend in ("native", "reference"):
        for row in population[0]["data"][backend]:
            row["SF_db"] = np.exp(row["SF_db"] * 3)
    result = qualification.evaluate(population)
    sf = next(r for r in result["features"] if r["feature"] == "SF_db")
    interval = sf["standard_deviation_ratio_approx_interval"]
    assert interval[1] / interval[0] > 1.2  # Gaussian assumption would be ~1.10


def test_raw_npz_round_trip_preserves_re_evaluation(tmp_path: Path) -> None:
    raw = _population()[0]
    raw.update(config={}, version="synthetic", elapsed_seconds=0.0)
    path = tmp_path / "raw.npz"
    qualification.save_raw_result(raw, path)
    loaded = qualification.load_raw_result(path)
    assert qualification.evaluate([raw]) == qualification.evaluate([loaded])


def test_reference_seed_schedule_has_disjoint_state_intervals() -> None:
    # For this pinned single-link reference, 32768 states each advance seed by 1000.
    # Nonoverlap can be proved by disjoint integer intervals within each residue.
    intervals = {}
    for index in range(4096):
        seed = qualification.reference_seed_for_drop(index)
        assert 0 <= seed <= 2**32 - 1
        last = seed + 32767 * 1000
        assert last <= 2**32 - 1
        assert seed > 416383 + 32767 * 1000  # every previous audit initializer seed
        intervals.setdefault(seed % 1000, []).append((seed, last))
    for group in intervals.values():
        group.sort()
        assert all(a[1] < b[0] for a, b in zip(group, group[1:]))


def test_old_reference_consecutive_seed_schedule_overlaps_stream_initializers() -> None:
    old_drop0_seed_for_thread1 = 200000 + 1000
    old_drop1000_seed_for_thread0 = 201000
    assert old_drop0_seed_for_thread1 == old_drop1000_seed_for_thread0
    new_drop0_seed_for_thread1 = qualification.reference_seed_for_drop(0) + 1000
    new_drop1000_seed_for_thread0 = qualification.reference_seed_for_drop(1000)
    assert new_drop0_seed_for_thread1 != new_drop1000_seed_for_thread0


@pytest.mark.parametrize(
    "kwargs", [{"state_budget": 65536}, {"n_snapshot_per_slot": 2}]
)
def test_reference_seed_schedule_rejects_unqualified_state_budget(
    kwargs: dict[str, int],
) -> None:
    with pytest.raises(ValueError, match="pinned|snapshot|state"):
        qualification.reference_seed_for_drop(0, **kwargs)


def _valid_raw_population() -> tuple[list[dict[str, Any]], dict[str, str | int]]:
    import copy

    template = _population()[0]
    complete, *_ = qualification.features(sample_uma(UmaConfig(los=True), seed=5))
    for rows in template["data"].values():
        for row in rows:
            for name, value in complete.items():
                row.setdefault(name, value)
    protocol = {
        "name": "disjoint-initializer-blocks",
        "block_offset": 10,
        "state_budget": 32768,
        "n_snapshot_per_slot": 1,
    }
    template.update(
        source_revision="source",
        wheel_sha256="wheel",
        native_seed_start=500000,
        reference_seed_start=0,
        reference_seed_protocol=protocol,
    )
    for name in ("covariances", "temporal", "energies"):
        template[name] = {
            backend: np.repeat(np.asarray(values), 4096, axis=0)
            for backend, values in template[name].items()
        }
    return [
        dict(copy.deepcopy(template), condition=name)
        for name in ("los", "nlos", "o2i", "mixed")
    ], protocol


def _validate(
    populations: list[dict[str, Any]], protocol: dict[str, str | int]
) -> None:
    qualification.validate_raw_results(
        populations,
        conditions=("los", "nlos", "o2i", "mixed"),
        drops=4096,
        source_revision="source",
        wheel_sha256="wheel",
        native_seed_start=500000,
        reference_seed_start=0,
        reference_seed_protocol=protocol,
    )


def test_raw_reuse_accepts_complete_population_family() -> None:
    data, protocol = _valid_raw_population()
    _validate(data, protocol)


@pytest.mark.parametrize("case", ["missing", "duplicate"])
def test_raw_reuse_rejects_incomplete_condition_families(case: str) -> None:
    data, protocol = _valid_raw_population()
    if case == "missing":
        data.pop()
    else:
        data[-1]["condition"] = "los"
    with pytest.raises(ValueError, match="condition"):
        _validate(data, protocol)


@pytest.mark.parametrize("group", ["data", "covariances", "temporal", "energies"])
@pytest.mark.parametrize("backend", ["native", "reference"])
def test_raw_reuse_rejects_every_truncated_population_array(
    group: str, backend: str
) -> None:
    data, protocol = _valid_raw_population()
    data[0][group][backend] = data[0][group][backend][:-1]
    with pytest.raises(ValueError, match="count|shape|population"):
        _validate(data, protocol)


def test_raw_reuse_rejects_old_overlapping_rng_protocol() -> None:
    data, protocol = _valid_raw_population()
    data[0]["reference_seed_protocol"] = {"name": "consecutive"}
    with pytest.raises(ValueError, match="provenance|protocol"):
        _validate(data, protocol)


def test_duplicate_requested_conditions_fail_before_gpu_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_gpu_work(*args: Any, **kwargs: Any) -> None:
        pytest.fail("duplicate conditions launched GPU work")

    monkeypatch.setattr(qualification, "ProcessPoolExecutor", unexpected_gpu_work)
    with pytest.raises(SystemExit) as error:
        qualification.main(
            [
                "--conditions",
                "los",
                "los",
                "--output",
                str(tmp_path / "report.json"),
                "--source-revision",
                "source",
                "--wheel-sha256",
                "wheel",
            ]
        )
    assert error.value.code == 2


@pytest.mark.parametrize("backend", ["native", "reference", "both"])
def test_raw_reuse_rejects_missing_feature_column_in_npz(
    tmp_path: Path, backend: str
) -> None:
    data, protocol = _valid_raw_population()
    path = tmp_path / "raw.npz"
    qualification.save_raw_result(data[0], path)
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    names = arrays["feature_names"].tolist()
    column = names.index("retained_cluster_power")
    arrays["feature_names"] = np.delete(arrays["feature_names"], column)
    # NPZ columns share one name vector, so preserve shapes while removing
    # the column from both populations, even for a single-backend mutation.
    for name in ("native", "reference"):
        arrays[name + "_features"] = np.delete(
            arrays[name + "_features"], column, axis=1
        )
    np.savez_compressed(path, **arrays)
    loaded = qualification.load_raw_result(path)
    if backend != "both":
        unchanged_backend = "reference" if backend == "native" else "native"
        loaded["data"][unchanged_backend] = data[0]["data"][unchanged_backend]
    data[0] = loaded
    with pytest.raises(ValueError, match="feature.*schema"):
        _validate(data, protocol)


@pytest.mark.parametrize("backend", ["native", "reference"])
def test_raw_reuse_rejects_extra_feature_in_a_row(backend: str) -> None:
    data, protocol = _valid_raw_population()
    data[0]["data"][backend][-1]["unexpected_metric"] = 1.0
    with pytest.raises(ValueError, match="feature.*schema"):
        _validate(data, protocol)


@pytest.mark.parametrize("condition", ["los", "nlos", "o2i", "mixed"])
@pytest.mark.parametrize("artifact_suffix", ["raw.npz", "progress.json"])
@pytest.mark.parametrize("report_suffix", [".json", ".yaml"])
def test_existing_collection_artifacts_rejected_before_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    condition: str,
    artifact_suffix: str,
    report_suffix: str,
) -> None:
    output = tmp_path / ("qualification" + report_suffix)
    artifact = output.with_suffix("." + condition + "." + artifact_suffix)
    evidence = b"preserved evidence from an interrupted run"
    artifact.write_bytes(evidence)

    def unexpected_collection(*args: Any, **kwargs: Any) -> None:
        pytest.fail("existing evidence must be checked before launching workers")

    monkeypatch.setattr(qualification, "ProcessPoolExecutor", unexpected_collection)
    with pytest.raises(SystemExit) as error:
        qualification.main(
            [
                "--drops",
                "4",
                "--output",
                str(output),
                "--source-revision",
                "source",
                "--wheel-sha256",
                "wheel",
            ]
        )
    assert error.value.code == 2
    assert artifact.read_bytes() == evidence
    assert not output.exists()


def test_save_raw_result_never_overwrites_existing_evidence(tmp_path: Path) -> None:
    path = tmp_path / "saved.raw.npz"
    evidence = b"existing raw sample evidence"
    path.write_bytes(evidence)
    with pytest.raises(FileExistsError):
        qualification.save_raw_result(_population()[0], path)
    assert path.read_bytes() == evidence
