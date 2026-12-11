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

"""Runtime projection must preserve selected measurements and audit evidence."""

import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from aerial_lls.chest_model.config import CampaignConfig


def campaign(condition: str = "uma-nlos") -> dict[str, Any]:
    """Synthetic energies distinguish pooled NMSE from per-drop means and pilots."""
    config = CampaignConfig(channel_model=condition, drops=1000)
    tables = []
    for index, coordinate in enumerate(config.curve_coordinates()):
        points = []
        for snr in config.snr_db:
            ratio = 0.12345678901234567 + index / 1000 + (30 - snr) / 100
            statistics = {
                "sample_count": 1000,
                "status": "finite",
                "aggregate_nmse_linear": ratio,
                "aggregate_nmse_db": 10 * math.log10(ratio),
                "per_drop_nmse_linear": {"mean": 9.9, "quantiles": {"p50": 8.8}},
                "aggregate_uncertainty": {
                    "status": "available",
                    "relative_sem_status": "available",
                    "relative_sem": 0.012345678901234567,
                    "method": "independent-drop paired percentile bootstrap and ratio delta method",
                    "bootstrap_replicates": 2000,
                    "bootstrap_seed": 4411,
                    "bootstrap_rng": "numpy.PCG64",
                    "bootstrap_ci_95_db": [-13.123456789012345, 2.123456789012345],
                },
            }
            point = {
                "input_snr_db": snr,
                "statistics": statistics,
                "error_energy": ratio * 1024,
                "reference_energy": 1024.0,
                "drop_count": 1000,
            }
            if coordinate["family"] == "dmrs":
                point.update(
                    data_symbol_statistics=copy.deepcopy(statistics),
                    data_error_energy=ratio * 1024,
                    data_reference_energy=1024.0,
                )
                point["statistics"]["aggregate_nmse_db"] = 99.0
            points.append(point)
        tables.append({"coordinates": coordinate, "points": points})
    manifest = json.loads(json.dumps(config.manifest()))
    manifest.update(
        implementation_sha256={"producer.py": "a" * 64},
        runtime=dict(
            python="3.12", torch="archive", numpy="archive", device_type="cpu"
        ),
        checkpoint_chunk_drops=25,
    )
    manifest["producer"] = {
        "name": "aerial-lls",
        "version": "0.1.0",
        "commit": "a" * 40,
    }
    manifest["identity"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"manifest": manifest, "tables": tables, "profiles": {"unused": [1]}}


@pytest.mark.parametrize("condition", ["uma-nlos", "uma-los", "uma-o2i"])
def test_all_selected_values_and_validation_evidence_are_preserved(
    condition: str,
) -> None:
    from aerial_lls.chest_model.runtime_export import build_runtime_export

    source = campaign(condition)
    original = copy.deepcopy(source)
    result = build_runtime_export(source, source_sha256="b" * 64)
    assert result["schema"] == "lls.chest-runtime.v1"
    assert result["condition_profile"] == condition
    assert result["snr_db"] == list(range(-10, 31, 5))
    assert Counter(c["coordinates"]["family"] for c in result["curves"]) == {
        "srs": 63,
        "pusch-dmrs": 126,
        "csirs": 12,
    }
    expected = {}
    for table in source["tables"]:
        c = dict(table["coordinates"])
        c["family"] = "pusch-dmrs" if c["family"] == "dmrs" else c["family"]
        expected[json.dumps(c, sort_keys=True)] = table
    for curve in result["curves"]:
        table = expected[json.dumps(curve["coordinates"], sort_keys=True)]
        data = curve["coordinates"]["family"] == "pusch-dmrs"
        metric, prefix = (
            ("data_symbol_statistics", "data_") if data else ("statistics", "")
        )
        for index, point in enumerate(table["points"]):
            stats = point[metric]
            for field in ("aggregate_nmse_db", "sample_count"):
                assert curve[field][index] == stats[field]
            for field in ("error_energy", "reference_energy"):
                assert curve[field][index] == point[prefix + field]
            for field in ("relative_sem", "bootstrap_ci_95_db"):
                assert curve[field][index] == stats["aggregate_uncertainty"][field]
            ratio_db = 10 * math.log10(
                curve["error_energy"][index] / curve["reference_energy"][index]
            )
            assert ratio_db == pytest.approx(
                curve["aggregate_nmse_db"][index], abs=1e-10
            )
    assert source == original
    assert result["provenance"]["source_sha256"] == "b" * 64
    assert result["provenance"]["producer"] == source["manifest"]["producer"]
    assert "profiles" not in result
    assert "quantiles" not in json.dumps(result)


def test_common_settings_and_point_specific_bootstrap_differences() -> None:
    from aerial_lls.chest_model.runtime_export import build_runtime_export

    source = campaign()
    source["tables"][0]["points"][2]["statistics"]["aggregate_uncertainty"].update(
        bootstrap_seed=123,
        bootstrap_replicates=4000,
    )
    result = build_runtime_export(source, source_sha256="b" * 64)
    curve = next(
        c
        for c in result["curves"]
        if c["coordinates"]["family"] == "srs"
        and c["coordinates"]["bs_rx"] == 4
        and c["coordinates"]["cyclic_shifts"] == 1
        and c["coordinates"]["estimator"] == "mmse"
    )
    assert result["uncertainty"]["bootstrap_seed"] == 4411
    assert curve["uncertainty_overrides"][2] == {
        "bootstrap_seed": 123,
        "bootstrap_replicates": 4000,
    }
    assert curve["uncertainty_overrides"][0] == {}


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "snr",
        "energy",
        "sem",
        "ci",
        "seed",
        "count",
        "provenance",
        "checksum",
        "condition",
    ],
)
def test_incomplete_or_inconsistent_input_is_rejected(problem: str) -> None:
    from aerial_lls.chest_model.runtime_export import build_runtime_export

    source = campaign()
    point = source["tables"][0]["points"][0]
    checksum = "b" * 64
    if problem == "missing":
        source["tables"].pop()
    elif problem == "duplicate":
        source["tables"].append(source["tables"][0])
    elif problem == "snr":
        point["input_snr_db"] = -9
    elif problem == "energy":
        point["error_energy"] *= 2
    elif problem == "sem":
        point["statistics"]["aggregate_uncertainty"]["relative_sem"] = math.nan
    elif problem == "ci":
        point["statistics"]["aggregate_uncertainty"]["bootstrap_ci_95_db"] = [2, -2]
    elif problem == "seed":
        del point["statistics"]["aggregate_uncertainty"]["bootstrap_seed"]
    elif problem == "count":
        point["statistics"]["sample_count"] = 999
    elif problem == "provenance":
        del source["manifest"]["producer"]
    elif problem == "checksum":
        checksum = "not-a-checksum"
    elif problem == "condition":
        source["tables"][0]["coordinates"]["condition_profile"] = "uma-los"
    with pytest.raises(ValueError):
        build_runtime_export(source, source_sha256=checksum)


def test_conversion_is_deterministic_precise_and_preserves_original(
    tmp_path: Path,
) -> None:
    from aerial_lls.chest_model.runtime_export import export_runtime

    source = tmp_path / "audit.json"
    source.write_text(json.dumps(campaign()), encoding="utf-8")
    original = source.read_bytes()
    first = export_runtime(source, tmp_path / "first")
    second = export_runtime(source, tmp_path / "second")
    assert first.name == "chest_error_outdoor_nlos.json"
    assert first.read_bytes() == second.read_bytes()
    assert source.read_bytes() == original
    result = json.loads(first.read_bytes())
    assert result["provenance"]["source_sha256"] == hashlib.sha256(original).hexdigest()
    with pytest.raises(FileExistsError):
        export_runtime(source, tmp_path / "first")


def test_generation_publishes_runtime_from_staged_aggregates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise publication with synthetic aggregate inputs, without resimulating L1."""
    from aerial_lls.chest_model import artifacts

    source = campaign()

    def write_tables(stream: Any, config: Any, chunks: Any) -> tuple[Any, Any]:
        stream.write(",".join(json.dumps(t) for t in source["tables"]))
        return source["tables"], {}

    def render_summary(result: Any, staged: Path, **kwargs: Any) -> None:
        # Rendering/strict raw-drop validation are covered by the existing
        # publication suite; this test supplies aggregate tables at that boundary.
        for name in artifacts.ARTIFACT_NAMES[1:]:
            (staged / name).write_text("{}")

    monkeypatch.setattr(artifacts, "_write_tables", write_tables)
    monkeypatch.setattr(artifacts, "_write_channel_drops", lambda *args: None)
    monkeypatch.setattr(artifacts, "write_results", render_summary)
    paths = artifacts.assemble_results(
        tmp_path, CampaignConfig(), source["manifest"], 25
    )
    runtime = json.loads(paths["runtime"].read_bytes())
    assert len(runtime["curves"]) == 201
    assert (
        runtime["provenance"]["source_sha256"]
        == hashlib.sha256(paths["json"].read_bytes()).hexdigest()
    )
    assert runtime["curves"]
    assert not list(tmp_path.glob(".chest-assemble-*"))


@pytest.mark.parametrize("condition", ["uma-nlos", "uma-los", "uma-o2i"])
def test_historical_campaign_conversion_excludes_pdsch_without_mutation(
    condition: str,
) -> None:
    from aerial_lls.chest_model.runtime_export import build_runtime_export

    source = campaign(condition)
    manifest = source["manifest"]
    manifest["schema"] = (
        "lls-antenna-expansion-v1"
        if condition == "uma-nlos"
        else "lls.chest-campaign.v1"
    )
    if condition == "uma-nlos":
        manifest.update(
            physical_model="UMa NLOS outdoor",
            smoke_test=False,
            completion={"status": "complete"},
        )
    for table in source["tables"]:
        if table["coordinates"]["family"] == "dmrs":
            table["coordinates"]["family"] = "pusch-dmrs"
    source["tables"].extend(
        {"coordinates": {"family": "pdsch-dmrs", "unused": index}}
        for index in range(33)
    )
    manifest.pop("identity", None)
    manifest["identity"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    original = copy.deepcopy(source)
    result = build_runtime_export(source, source_sha256="b" * 64)
    assert len(source["tables"]) == 234
    assert len(result["curves"]) == 201
    assert source == original


def test_diagnostic_campaigns_do_not_claim_full_runtime_coverage() -> None:
    from dataclasses import replace

    from aerial_lls.chest_model.runtime_export import runtime_eligible

    config = CampaignConfig()
    assert runtime_eligible(config)
    assert not runtime_eligible(replace(config, families=("dmrs",)))
    assert not runtime_eligible(replace(config, snr_db=(0.0,)))
    assert not runtime_eligible(
        replace(config, channel_model="awgn", families=("dmrs",), bs_rx=(4,))
    )


@pytest.mark.parametrize(
    "filename,commit",
    [
        ("chest_error_outdoor_nlos.json", "30cff12acc0416da316bfd40c77f7c0a084748a8"),
        ("chest_error_outdoor_los.json", "b0a1eacc73594da6280ec1da458ff6ccc78803ad"),
        ("chest_error_indoor_o2i.json", "b0a1eacc73594da6280ec1da458ff6ccc78803ad"),
    ],
)
def test_original_campaign_artifact_equivalence(
    filename: str, commit: str, tmp_path: Path
) -> None:
    """Optional acceptance test against separately retained original audit files."""
    import os

    from aerial_lls.chest_model.runtime_export import export_runtime

    root = os.environ.get("LLS_CHEST_AUDIT_DIR")
    if root is None:
        pytest.skip(
            "set LLS_CHEST_AUDIT_DIR to the original campaign artifact directory"
        )
    source = Path(root) / filename
    original = source.read_bytes()
    output = export_runtime(source, tmp_path, source_commit=commit)
    result = json.loads(output.read_bytes())
    tables = json.loads(original)["tables"]
    curves = {json.dumps(c["coordinates"], sort_keys=True): c for c in result["curves"]}
    tested = 0
    for table in tables:
        coordinate = {
            k: v
            for k, v in table["coordinates"].items()
            if k not in ("channel_model", "condition", "outdoor", "condition_profile")
        }
        if coordinate["family"] == "pdsch-dmrs":
            continue
        curve = curves[json.dumps(coordinate, sort_keys=True)]
        data = coordinate["family"] == "pusch-dmrs"
        for index, point in enumerate(table["points"]):
            stats = point["data_symbol_statistics" if data else "statistics"]
            uncertainty = stats["aggregate_uncertainty"]
            assert point["input_snr_db"] == result["snr_db"][index]
            assert curve["aggregate_nmse_db"][index] == stats["aggregate_nmse_db"]
            assert curve["sample_count"][index] == stats["sample_count"]
            for name in ("error_energy", "reference_energy"):
                assert curve[name][index] == point[("data_" if data else "") + name]
            for name in ("relative_sem", "bootstrap_ci_95_db"):
                assert curve[name][index] == uncertainty[name]
            settings = {
                **result["uncertainty"],
                **curve.get("uncertainty_overrides", [{}] * 9)[index],
            }
            assert all(value == uncertainty[name] for name, value in settings.items())
            tested += 1
    assert tested == 1809
    assert len(curves) == 201
    assert source.read_bytes() == original
    assert result["provenance"]["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert result["provenance"]["producer"]["commit"] == commit
    first = output.read_bytes()
    assert (
        export_runtime(
            source, tmp_path, source_commit=commit, overwrite=True
        ).read_bytes()
        == first
    )


def test_corrupt_source_manifest_is_rejected_before_projection() -> None:
    from aerial_lls.chest_model.runtime_export import build_runtime_export

    source = campaign()
    source["manifest"]["implementation_sha256"]["producer.py"] = "c" * 64
    with pytest.raises(ValueError, match="manifest"):
        build_runtime_export(source, source_sha256="b" * 64)


def test_one_drop_diagnostic_retains_audit_only() -> None:
    from aerial_lls.chest_model.runtime_export import runtime_eligible

    assert not runtime_eligible(CampaignConfig(drops=1))


def test_conversion_preserves_source_named_like_writer_temporary(
    tmp_path: Path,
) -> None:
    from aerial_lls.chest_model.runtime_export import export_runtime

    source = tmp_path / "chest_error_outdoor_nlos.json.tmp"
    source.write_text(json.dumps(campaign()))
    original = source.read_bytes()
    destination = export_runtime(source, tmp_path)
    assert destination.exists()
    assert source.read_bytes() == original


def test_conflicting_saved_producer_commits_are_rejected() -> None:
    from aerial_lls.chest_model.runtime_export import build_runtime_export

    source = campaign()
    source["postprocessing"] = {"source_commit": "c" * 40}
    with pytest.raises(ValueError, match="producer commit mismatch"):
        build_runtime_export(source, source_sha256="b" * 64)
