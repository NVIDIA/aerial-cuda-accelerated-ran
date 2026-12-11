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

"""Canonical campaign results: independent energy golden and integrity checks."""

import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from aerial_lls.chest_model import artifacts
from aerial_lls.chest_model import results as api

from ._fixtures import make_srs_archive


def test_ratio_of_sums_has_independent_golden():
    _, _, result = make_srs_archive()
    api.validate_result(result)
    point = result["tables"][0]["points"][0]
    assert point["error_energy"] == 16
    assert point["reference_energy"] == 6
    assert point["statistics"]["aggregate_nmse_linear"] == pytest.approx(8 / 3)
    assert point["statistics"]["per_drop_nmse_linear"][
        "sample_variance"
    ] == pytest.approx(4 / 3)
    assert point["statistics"]["aggregate_uncertainty"][
        "delta_method_sem_linear"
    ] == pytest.approx(math.sqrt(19 / 108))
    assert point["pilot_sample_count"] == 9792


@pytest.mark.parametrize(
    "mutation",
    [
        "energy",
        "count",
        "bool_count",
        "drop",
        "snr",
        "coverage",
        "hash",
        "statistics",
        "metadata",
        "profile",
    ],
)
def test_corrupt_campaign_is_rejected(mutation):
    _, _, result = make_srs_archive()
    point = result["tables"][0]["points"][0]
    if mutation == "energy":
        point["error_energy"] += 1
    elif mutation == "count":
        point["pilot_sample_count"] += 1
    elif mutation == "bool_count":
        point["per_drop"][0]["pilot_sample_count"] = True
    elif mutation == "drop":
        point["per_drop"][1]["drop"] = 0
    elif mutation == "snr":
        point["input_snr_db"] = 1
    elif mutation == "coverage":
        result["tables"] = []
    elif mutation == "hash":
        result["manifest"]["identity"] = "0" * 64
    elif mutation == "statistics":
        point["statistics"]["per_drop_nmse_linear"]["mean"] += 1
    elif mutation == "metadata":
        next(iter(result["channel_drops"].values())).pop()
    elif mutation == "profile":
        result["profiles"] = {}
    with pytest.raises(ValueError):
        api.validate_result(result)


def test_archive_hashes_are_verified_without_matching_installed_sources(tmp_path):
    _, _, result = make_srs_archive()
    result["manifest"]["implementation_sha256"] = {"historical.py": "b" * 64}
    result["manifest"].pop("identity")
    result["manifest"]["identity"] = artifacts.digest(result["manifest"])
    source = tmp_path / "archive.json"
    artifacts.atomic_json(source, result)
    assert api.read_result(source)["manifest"]["implementation_sha256"] == {
        "historical.py": "b" * 64
    }


@pytest.mark.parametrize("summary", [False, True])
@pytest.mark.parametrize(
    "missing",
    [
        ("manifest_revision",),
        ("condition_profile",),
        ("ue_height_m",),
        ("building_penetration_loss",),
        ("indoor_los_semantics",),
        (
            "manifest_revision",
            "condition_profile",
            "ue_height_m",
            "building_penetration_loss",
            "indoor_los_semantics",
        ),
    ],
)
def test_reader_rejects_incomplete_manifest(
    tmp_path: Path, summary: bool, missing: tuple[str, ...]
) -> None:
    _, _, result = make_srs_archive(summary=summary)
    manifest = result["manifest"]
    for name in missing:
        manifest.pop(name)
    manifest["identity"] = artifacts.digest(
        {k: v for k, v in manifest.items() if k != "identity"}
    )
    source = tmp_path / "incomplete.json"
    artifacts.atomic_json(source, result)
    with pytest.raises(ValueError):
        api.read_result(source, summary=summary)


@pytest.mark.parametrize("revision", [-1, 2, True, "1"])
def test_unknown_manifest_revision_is_rejected(revision: Any) -> None:
    _, _, result = make_srs_archive()
    manifest = result["manifest"]
    manifest["manifest_revision"] = revision
    manifest["identity"] = artifacts.digest(
        {k: v for k, v in manifest.items() if k != "identity"}
    )
    with pytest.raises(ValueError, match="revision"):
        api.validate_result(result)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_reader_rejects_nonfinite_json(tmp_path, token):
    source = tmp_path / "invalid.json"
    source.write_text('{"value":' + token + "}")
    with pytest.raises(ValueError):
        api.read_result(source)


def test_writer_roundtrip_collision_and_plot(tmp_path):
    _, _, result = make_srs_archive()
    paths = api.write_results(result, tmp_path)
    assert api.read_result(paths["json"]) == result
    with paths["csv"].open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["error_energy"] == "16.0"
    assert rows[0]["aggregate_nmse_linear"] == str(8 / 3)
    assert paths["png"].read_bytes().startswith(b"\x89PNG")
    assert "<svg" in paths["svg"].read_text()
    with pytest.raises(FileExistsError):
        api.write_results(result, tmp_path)
    api.write_results(result, tmp_path, overwrite=True)


def test_writer_checks_all_destinations_and_owns_publication(tmp_path):
    _, _, result = make_srs_archive()
    (tmp_path / "results.csv").write_text("preserved")
    with pytest.raises(FileExistsError):
        api.write_results(result, tmp_path)
    assert not (tmp_path / "results.json").exists()
    with artifacts.publication_reservation(tmp_path, names=()):
        with pytest.raises(FileExistsError):
            api.write_results(result, tmp_path, overwrite=True)
    assert not (tmp_path / ".chest-publication.lock").exists()


def test_summary_requires_explicit_validation_mode():
    _, _, result = make_srs_archive()
    result["summary_only"] = True
    result.pop("channel_drops")
    for table in result["tables"]:
        for point in table["points"]:
            point.pop("per_drop")
    with pytest.raises(ValueError):
        api.validate_result(result)
    api.validate_result(result, summary=True)


def test_assembly_reads_checkpoints_and_renders_summary(tmp_path, monkeypatch):
    config, rows, result = make_srs_archive()
    group = config.groups()[0]
    (tmp_path / "checkpoints").mkdir()
    for row in rows:
        i = row["drop"]
        artifacts.write_checkpoint(
            artifacts.checkpoint_path(tmp_path, group, i, i + 1),
            dict(
                manifest_identity=result["manifest"]["identity"],
                group=group.name,
                start=i,
                stop=i + 1,
                rows=[row],
                metadata=[result["channel_drops"][group.name][i]],
                profiles=result["profiles"][group.name],
            ),
        )

    def no_full_read(*args, **kwargs):
        raise AssertionError("assembly must not reload all raw drops")

    monkeypatch.setattr(api, "read_result", no_full_read)
    paths = artifacts.assemble_results(tmp_path, config, result["manifest"], 1)
    saved = json.loads(paths["json"].read_text())
    api.validate_result(saved)
    summary = json.loads(paths["summary"].read_text())
    api.validate_result(summary, summary=True)
    assert all("per_drop" not in p for t in summary["tables"] for p in t["points"])
    assert paths["png"].exists() and paths["csv"].exists()


def test_exact_zero_is_explicit_and_plotted_without_finite_floor(tmp_path):
    config, rows, result = make_srs_archive()
    for row in rows:
        row["error_energy"] = 0.0
    result["tables"] = api.aggregate_group(rows, config)
    paths = artifacts.write_results(result, tmp_path)
    saved = api.read_result(paths["json"])
    statistics = saved["tables"][0]["points"][0]["statistics"]
    assert statistics["status"] == "zero_error"
    assert statistics["aggregate_nmse_db"] is None
    assert statistics["aggregate_uncertainty"]["bootstrap_ci_95_db"] == [None, None]
    assert "exact zero error" in paths["svg"].read_text()


@pytest.mark.parametrize("field", ["pilot_sample_count", "measurement_sample_count"])
def test_raw_physical_budget_cannot_be_changed_with_consistent_totals(field):
    config, rows, result = make_srs_archive()
    for row in rows:
        row[field] += 1
    with pytest.raises(ValueError, match="sample count"):
        api.aggregate_group(rows, config)


def test_archived_profile_hashes_need_not_match_installed_sources():
    _, _, result = make_srs_archive()
    group = next(iter(result["profiles"]))
    profile = result["profiles"][group][0]
    profile["implementation_sha256"] = {"historical.receiver": "b" * 64}
    identity = artifacts.digest(profile)
    for drop in result["channel_drops"][group]:
        drop["links"][0]["profile_id"] = identity
    api.validate_result(result)
    profile["implementation_sha256"]["historical.receiver"] = "invalid"
    with pytest.raises(ValueError, match="SHA256"):
        api.validate_result(result)


@pytest.mark.parametrize(
    "field", ["profile_id", "seed", "power_control", "ue", "geometry"]
)
def test_sounding_provenance_is_checked(field):
    _, _, result = make_srs_archive()
    row = next(iter(result["channel_drops"].values()))[0]["links"][0]
    if field == "profile_id":
        row["profile_id"] = "0" * 64
    elif field == "seed":
        row["seeds"]["geometry"] += 1
    elif field == "power_control":
        row["power_control"][0]["channel_scale"] = 0.5
    elif field == "ue":
        row["ue"] = 1
    else:
        row["config"]["ue_xyz_m"][0] += 1
    with pytest.raises(ValueError):
        api.validate_result(result)


def test_checkpoint_checksum_and_coverage_are_independent_checks(tmp_path):
    config, rows, result = make_srs_archive()
    group = config.groups()[0]
    path = tmp_path / "checkpoint.json"
    payload = dict(
        manifest_identity=result["manifest"]["identity"],
        group=group.name,
        start=0,
        stop=3,
        rows=rows,
        metadata=result["channel_drops"][group.name],
        profiles=result["profiles"][group.name],
    )
    artifacts.write_checkpoint(path, payload)
    artifacts.read_checkpoint(path, config, group, 0, 3, result["manifest"]["identity"])
    saved = json.loads(path.read_text())
    saved["rows"][0]["error_energy"] += 1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="checksum"):
        artifacts.read_checkpoint(
            path, config, group, 0, 3, result["manifest"]["identity"]
        )
    payload["rows"].pop()
    artifacts.write_checkpoint(path, payload)
    with pytest.raises(ValueError, match="incomplete"):
        artifacts.read_checkpoint(
            path, config, group, 0, 3, result["manifest"]["identity"]
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "variance",
        "standard_deviation",
        "sem",
        "reversed_ci",
        "db_ci",
        "sample_count",
        "uncertainty_status",
        "relative_sem_status",
    ],
)
def test_public_summary_reader_rejects_impossible_statistics(tmp_path, mutation):
    _, _, result = make_srs_archive(summary=True)
    statistics = result["tables"][0]["points"][0]["statistics"]
    dispersion = statistics["per_drop_nmse_linear"]
    uncertainty = statistics["aggregate_uncertainty"]
    if mutation == "variance":
        dispersion["sample_variance"] = -100.0
    elif mutation == "standard_deviation":
        dispersion["sample_standard_deviation"] = -1.0
    elif mutation == "sem":
        uncertainty["delta_method_sem_linear"] = -1.0
    elif mutation == "reversed_ci":
        uncertainty["bootstrap_ci_95_linear"] = [100.0, -100.0]
        uncertainty["bootstrap_ci_95_db"] = [20.0, -20.0]
    elif mutation == "db_ci":
        uncertainty["bootstrap_ci_95_db"][0] += 1.0
    elif mutation == "sample_count":
        statistics["sample_count"] = 1
    elif mutation == "uncertainty_status":
        uncertainty["status"] = "insufficient_drops"
    else:
        uncertainty["relative_sem_status"] = "undefined_zero_aggregate"
    source = tmp_path / "summary.json"
    source.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        api.read_result(source, summary=True)


@pytest.mark.parametrize("drops", [1, 3])
@pytest.mark.parametrize("zero", [False, True])
def test_public_summary_reader_accepts_defined_and_undefined_statistics(
    tmp_path, drops, zero
):
    _, _, result = make_srs_archive(drops=drops, zero=zero, summary=True)
    source = tmp_path / "summary.json"
    source.write_text(json.dumps(result))
    assert api.read_result(source, summary=True)["summary_only"] is True


@pytest.mark.parametrize("same_producer", [False, True])
def test_summary_overwrite_preserves_matching_archive_only(
    tmp_path: Path, same_producer: bool
) -> None:
    _, _, source = make_srs_archive()
    destination = deepcopy(source)
    if not same_producer:
        manifest = destination["manifest"]
        manifest["implementation_sha256"]["producer.py"] = "b" * 64
        manifest["identity"] = artifacts.digest(
            {k: v for k, v in manifest.items() if k != "identity"}
        )
    paths = api.write_results(destination, tmp_path)
    before = {p.name: p.read_bytes() for p in paths.values()}
    summary = artifacts._summary(source)
    if same_producer:
        api.write_results(summary, tmp_path, summary=True, overwrite=True)
        assert api.read_result(paths["json"]) == source
        assert api.read_result(paths["summary"], summary=True) == summary
    else:
        with pytest.raises(ValueError, match="identity"):
            api.write_results(summary, tmp_path, summary=True, overwrite=True)
        assert before == {p.name: p.read_bytes() for p in paths.values()}
    assert not (tmp_path / ".chest-publication.lock").exists()


@pytest.fixture(scope="module", params=("uma-nlos", "uma-los", "uma-o2i"))
def dmrs_archive(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    from aerial_lls.chest_model.campaign import run_campaign
    from aerial_lls.chest_model.config import CampaignConfig

    config = CampaignConfig(
        families=("dmrs",),
        channel_model=request.param,
        bs_rx=(8,),
        layers=(2,),
        resource_blocks=4,
        drops=1,
        snr_db=(20.0,),
        bootstrap_replicates=32,
    )
    paths = run_campaign(config, tmp_path_factory.mktemp("dmrs-archive"))
    return api.read_result(paths["json"])


@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize(
    "field",
    [
        "outdoor",
        "los",
        "ue_xyz_m",
        "building_penetration_loss",
        "missing_loss",
        "boolean_loss",
    ],
)
def test_reader_rejects_dmrs_condition_corruption(
    tmp_path: Path,
    dmrs_archive: dict[str, Any],
    expanded: bool,
    field: str,
) -> None:
    result = deepcopy(dmrs_archive)
    channel = result["channel_drops"]["ul-8-2"][0]["channel"]
    target = channel["physical_config"] if expanded else channel
    if field == "ue_xyz_m":
        target[field][2] = 4.5
    elif field == "building_penetration_loss":
        target[field] = 1
    elif field == "missing_loss":
        target.pop("building_penetration_loss", None)
    elif field == "boolean_loss":
        target["building_penetration_loss"] = False
    else:
        target[field] = not target[field]
    source = tmp_path / "corrupt-condition.json"
    artifacts.atomic_json(source, result)
    with pytest.raises(ValueError, match="DMRS"):
        api.read_result(source)


@pytest.mark.parametrize("summary", [False, True])
@pytest.mark.parametrize(
    "section,field,value",
    [
        ("allocation", "layers", 1),
        ("allocation", "rb_size", 8),
        ("allocation", "symbol_count", 12),
        ("native_dmrs_parameters", "symbols", [2]),
        ("native_dmrs_parameters", "configuration_type", 2),
        ("native_dmrs_parameters", "max_length", 2),
        ("carrier", "tx_antennas", 1),
        ("carrier", "fronthaul_uplink_ports", 4),
        ("receiver", "channel_estimator", 4),
    ],
)
def test_reader_rejects_dmrs_profile_contradicting_coordinates(
    tmp_path: Path,
    dmrs_archive: dict[str, Any],
    summary: bool,
    section: str,
    field: str,
    value: Any,
) -> None:
    result = deepcopy(dmrs_archive)
    # The second pattern is (2, 11); native DMRS indices are one-based.
    result["profiles"]["ul-8-2"][3][section][field] = value
    if summary:
        result = artifacts._summary(result)
    source = tmp_path / "corrupt-profile.json"
    source.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="DMRS"):
        api.read_result(source, summary=summary)


def test_dmrs_archive_accepts_historical_producer_hashes(
    tmp_path: Path, dmrs_archive: dict[str, Any]
) -> None:
    result = deepcopy(dmrs_archive)
    manifest = result["manifest"]
    manifest["implementation_sha256"] = {"historical.py": "c" * 64}
    manifest["identity"] = artifacts.digest(
        {k: v for k, v in manifest.items() if k != "identity"}
    )
    source = tmp_path / "historical-dmrs.json"
    source.write_text(json.dumps(result))
    assert api.read_result(source) == result


@pytest.mark.parametrize("summary", [False, True])
@pytest.mark.parametrize("operation", ["read", "publish"])
@pytest.mark.parametrize(
    "pattern,expected_re_count",
    [((2,), 624), ((2, 11), 576), ((2, 7, 11), 528)],
)
def test_dmrs_sampling_budget_cannot_be_changed_with_consistent_totals(
    tmp_path: Path,
    dmrs_archive: dict[str, Any],
    summary: bool,
    operation: str,
    pattern: tuple[int, ...],
    expected_re_count: int,
) -> None:
    result = deepcopy(dmrs_archive)
    # Four PRBs, with all 12 tones reserved on each DMRS symbol.
    for profile in result["profiles"]["ul-8-2"]:
        if tuple(profile["symbols_zero_based"]) == pattern:
            assert profile["data_RE_count"] == expected_re_count
            profile["data_RE_count"] *= 2
    for table in result["tables"]:
        if tuple(table["coordinates"]["symbols"]) == pattern:
            for point in table["points"]:
                point["data_sample_count"] *= 2
                for row in point["per_drop"]:
                    row["data_sample_count"] *= 2
    if summary:
        result = artifacts._summary(result)
    source = tmp_path / "corrupt-data-count.json"
    source.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="DMRS.*data_RE_count"):
        if operation == "read":
            api.read_result(source, summary=summary)
        else:
            api.write_results(result, tmp_path / "published", summary=summary)
