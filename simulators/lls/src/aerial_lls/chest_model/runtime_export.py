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

"""Deterministic aerial-sls runtime calibration projection, without simulation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from .config import CampaignConfig, canonical

SCHEMA = "lls.chest-runtime.v1"
FILENAMES = {
    "uma-nlos": "chest_error_outdoor_nlos.json",
    "uma-los": "chest_error_outdoor_los.json",
    "uma-o2i": "chest_error_indoor_o2i.json",
}
SNR_DB = list(range(-10, 31, 5))
SOURCE_METRICS = {
    "srs": "statistics.aggregate_nmse_db",
    "pusch-dmrs": "data_symbol_statistics.aggregate_nmse_db",
    "csirs": "statistics.aggregate_nmse_db",
}
# Keep physical configuration and interpretation once; execution diagnostics and
# detailed receiver profiles remain in the checksummed source artifact.
_MANIFEST_FIELDS = """
allocated_prbs allocation_symbols bs_panels carrier_frequency_hz csirs dmrs
fft_size grid_prbs normal_cp physical_model precision sample_rate_hz speed_kmph
subcarrier_spacing_hz symbol_indices symbols_per_slot ue_panels ue_height_m
building_penetration_loss channel_backend channel_model channel_time_sampling
condition condition_profile outdoor drops slots_per_drop dmrs_comb dmrs_type
dmrs_max_length dmrs_patterns srs srs_comb srs_symbols srs_cyclic_shifts
truth data_metric pilot_metric exclusions limitations qualification indoor_los_semantics
""".split()
_NORMALIZATION_FIELDS = """
snr_reference received_pilot_snr pilot_power_control noise rng_policy seed_policy pairing
""".split()
_SETTING_FIELDS = (
    "method",
    "status",
    "relative_sem_status",
    "bootstrap_replicates",
    "bootstrap_seed",
    "bootstrap_rng",
)


def _finite(value: Any, name: str, *, minimum: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid runtime {name}")
    if minimum is not None and value < minimum:
        raise ValueError(f"invalid runtime {name}")
    return value


def _integer(value: Any, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid runtime {name}")
    return value


def _condition(manifest: dict[str, Any]) -> str:
    schema = manifest["schema"]
    if schema == "lls-antenna-expansion-v1":
        if manifest["physical_model"] != "UMa NLOS outdoor":
            raise ValueError("unsupported runtime physical model")
        if manifest["smoke_test"] or manifest["completion"]["status"] != "complete":
            raise ValueError("runtime export requires a complete campaign")
        return "uma-nlos"
    if schema not in ("lls.chest-campaign.v1", "lls.chest-campaign.v2"):
        raise ValueError("unsupported runtime source schema")
    condition = manifest["condition_profile"]
    if condition not in FILENAMES:
        raise ValueError("unsupported runtime condition")
    expected = (
        "los" if condition == "uma-los" else "o2i" if condition == "uma-o2i" else "nlos"
    )
    if manifest["outdoor"] is not (condition != "uma-o2i") or manifest[
        "condition"
    ].lower() not in (
        expected,
        "nlos" if condition == "uma-o2i" else expected,
    ):
        raise ValueError("inconsistent runtime condition")
    return condition


def _validate_source_manifest(manifest: dict[str, Any]) -> None:
    if manifest["schema"] == "lls.chest-campaign.v2":
        from .results import _validate_manifest

        _validate_manifest(manifest)
    elif manifest["schema"] == "lls.chest-campaign.v1":
        content = {k: v for k, v in manifest.items() if k != "identity"}
        if (
            hashlib.sha256(canonical(content).encode()).hexdigest()
            != manifest["identity"]
        ):
            raise ValueError("source manifest identity mismatch")
    # The historical antenna-expansion manifest was amended after hashing.
    # Its original identity is opaque; the source byte checksum covers it all.
    if re.fullmatch(r"[0-9a-f]{64}", manifest["identity"]) is None:
        raise ValueError("invalid source manifest identity")
    if manifest.get("snr_reference", "received") != "received":
        raise ValueError("runtime calibration requires received pilot SNR")


def _coordinates(
    coordinate: dict[str, Any], manifest: dict[str, Any]
) -> dict[str, Any]:
    result = dict(coordinate)
    for name in ("channel_model", "condition", "outdoor", "condition_profile"):
        if name in result:
            if result.pop(name) != manifest.get(name):
                raise ValueError(f"curve condition mismatch: {name}")
    if result["family"] == "dmrs":
        result["family"] = "pusch-dmrs"
    return result


def _expected_coordinates() -> set[str]:
    return {
        canonical(_coordinates(c, {})) for c in CampaignConfig().curve_coordinates()
    }


def runtime_eligible(config: CampaignConfig) -> bool:
    """Check whether a campaign declares complete runtime curve/SNR coverage.

    Args:
        config: Campaign configuration to check without running measurements.

    Returns:
        Whether the campaign supports a complete runtime export.
    """
    return (
        config.channel_model in FILENAMES
        and config.drops >= 2
        and list(config.snr_db) == SNR_DB
        and config.snr_reference == "received"
        and {_key(c) for c in config.curve_coordinates()} == _expected_coordinates()
    )


def _key(coordinate: dict[str, Any]) -> str:
    return canonical(_coordinates(coordinate, {}))


def _settings(uncertainty: dict[str, Any]) -> dict[str, Any]:
    result = {name: uncertainty[name] for name in _SETTING_FIELDS}
    for name in ("method", "status", "relative_sem_status", "bootstrap_rng"):
        if not isinstance(result[name], str) or not result[name]:
            raise ValueError(f"missing uncertainty setting: {name}")
    _integer(result["bootstrap_replicates"], "bootstrap_replicates", 2)
    _integer(result["bootstrap_seed"], "bootstrap_seed", 0)
    return result


def _point(
    point: dict[str, Any], family: str, drops: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    data = family == "pusch-dmrs"
    statistics = point["data_symbol_statistics" if data else "statistics"]
    prefix = "data_" if data else ""
    count = _integer(statistics["sample_count"], "sample_count", 2)
    if count != drops or point.get("drop_count", count) != count:
        raise ValueError("incomplete independent-drop coverage")
    error = _finite(point[prefix + "error_energy"], "error_energy", minimum=0)
    reference = _finite(
        point[prefix + "reference_energy"], "reference_energy", minimum=0
    )
    if error <= 0 or reference <= 0:
        raise ValueError("runtime calibration requires positive pooled energies")
    nmse = _finite(statistics["aggregate_nmse_db"], "aggregate_nmse_db")
    if not math.isclose(
        nmse, 10 * math.log10(error / reference), rel_tol=0, abs_tol=1e-10
    ):
        raise ValueError("NMSE disagrees with pooled energies")
    uncertainty = statistics["aggregate_uncertainty"]
    settings = _settings(uncertainty)
    if (
        settings["status"] != "available"
        or settings["relative_sem_status"] != "available"
    ):
        raise ValueError("runtime calibration requires available uncertainty")
    sem = _finite(uncertainty["relative_sem"], "relative_sem", minimum=0)
    interval = uncertainty["bootstrap_ci_95_db"]
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError("invalid bootstrap interval")
    for bound in interval:
        _finite(bound, "bootstrap interval")
    if interval[0] > interval[1]:
        raise ValueError("unordered bootstrap interval")
    return dict(
        aggregate_nmse_db=nmse,
        sample_count=count,
        error_energy=error,
        reference_energy=reference,
        relative_sem=sem,
        bootstrap_ci_95_db=interval,
    ), settings


def _curves(result: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expected, seen, curves, all_settings = _expected_coordinates(), set(), [], []
    manifest = result["manifest"]
    for table in result["tables"]:
        if table["coordinates"]["family"] == "pdsch-dmrs":
            continue
        coordinate = _coordinates(table["coordinates"], manifest)
        key = canonical(coordinate)
        if key not in expected or key in seen:
            raise ValueError("unexpected or duplicate runtime curve")
        seen.add(key)
        curve, settings = _curve_columns(table["points"], coordinate, manifest["drops"])
        curves.append(curve)
        all_settings.extend(canonical(s) for s in settings)
    if seen != expected:
        raise ValueError("runtime requires exactly 201 unique curve configurations")
    common = _consolidate_uncertainty(curves, all_settings)
    return sorted(curves, key=lambda c: canonical(c["coordinates"])), common


def _curve_columns(
    points: list[dict[str, Any]], coordinate: dict[str, Any], drops: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if [p["input_snr_db"] for p in points] != SNR_DB:
        raise ValueError("runtime requires nine ordered SNR points")
    selected = [_point(p, coordinate["family"], drops) for p in points]
    values = {name: [p[name] for p, _ in selected] for name in selected[0][0]}
    settings = [s for _, s in selected]
    return dict(
        coordinates=coordinate, **values, uncertainty_overrides=settings
    ), settings


def _consolidate_uncertainty(
    curves: list[dict[str, Any]], all_settings: list[str]
) -> dict[str, Any]:
    # Most frequent settings minimize overrides. Lexical tie-breaking and sorted
    # coordinates make the projection independent of source table/dict ordering.
    counts = Counter(all_settings)
    common = json.loads(min(counts, key=lambda k: (-counts[k], k)))
    for curve in curves:
        overrides = [
            {k: v for k, v in s.items() if common[k] != v}
            for s in curve["uncertainty_overrides"]
        ]
        if any(overrides):
            curve["uncertainty_overrides"] = overrides
        else:
            del curve["uncertainty_overrides"]
    return common


def _producer(result: dict[str, Any], source_commit: str | None) -> dict[str, Any]:
    producer = dict(result["manifest"].get("producer", {}))
    commits = [
        value
        for value in (
            result.get("postprocessing", {}).get("source_commit"),
            producer.get("commit"),
            source_commit,
        )
        if value is not None
    ]
    for commit in commits:
        if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
            raise ValueError("invalid producer commit")
    if len(set(commits)) > 1:
        raise ValueError("source producer commit mismatch")
    if commits:
        producer["commit"] = commits[0]
    if not commits and not producer.get("version"):
        raise ValueError("source producer commit/version is required")
    return producer


def build_runtime_export(
    result: dict[str, Any],
    *,
    source_sha256: str,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Project validated aggregate tables, copying numbers without recomputation.

    The caller hashes the exact audit artifact bytes. This entry point also
    serves streaming campaign publication, which already holds those tables.

    Args:
        result: Source campaign manifest and aggregate tables to project.
        source_sha256: SHA-256 of the exact source audit artifact bytes,
            including their original formatting.
        source_commit: Optional measurement producer commit, rather than the
            exporter commit. Must agree with any saved producer commits.

    Returns:
        Consolidated runtime calibration with aligned curves and provenance.

    Raises:
        ValueError: If source coverage, values, uncertainty, or provenance are
            incomplete, malformed, unsupported, or inconsistent.
    """
    try:
        if re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None:
            raise ValueError("invalid source checksum")
        manifest = result["manifest"]
        condition = _condition(manifest)
        _validate_source_manifest(manifest)
        if list(manifest["snr_db"]) != SNR_DB:
            raise ValueError("unexpected runtime SNR grid")
        curves, uncertainty = _curves(result)
        return dict(
            schema=SCHEMA,
            condition_profile=condition,
            snr_db=SNR_DB.copy(),
            manifest={k: manifest[k] for k in _MANIFEST_FIELDS if k in manifest},
            units=dict(
                snr_db="dB",
                aggregate_nmse_db="dB",
                bootstrap_ci_95_db="dB",
                error_energy="squared channel magnitude, summed",
                reference_energy="squared channel magnitude, summed",
                sample_count="independent drops",
                relative_sem="dimensionless",
            ),
            normalization=dict(
                aggregate_nmse="sum(error_energy) / sum(reference_energy)",
                decibels="10 * log10(linear ratio)",
                **{k: manifest[k] for k in _NORMALIZATION_FIELDS if k in manifest},
            ),
            source_metrics=SOURCE_METRICS.copy(),
            uncertainty=uncertainty,
            curves=curves,
            provenance=dict(
                source_sha256=source_sha256,
                source_schema=manifest["schema"],
                source_manifest_identity=manifest.get("identity"),
                producer=_producer(result, source_commit),
                exporter=dict(
                    name="aerial_lls.chest_model.runtime_export", version="1"
                ),
            ),
        )
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"malformed runtime source: {error}") from error


def source_checksum(path: Path) -> str:
    """Hash archive bytes with bounded memory, including large raw-drop archives.

    Args:
        path: Source audit artifact whose exact bytes identify the campaign.

    Returns:
        Hexadecimal SHA-256 digest of the source artifact bytes.

    Raises:
        OSError: If the source artifact cannot be opened or read.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_runtime(
    source: Path | str,
    output_dir: Path | str,
    *,
    source_commit: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Convert an audit artifact while preserving its original bytes.

    Args:
        source: Path to the original full or aggregate campaign artifact.
        output_dir: Directory for the condition's consolidated runtime JSON.
        source_commit: Optional measurement producer commit, rather than the
            exporter commit. Must agree with any saved producer commits.
        overwrite: Whether an existing runtime output file may be replaced.
            The source audit artifact is always preserved.

    Returns:
        Path to the published consolidated runtime JSON.

    Raises:
        ValueError: If the source is invalid or the destination would replace it.
        FileExistsError: If output already exists without overwrite permission
            or another publisher owns the output directory.
        OSError: If the input cannot be read or the output cannot be published.
    """
    from .artifacts import atomic_json, publication_reservation

    source = Path(source)
    raw = source.read_bytes()
    result = build_runtime_export(
        json.loads(raw),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_commit=source_commit,
    )
    name = FILENAMES[result["condition_profile"]]
    destination = Path(output_dir) / name
    if destination.resolve() == source.resolve():
        raise ValueError("runtime output must not replace the source audit artifact")
    with publication_reservation(output_dir, (name,), overwrite=overwrite):
        with tempfile.TemporaryDirectory(
            prefix=".chest-runtime-", dir=output_dir
        ) as temporary:
            staged = Path(temporary) / name
            atomic_json(staged, json.loads(canonical(result)))
            os.replace(staged, destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    """Project an existing full/aggregate campaign without running estimators.

    Args:
        argv: Command-line arguments, or None to read the process arguments.

    Returns:
        Zero after publishing the runtime JSON and printing its path.

    Raises:
        SystemExit: If argument parsing or export fails, or help is requested.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        path = export_runtime(
            args.source,
            args.output_dir,
            source_commit=args.source_commit,
            overwrite=args.overwrite,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
