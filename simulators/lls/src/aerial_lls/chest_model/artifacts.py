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

"""Checkpoint integrity and one owner for canonical result publication.

Assembly streams the full archive one compatible group at a time. Rendering
uses an explicitly marked summary, never a reload of the full raw-drop file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import CampaignConfig, CampaignGroup, canonical
from .results import (
    _reject_constant,
    _validate_manifest,
    aggregate_group,
    validate_data_count,
    validate_metadata,
    validate_profiles,
    validate_result,
    validate_row,
)

ARTIFACT_NAMES = ("results.json", "summary.json", "results.csv", "nmse.png", "nmse.svg")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_path(root: Path, group: CampaignGroup, start: int, stop: int) -> Path:
    return root / "checkpoints" / f"{group.name}-{start:06d}-{stop:06d}.json"


def _read_checkpoint(
    path: Path,
    config: CampaignConfig,
    group: CampaignGroup,
    start: int,
    stop: int,
    identity: str,
) -> dict[str, Any]:
    if (
        type(start) is not int
        or type(stop) is not int
        or not 0 <= start < stop <= config.drops
    ):
        raise ValueError("invalid checkpoint drop interval")
    payload = json.loads(
        path.read_text(encoding="utf-8"), parse_constant=_reject_constant
    )
    checksum = payload.pop("content_sha256", None)
    if checksum != digest(payload):
        raise ValueError(f"checkpoint checksum mismatch: {path.name}")
    if (
        payload.get("manifest_identity"),
        payload.get("group"),
        payload.get("start"),
        payload.get("stop"),
    ) != (identity, group.name, start, stop):
        raise ValueError(f"checkpoint coordinate mismatch: {path.name}")
    expected = {
        (canonical(c), snr, drop)
        for c in group.coordinates(config)
        for snr in config.snr_db
        for drop in range(start, stop)
    }
    seen = set()
    for row in payload["rows"]:
        key = (row["key"], row["snr_db"], row["drop"])
        if key not in expected or key in seen:
            raise ValueError(f"duplicate or unexpected checkpoint row: {path.name}")
        seen.add(key)
        validate_row(row, group.family, config)
    if seen != expected:
        raise ValueError(f"incomplete checkpoint: {path.name}")
    if [m["drop"] for m in payload["metadata"]] != list(
        range(start, stop)
    ) or not payload["profiles"]:
        raise ValueError(f"incomplete checkpoint metadata: {path.name}")
    validate_profiles(payload["profiles"], group, config)
    for row in payload["rows"]:
        validate_data_count(row, group, payload["profiles"])
    for metadata in payload["metadata"]:
        validate_metadata(metadata, group, config, payload["profiles"])
    return payload


def write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    atomic_json(path, dict(payload, content_sha256=digest(payload)))


def read_checkpoint(path, config, group, start, stop, identity):
    try:
        return _read_checkpoint(path, config, group, start, stop, identity)
    except (KeyError, TypeError, OverflowError, AttributeError) as error:
        raise ValueError(f"malformed checkpoint: {path.name}: {error}") from error


def preflight_output(
    output_dir: Path | str, names: Sequence[str] = ARTIFACT_NAMES, *, overwrite=False
) -> Path:
    directory = Path(output_dir)
    for name in names:
        destination = directory / name
        if destination.exists() and (not overwrite or destination.is_dir()):
            raise FileExistsError(
                f"output exists: {destination}; use --overwrite to replace files"
            )
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@contextmanager
def publication_reservation(
    output_dir: Path | str, names: Sequence[str] = ARTIFACT_NAMES, *, overwrite=False
) -> Generator[Path, None, None]:
    """Atomically reserve the complete output directory until publication ends.

    Competing and reentrant writers fail immediately. An interrupted owner's
    lock is deliberately retained because another process may still own it.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".chest-publication.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise FileExistsError(f"publication already reserved: {directory}") from error
    try:
        yield preflight_output(directory, names, overwrite=overwrite)
    finally:
        lock.rmdir()


def _summary(result):
    return dict(
        manifest=result["manifest"],
        profiles=result["profiles"],
        summary_only=True,
        tables=[
            dict(
                coordinates=t["coordinates"],
                points=[
                    {k: v for k, v in p.items() if k != "per_drop"} for p in t["points"]
                ],
            )
            for t in result["tables"]
        ],
    )


def _csv_rows(result):
    for table in result["tables"]:
        for point in table["points"]:
            values = {
                k: v
                for k, v in point.items()
                if k not in ("per_drop", "statistics", "data_symbol_statistics")
            }
            statistics = point["statistics"]
            uncertainty = statistics["aggregate_uncertainty"]
            interval = uncertainty["bootstrap_ci_95_linear"] or [None, None]
            decibels = uncertainty["bootstrap_ci_95_db"] or [None, None]
            statistics_columns = dict(
                aggregate_nmse_linear=statistics["aggregate_nmse_linear"],
                aggregate_nmse_db=statistics["aggregate_nmse_db"],
                status=statistics["status"],
                per_drop_nmse_mean_linear=statistics["per_drop_nmse_linear"]["mean"],
                per_drop_nmse_sample_variance=statistics["per_drop_nmse_linear"][
                    "sample_variance"
                ],
                aggregate_nmse_delta_method_sem=uncertainty["delta_method_sem_linear"],
                aggregate_nmse_relative_sem=uncertainty["relative_sem"],
                aggregate_nmse_ci_95_lower_linear=interval[0],
                aggregate_nmse_ci_95_upper_linear=interval[1],
                aggregate_nmse_ci_95_lower_db=decibels[0],
                aggregate_nmse_ci_95_upper_db=decibels[1],
                projected_sample_count_for_target_relative_sem=uncertainty[
                    "projected_sample_count_for_target_relative_sem"
                ],
            )
            if "data_symbol_statistics" in point:
                statistics_columns.update(
                    data_nmse_linear=point["data_symbol_statistics"][
                        "aggregate_nmse_linear"
                    ],
                    data_nmse_db=point["data_symbol_statistics"]["aggregate_nmse_db"],
                )
            yield dict(
                row_kind="aggregate",
                **table["coordinates"],
                **values,
                **statistics_columns,
            )


def _write_csv(result, path):
    # CSV is always the same compact aggregate table, including for streamed
    # assembly. Every raw drop remains available in the canonical JSON archive.
    rows = list(_csv_rows(result))
    names = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def _check_archive_identity(path: Path, identity: str) -> None:
    if not path.exists():
        return
    # Both canonical writers put the manifest first. Bound this inspection so
    # streamed assembly never reloads the potentially large raw-drop archive.
    with path.open(encoding="utf-8") as stream:
        prefix = stream.read(1024 * 1024)
    start = re.match(r'\s*\{\s*"manifest"\s*:\s*', prefix)
    if start is None:
        raise ValueError("existing archive identity requires a leading manifest")
    try:
        manifest, _ = json.JSONDecoder(parse_constant=_reject_constant).raw_decode(
            prefix, start.end()
        )
        _validate_manifest(manifest)
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("existing archive identity cannot be validated") from error
    if manifest["identity"] != identity:
        raise ValueError("summary and existing full archive identity mismatch")


def write_results(
    result: dict[str, Any], output_dir: Path | str, *, overwrite=False, summary=False
) -> dict[str, Path]:
    """Validate and stage canonical JSON, aggregate CSV and shared PNG/SVG plots.

    An explicitly marked summary writes summary.json plus rendered artifacts;
    it never masquerades as a complete results.json archive.
    """
    from .plotting import plot_results

    validate_result(result, summary=summary)
    names = (
        ("summary.json", "results.csv", "nmse.png", "nmse.svg")
        if summary
        else ARTIFACT_NAMES
    )
    with publication_reservation(output_dir, names, overwrite=overwrite) as directory:
        if summary:
            _check_archive_identity(
                directory / "results.json", result["manifest"]["identity"]
            )
        with tempfile.TemporaryDirectory(prefix=".chest-", dir=directory) as temporary:
            staged = Path(temporary)
            compact = result if summary else _summary(result)
            atomic_json(staged / "summary.json", compact)
            if not summary:
                atomic_json(
                    staged / "results.json", {"manifest": result["manifest"], **result}
                )
            _write_csv(compact, staged / "results.csv")
            plot_results(compact, staged, summary=True)
            for name in names:
                os.replace(staged / name, directory / name)
    paths = dict(
        summary=directory / "summary.json",
        csv=directory / "results.csv",
        png=directory / "nmse.png",
        svg=directory / "nmse.svg",
    )
    if not summary:
        paths["json"] = directory / "results.json"
    return paths


def _write_tables(stream, config, chunks):
    summaries, profiles = [], {}
    first = True
    for group in config.groups():
        records = []
        for checkpoint in chunks(group):
            records.extend(checkpoint["rows"])
            if (
                group.name in profiles
                and profiles[group.name] != checkpoint["profiles"]
            ):
                raise ValueError("checkpoint receiver profiles changed within group")
            profiles[group.name] = checkpoint["profiles"]
        for table in aggregate_group(records, config):
            if not first:
                stream.write(",")
            json.dump(table, stream, allow_nan=False, separators=(",", ":"))
            first = False
            summaries.append(
                dict(
                    coordinates=table["coordinates"],
                    points=[
                        {k: v for k, v in point.items() if k != "per_drop"}
                        for point in table["points"]
                    ],
                )
            )
    actual = {canonical(t["coordinates"]) for t in summaries}
    if actual != {canonical(c) for c in config.curve_coordinates()} or len(
        summaries
    ) != len(actual):
        raise ValueError("assembled curve coverage mismatch")
    return summaries, profiles


def _write_channel_drops(stream, config, chunks):
    for index, group in enumerate(config.groups()):
        if index:
            stream.write(",")
        stream.write(json.dumps(group.name) + ":[")
        first = True
        for checkpoint in chunks(group):
            for metadata in checkpoint["metadata"]:
                if not first:
                    stream.write(",")
                json.dump(metadata, stream, allow_nan=False, separators=(",", ":"))
                first = False
        stream.write("]")


def assemble_results(
    root: Path, config: CampaignConfig, manifest: dict[str, Any], chunk_size: int
) -> dict[str, Path]:
    """Assemble while the campaign caller owns root's publication reservation.

    Memory is bounded by one compatible group plus its aggregate summaries.
    Checkpoints are checked again while streaming channel provenance, so a
    changed checkpoint prevents the staged set from being published.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    def chunks(group):
        for start in range(0, config.drops, chunk_size):
            stop = min(start + chunk_size, config.drops)
            yield read_checkpoint(
                checkpoint_path(root, group, start, stop),
                config,
                group,
                start,
                stop,
                manifest["identity"],
            )

    from .runtime_export import (
        FILENAMES,
        build_runtime_export,
        runtime_eligible,
        source_checksum,
    )

    runtime_name = None
    with tempfile.TemporaryDirectory(prefix=".chest-assemble-", dir=root) as temporary:
        staged = Path(temporary)
        with (staged / "results.json").open("w", encoding="utf-8") as stream:
            stream.write('{"manifest":')
            json.dump(manifest, stream, allow_nan=False)
            stream.write(',"tables":[')
            summaries, profiles = _write_tables(stream, config, chunks)
            stream.write('],"profiles":')
            json.dump(profiles, stream, allow_nan=False, separators=(",", ":"))
            stream.write(',"channel_drops":{')
            _write_channel_drops(stream, config, chunks)
            stream.write("}}\n")
        compact = dict(
            manifest=manifest, tables=summaries, profiles=profiles, summary_only=True
        )
        # The same publisher renders either an in-memory archive or this compact
        # summary. Its reservation is on the isolated staging directory.
        write_results(compact, staged, summary=True)
        names = ARTIFACT_NAMES
        if runtime_eligible(config):
            runtime = build_runtime_export(
                compact, source_sha256=source_checksum(staged / "results.json")
            )
            runtime_name = FILENAMES[runtime["condition_profile"]]
            atomic_json(staged / runtime_name, json.loads(canonical(runtime)))
            names = (*names, runtime_name)
        for name in names:
            os.replace(staged / name, root / name)
    paths = dict(
        zip(
            ("json", "summary", "csv", "png", "svg"),
            (root / name for name in ARTIFACT_NAMES),
            strict=True,
        )
    )
    if runtime_name is not None:
        paths["runtime"] = root / runtime_name
    return paths
