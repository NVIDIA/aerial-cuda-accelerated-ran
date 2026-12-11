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

"""Prepare cubb_gpu_test_bench YAMLs from all generated SLS cell/slot TVs from an existing template."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

_CHANNELS = ("PDSCH", "PUSCH", "SRS", "DLBFW", "ULBFW")


def _record_identity(record: object) -> tuple[str, int, int]:
    """Validate source identities and the public slot index at the manifest boundary."""
    if not isinstance(record, dict) or record.get("channel") not in {
        c.lower() for c in _CHANNELS
    }:
        raise ValueError("unsupported channel in generation record")
    for key in ("source_cell", "source_slot"):
        if type(record.get(key)) is not int or record[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    slot = record.get("absolute_slot", record["source_slot"] - 1)
    if type(slot) is not int or slot != record["source_slot"] - 1:
        raise ValueError("absolute_slot must match the zero-based source slot")
    return record["channel"], record["source_cell"], slot


def _input_path(tv_root: Path, record: dict[str, Any]) -> Path:
    """Select a single existing gNB CUPHY file confined to the TV root."""
    artifacts = record.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("generation record must contain artifact paths")
    paths = []
    root = tv_root.resolve()
    for artifact in artifacts:
        relative = artifact.get("path") if isinstance(artifact, dict) else None
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
        ):
            raise ValueError("artifact path must be a nonempty relative path")
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"artifact path escapes TV root: {relative}")
        if "_gNB_CUPHY" in path.name:
            paths.append(path)
    if len(paths) != 1:
        raise ValueError("expected one gNB channel TV per generation record")
    if not paths[0].is_file():
        raise FileNotFoundError(paths[0])
    return paths[0]


def _read_records(tv_root: Path) -> list[dict[str, Any]]:
    """Read and validate completed artifact records without an LLS installation."""
    manifest = json.loads((tv_root / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("generation manifest must be an object")
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("generation manifest must contain nonempty records")
    owners: dict[Path, tuple[str, int, int]] = {}
    for record in records:
        identity = _record_identity(record)
        path = _input_path(tv_root, record)
        if path in owners and owners[path] != identity:
            raise ValueError(
                "one gNB TV path cannot be reused by different source cases"
            )
        owners[path] = identity
    return records


def _vector_paths(folder: Path, channel: str, values: object) -> list[str]:
    """Resolve inherited vector filenames within their configured folder."""
    values = [values] if isinstance(values, str) else values
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"invalid vector_files list for {channel}")
    paths = []
    for value in values:
        path = Path(value)
        if path.is_absolute():
            raise ValueError(
                f"vector_files entry must be relative for {channel}: {value}"
            )
        candidate = (folder / path).resolve()
        if not candidate.is_relative_to(folder):
            raise ValueError(
                f"vector_files entry escapes testvectors_folder for {channel}: {value}"
            )
        paths.append(str(candidate))
    return paths


def _template(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Preserve the template while making inherited vector paths independent of cwd."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("config"), dict):
        raise TypeError("template must be a measure YAML with a config mapping")
    config = document["config"]
    if not isinstance(config.get("usecase"), str) or not config["usecase"]:
        raise ValueError("template config.usecase must be explicitly set")
    vectors = config.get("vector_files")
    if not isinstance(vectors, dict):
        raise TypeError("template config.vector_files must be a mapping")
    folder = config.get("vectors", config.get("testvectors_folder"))
    if not isinstance(folder, str) or not Path(folder).is_absolute():
        raise ValueError("template testvectors_folder must be an absolute path")
    base = Path(folder).resolve()
    for channel, values in vectors.items():
        vectors[channel] = _vector_paths(base, channel, values)
    # Existing JSON selectors would override the newly supplied vector_files.
    for key in ("config", "uc", "config_inline", "uc_inline", "vectors"):
        config.pop(key, None)
        if key != "config":
            document.pop(key, None)
    config["testvectors_folder"] = "/"
    return document, config


def _cases(
    tv_root: Path, slots: list[int] | None
) -> tuple[list[int], dict[tuple[int, int], dict[str, str]]]:
    """Keep the full manifest cell set while selecting scoped gNB TV paths."""
    records = _read_records(tv_root)
    cells, expected = _declared_selection(tv_root)
    _validate_completed_cases(records, expected)
    selected_slots = {s for _, s in expected} if slots is None else set(slots)
    if not selected_slots or selected_slots - {s for _, s in expected}:
        raise ValueError("requested slots are absent from the generation manifest")
    cases: dict[tuple[int, int], dict[str, str]] = {}
    for record in records:
        channel, cell, slot = _record_identity(record)
        if slot not in selected_slots:
            continue
        channels = cases.setdefault((cell, slot), {})
        channels[channel.upper()] = str(_input_path(tv_root, record))
    return cells, cases


def _declared_ids(values: object, name: str, minimum: int) -> list[int]:
    """Validate declared coordinates before assembling the expected workload."""
    if (
        not isinstance(values, list)
        or not values
        or any(type(v) is not int or v < minimum for v in values)
    ):
        raise ValueError(f"generation manifest must declare {name}")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate declared {name}")
    return sorted(values)


def _declared_selection(tv_root: Path) -> tuple[list[int], set[tuple[int, int]]]:
    """Read expected identities independently of completed generation records."""
    manifest = json.loads((tv_root / "summary.json").read_text(encoding="utf-8"))
    cells = _declared_ids(manifest.get("source_cells"), "source_cells", 1)
    declared_slots = _declared_ids(manifest.get("slot_indices"), "slot_indices", 0)
    selection = manifest.get(
        "selected_cell_slots",
        [{"source_cell": c, "absolute_slot": s} for c in cells for s in declared_slots],
    )
    expected = {(entry["source_cell"], entry["absolute_slot"]) for entry in selection}
    if not expected or any(
        c not in cells or s not in declared_slots for c, s in expected
    ):
        raise ValueError("invalid declared cell/slot selection")
    if "status" in manifest and manifest["status"] != "complete":
        raise ValueError(
            "generation is incomplete; finish all selected cases before preparing YAML"
        )
    return cells, expected


def _validate_completed_cases(
    records: list[dict[str, Any]], expected: set[tuple[int, int]]
) -> None:
    """Reject partial workloads even if surviving records form complete cells."""
    actual: dict[tuple[int, int], set[str]] = {}
    for record in records:
        channel, cell, slot = _record_identity(record)
        channels = actual.setdefault((cell, slot), set())
        if channel.upper() in channels:
            raise ValueError(f"duplicate {channel} TV for cell {cell}, slot {slot}")
        channels.add(channel.upper())
    if set(actual) != expected:
        raise ValueError("not all source cells and declared slots have TVs")
    if any(channels != set(_CHANNELS) for channels in actual.values()):
        raise ValueError(
            "all five generated channels are required for each declared cell/slot"
        )


def _group_slots(
    cells: list[int],
    cases: dict[tuple[int, int], dict[str, str]],
) -> dict[int, dict[str, list[str]]]:
    """Require all source cells at every selected slot, keeping channel cell order aligned."""
    slots = sorted({slot for _, slot in cases})
    grouped = {}
    for slot in slots:
        if any((cell, slot) not in cases for cell in cells):
            raise ValueError(f"not all source cells have TVs at slot {slot}")
        grouped[slot] = {
            channel: [cases[cell, slot][channel] for cell in cells]
            for channel in _CHANNELS
        }
    return grouped


def _pool_slots(grouped: dict[int, dict[str, list[str]]]) -> dict[str, list[str]]:
    """Keep identical slot-major, cell-minor order across all channel TV lists."""
    return {
        channel: [path for slot in sorted(grouped) for path in grouped[slot][channel]]
        for channel in _CHANNELS
    }


def _template_path(args: argparse.Namespace) -> Path:
    """Resolve either a template path or a numbered SDK benchmark case."""
    if args.template is not None:
        return args.template.resolve()
    path = args.case_dir.resolve() / f"cubb_gpu_test_config_{args.case}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"cubb_gpu_test_bench case template not found: {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    """Write inherited cubb_gpu_test_bench configs without launching the benchmark.

    Args:
        argv: Command-line arguments, or None to read sys.argv.

    Returns:
        Zero after writing the selected layout and its source mapping.

    Raises:
        ValueError: The template or generated manifest is incompatible.
        TypeError: A template or manifest mapping has an invalid type.
        FileExistsError: The output directory already exists.
        FileNotFoundError: A numbered case template or an input TV is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--template", type=Path)
    source.add_argument(
        "--case", type=int, help="Numbered SDK template, for example 80001"
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "cicd_cases",
        help="Directory containing cubb_gpu_test_config_<case>.yaml",
    )
    parser.add_argument("--tv-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--slots", type=int, nargs="+")
    parser.add_argument(
        "--layout",
        choices=["pooled", "per-slot"],
        default="pooled",
        help="Pool all cell/slot TVs under each channel key, or write one YAML per slot",
    )
    args = parser.parse_args(argv)
    template = _template_path(args)
    document, _ = _template(template)
    cells, cases = _cases(args.tv_root.resolve(), args.slots)
    grouped = _group_slots(cells, cases)
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError(
            "choose a fresh cubb_gpu_test_bench config output directory"
        )
    output.mkdir(parents=True)
    suite = {
        "template": str(template),
        "source_cells": cells,
        "slot_index_base": 0,
        "layout": args.layout,
        "entries": [
            {"source_cell": cell, "absolute_slot": slot}
            for slot in sorted(grouped)
            for cell in cells
        ],
        "runs": [],
    }
    batches = (
        {"cubb_gpu_test_bench.yaml": _pool_slots(grouped)}
        if args.layout == "pooled"
        else {
            f"slot_{slot}.yaml": channels for slot, channels in sorted(grouped.items())
        }
    )
    for name, channels in batches.items():
        inherited = deepcopy(document)
        config = inherited["config"]
        config["vector_files"].update(channels)
        # Each TV-list entry becomes one benchmark cell, including pooled source slots.
        count = len(channels["PDSCH"])
        config.update(start=count, cap=count, step_size=1)
        target = output / name
        target.write_text(
            "# Generated from an existing cubb_gpu_test_bench measure YAML.\n"
            "# TV lists select benchmark cells; inherited TDD workload timing.\n"
            + yaml.safe_dump(inherited, sort_keys=False),
            encoding="utf-8",
        )
        suite["runs"].append({"yaml": target.name, "benchmark_cells": count})
        print(target)
    (output / "suite.json").write_text(
        json.dumps(suite, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
