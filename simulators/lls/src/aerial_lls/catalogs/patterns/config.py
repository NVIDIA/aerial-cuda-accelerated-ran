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

"""Runtime configuration and execution catalog for PERF patterns."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real
from pathlib import Path
from typing import Any
from typing import Literal as Literal

import yaml

from aerial_lls.project_paths import PERF_PATTERN_ROOT

PERF_PATTERN_CONFIG_SCHEMA = "lls.perf-pattern.config.v1"
_SYMBOLIC_CASE_SETS = frozenset({"full", "compact", "selected"})
_CHANNELS = ("DLMIX", "ULMIX", "BFW")


@dataclass(frozen=True, slots=True)
class PerfPatternConfig:
    """One fully resolved entry from the shared PERF-pattern registry."""

    pattern_id: str
    pattern_number: float
    description: str
    genperf: bool
    base_tv_only: bool
    poc2_pattern: bool
    dlmix_command: str
    ulmix_command: str
    bfw_command: str
    document: Mapping[str, Any]
    schema: str = PERF_PATTERN_CONFIG_SCHEMA

    @property
    def executable_tv_pattern(self) -> bool:
        return self.genperf

    def command(self, channel: str) -> str:
        name = str(channel).upper()
        if name == "DLMIX":
            return self.dlmix_command
        if name == "ULMIX":
            return self.ulmix_command
        if name == "BFW":
            return self.bfw_command
        raise ValueError(f"unsupported PERF-pattern channel {channel!r}")

    def to_document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pattern_id": self.pattern_id,
            "pattern_number": self.pattern_number,
            "executable_tv_pattern": self.executable_tv_pattern,
            "commands": {
                "dlmix": self.dlmix_command,
                "ulmix": self.ulmix_command,
                "bfw": self.bfw_command,
            },
            "resolved": dict(self.document),
        }

    def to_yaml(self, path: Path | str) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            yaml.safe_dump(self.to_document(), sort_keys=False),
            encoding="utf-8",
        )
        return destination


@lru_cache(maxsize=1)
def _catalog() -> dict[str, Any]:
    root = PERF_PATTERN_ROOT
    helper = yaml.safe_load(
        (root / "perf_pattern_helper.yaml").read_text(encoding="utf-8")
    )
    patterns = list(helper.get("patterns", ()) or ())
    for filename in helper.get("pattern_files", ()) or ():
        document = yaml.safe_load((root / str(filename)).read_text(encoding="utf-8"))
        patterns.extend((document or {}).get("patterns", ()) or ())
    patterns.sort(key=lambda entry: float(entry.get("pattern", float("inf"))))
    catalog = dict(helper)
    catalog["patterns"] = patterns
    catalog["compact_patterns"] = helper["genperf"]["compact_patterns"]
    return catalog


@lru_cache(maxsize=1)
def _entries() -> tuple[Mapping[str, Any], ...]:
    return tuple(_catalog()["patterns"])


def _pattern_number(value: object) -> float | None:
    text = str(value).strip()
    match = re.fullmatch(r"(\d+)([a-fA-F])", text)
    if match:
        return float(match.group(1)) + (ord(match.group(2).lower()) - 96) / 10
    try:
        return float(text)
    except ValueError:
        return None


def _entry(pattern_id: object) -> Mapping[str, Any]:
    text = str(pattern_id).strip()
    for item in _entries():
        if str(item["id"]).lower() == text.lower():
            return item
    number = _pattern_number(text)
    if number is not None:
        for item in _entries():
            if abs(float(item["pattern"]) - number) < 1e-9:
                return item
    raise ValueError(f"PERF pattern {text!r} is not configured")


def _range_entries(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, Mapping) and "tvs" in value:
        value = value["tvs"]
    if isinstance(value, list):
        if not value:
            return []
        if len(value) == 2 and all(isinstance(item, Real) for item in value):
            return [value]
        return value
    return [value]


def _range_value(entry: object) -> object:
    if not isinstance(entry, Mapping):
        return entry
    for field in ("main", "additional", "tv", "range"):
        if field in entry:
            return entry[field]
    return None


def _range_expression(value: object) -> str:
    parts: list[str] = []
    for entry in _range_entries(value):
        row = _range_value(entry)
        if not isinstance(row, list):
            row = [row]
        if len(row) == 1:
            parts.append(f"{float(row[0]):.10g}")
        elif len(row) == 2:
            start, end = map(float, row)
            parts.append(
                f"{start:.10g}" if start == end else f"{start:.10g}:{end:.10g}"
            )
        else:
            raise ValueError("PERF-pattern ranges must be scalars or [start, end]")
    return f"[{' '.join(parts)}]" if parts else ""


def _command(entry: Mapping[str, Any], channel: str) -> str:
    value = (entry.get("ranges") or {}).get(channel)
    if value is None:
        return ""
    expression = value.get("command_expr") if isinstance(value, Mapping) else None
    if expression is None:
        expression = _range_expression(value)
    if not expression:
        return ""
    function = {
        "DLMIX": "testCompGenTV_dlmix",
        "ULMIX": "testCompGenTV_ulmix",
        "BFW": "testCompGenTV_bfw",
    }[channel]
    argument = (entry.get("command_args") or {}).get(channel)
    if argument is None:
        return f"{function}({expression})"
    return f"{function}({expression}, '{argument}')"


@lru_cache(maxsize=1)
def configured_perf_pattern_ids() -> tuple[str, ...]:
    """Return every pattern defined by the packaged authored registry."""

    return tuple(str(entry["id"]) for entry in _entries())


@lru_cache(maxsize=1)
def configurable_genperf_pattern_ids() -> tuple[str, ...]:
    """Return all entries selected by LLS ``genPerfPattern('full')``."""

    return tuple(
        str(entry["id"]) for entry in _entries() if bool(entry.get("genperf", False))
    )


def executable_perf_pattern_ids() -> tuple[str, ...]:
    """Return every packaged authored pattern selected for GenPERF."""

    return configurable_genperf_pattern_ids()


@lru_cache(maxsize=None)
def resolve_perf_pattern(pattern_id: object) -> PerfPatternConfig:
    """Resolve any defined pattern, including configuration-only patterns."""

    entry = _entry(pattern_id)
    return PerfPatternConfig(
        pattern_id=str(entry["id"]),
        pattern_number=float(entry["pattern"]),
        description=str(entry.get("description", "")),
        genperf=bool(entry.get("genperf", False)),
        base_tv_only=bool(entry.get("base_tv_only", False)),
        poc2_pattern="pattern_type" in entry,
        dlmix_command=_command(entry, "DLMIX"),
        ulmix_command=_command(entry, "ULMIX"),
        bfw_command=_command(entry, "BFW"),
        document=entry,
    )


def _tokens(case_set: object) -> tuple[object, ...]:
    if isinstance(case_set, (str, Real)) and not isinstance(case_set, bool):
        return (case_set,)
    if isinstance(case_set, Sequence):
        return tuple(case_set)
    raise TypeError("PERF-pattern case set must be symbolic or a numeric/id sequence")


def select_configurable_perf_patterns(case_set: object = "full") -> tuple[str, ...]:
    """Resolve configuration selectors without imposing the TV policy."""

    tokens = _tokens(case_set)
    if len(tokens) == 1 and isinstance(tokens[0], str):
        symbolic = tokens[0].lower()
        if symbolic == "full":
            return configurable_genperf_pattern_ids()
        if symbolic in {"compact", "selected"}:
            return tuple(str(value) for value in _catalog()["compact_patterns"])
    if any(
        isinstance(token, str) and token.lower() in _SYMBOLIC_CASE_SETS
        for token in tokens
    ):
        raise ValueError("symbolic PERF-pattern selectors cannot be combined")
    selected = tuple(resolve_perf_pattern(token).pattern_id for token in tokens)
    if len(selected) != len(set(selected)):
        raise ValueError("PERF-pattern selection must contain unique patterns")
    return selected


def select_executable_perf_patterns(case_set: object = "full") -> tuple[str, ...]:
    """Resolve executable patterns from the packaged authored registry."""

    return select_configurable_perf_patterns(case_set)


def configured_pattern_tv_case_ids(pattern_id: object, channel: str) -> tuple[int, ...]:
    """Expand authored TV ranges for configuration and command inspection."""

    config = resolve_perf_pattern(pattern_id)
    name = str(channel).upper()
    if name not in _CHANNELS:
        raise ValueError(f"unsupported PERF-pattern channel {channel!r}")
    value = (config.document.get("ranges") or {}).get(name)
    case_ids: list[int] = []
    for item in _range_entries(value):
        row = _range_value(item)
        values = row if isinstance(row, list) else [row]
        if len(values) == 1:
            case_ids.append(int(values[0]))
        elif len(values) == 2:
            case_ids.extend(range(int(values[0]), int(values[1]) + 1))
        else:
            raise ValueError("PERF-pattern ranges must be scalars or [start, end]")
    return tuple(dict.fromkeys(case_ids))


def executable_pattern_tv_case_ids(pattern_id: object, channel: str) -> tuple[int, ...]:
    """Expand TVs only after enforcing the native execution boundary."""

    selected = select_executable_perf_patterns((pattern_id,))
    return configured_pattern_tv_case_ids(selected[0], channel)


def _perf_pattern_tv_entry_rows(
    entry: Mapping[str, Any],
    name: str,
) -> Iterable[tuple[float | int, ...]]:
    """Yield selected channel rows using the pattern's existing cell defaults."""
    side = (entry.get("ranges") or {}).get(name.upper())
    if side is None:
        return
    defaults = {
        field: side.get(field, entry.get(field))
        if isinstance(side, Mapping)
        else entry.get(field)
        for field in ("config_cells", "full_cells", "compact_cells")
    }
    ranges = side.get("tvs", side) if isinstance(side, Mapping) else side
    for range_entry in _range_entries(ranges):
        row = _resolve_perf_pattern_tv_range(entry, defaults, range_entry)
        if row is not None:
            yield row


def _resolve_perf_pattern_tv_range(
    entry: Mapping[str, Any],
    defaults: Mapping[str, Any],
    range_entry: object,
) -> tuple[float | int, ...] | None:
    """Resolve one range and its cell defaults without table-wide side effects."""
    include = True
    config_cells = defaults["config_cells"]
    full_cells = defaults["full_cells"]
    compact_cells = defaults["compact_cells"]
    has_config_override = False
    if isinstance(range_entry, Mapping):
        include = bool(range_entry.get("include_in_table", True))
        if "config_cells" in range_entry:
            config_cells = range_entry["config_cells"]
            has_config_override = True
        full_cells = range_entry.get("full_cells", full_cells)
        compact_cells = range_entry.get("compact_cells", compact_cells)
    if not include or config_cells is None:
        return
    if compact_cells is None and full_cells is not None:
        compact_cells = full_cells
    if compact_cells is None:
        return
    value = _range_value(range_entry)
    if value is None and isinstance(range_entry, Mapping):
        if "start_tv" in range_entry and "end_tv" in range_entry:
            value = [range_entry["start_tv"], range_entry["end_tv"]]
    values = value if isinstance(value, list) else [value]
    (start_tv, end_tv) = (int(values[0]), int(values[-1]))
    config_value = int(config_cells)
    full_value = config_value if full_cells is None else int(full_cells)
    compact_value = int(compact_cells)
    if start_tv == end_tv and (not has_config_override):
        config_value = 1
        full_value = min(full_value, 1)
        compact_value = min(compact_value, 1)
    row = (
        float(entry["pattern"]),
        start_tv,
        end_tv,
        config_value,
        compact_value,
        full_value,
    )
    return row


def perf_pattern_tv_table(
    channel: str,
) -> tuple[
    tuple[tuple[float | int, ...], ...],
    tuple[int, ...],
    Mapping[str, int],
    tuple[int, ...],
]:
    """Translate MATLAB ``perfPatternTvYaml('tv_table', channel)`` live."""

    name = str(channel).lower()
    catalog = _catalog()
    if name not in {"dlmix", "ulmix"}:
        raise ValueError(f"unsupported PERF-pattern TV channel {channel!r}")
    rows: list[tuple[float | int, ...]] = []
    seen: set[tuple[float | int, ...]] = set()
    for entry in _entries():
        for row in _perf_pattern_tv_entry_rows(entry, name):
            key = row[1:]
            if key not in seen:
                seen.add(key)
                rows.append(row)
    channel_config = catalog[name]
    ranges = {
        "selected_high": int(channel_config["tc_ranges"]["selected_high"]),
        "full_high": int(channel_config["tc_ranges"]["full_high"]),
    }
    return (
        tuple(rows),
        tuple(int(value) for value in channel_config["compact_gpu_tvs"]),
        ranges,
        tuple(int(value) for value in channel_config.get("full_gpu_tvs", ())),
    )


def write_perf_pattern_configs(
    pattern_ids: Iterable[object],
    output_root: Path | str,
) -> tuple[Path, ...]:
    """Export resolved configurations for any defined PERF patterns."""

    root = Path(output_root)
    paths = []
    for pattern_id in pattern_ids:
        config = resolve_perf_pattern(pattern_id)
        paths.append(
            config.to_yaml(root / f"Cfg_PERF_PATTERN_{config.pattern_id}.yaml")
        )
    return tuple(paths)


__all__ = [
    "PERF_PATTERN_CONFIG_SCHEMA",
    "PerfPatternConfig",
    "configurable_genperf_pattern_ids",
    "configured_pattern_tv_case_ids",
    "configured_perf_pattern_ids",
    "executable_pattern_tv_case_ids",
    "executable_perf_pattern_ids",
    "perf_pattern_tv_table",
    "resolve_perf_pattern",
    "select_configurable_perf_patterns",
    "select_executable_perf_patterns",
    "write_perf_pattern_configs",
]
