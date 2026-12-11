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

"""Table-driven, real-time ULMIX configuration resolution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml

from aerial_lls.artifacts.serialization.hdf5_write_nv import write_artifact_text
from aerial_lls.catalogs.mixed_authoring import (
    MixedAuthoredCase,
    clear_mixed_resolution_cache,
    mixed_authored_case,
)
from aerial_lls.catalogs.mixed_uplink.config_catalog import CFG, CFG_FIELD_NAMES
from aerial_lls.catalogs.patterns import (
    executable_pattern_tv_case_ids,
    perf_pattern_tv_table,
)
from aerial_lls.interop.matlab.structure import MatlabStruct
from aerial_lls.runtime import ConfigurationProvenance, ResolvedGentvConfiguration

ULMIX_CONFIG_SCHEMA = "lls.ulmix.config.v1"
ULMIX_TV_MIN_CASE = 500
ULMIX_TV_MAX_CASE_EXCLUSIVE = 1000


def _inclusive(start: int, stop: int) -> set[int]:
    return set(range(start, stop + 1))


_COMPACT_NON_PERF_CASES = frozenset(
    _inclusive(508, 519)
    | _inclusive(530, 547)
    | _inclusive(550, 590)
    | {
        603,
        605,
        606,
        607,
        608,
        609,
        610,
        611,
        636,
        637,
        644,
        645,
        660,
        661,
        3840,
        6996,
    }
    | _inclusive(612, 630)
    | _inclusive(652, 658)
    | _inclusive(700, 879)
    | _inclusive(3920, 3941)
    | _inclusive(4300, 4336)
    | _inclusive(20000, 29999)
)
_BYPASS_CASES = frozenset(
    {
        743,
        763,
        783,
        803,
        823,
        843,
        863,
        21523,
        21563,
        21583,
        21603,
        21623,
        21640,
        21641,
        21642,
        21643,
        21653,
        21663,
        21673,
        21693,
        21713,
        21723,
        21733,
        21734,
        21735,
        21743,
        21753,
        21763,
        21772,
        21773,
    }
    | set(range(21203, 21384, 20))
    | set(range(21423, 21494, 10))
    | _inclusive(4791, 4805)
    | _inclusive(4836, 4850)
    | _inclusive(5461, 5475)
    | _inclusive(5581, 5595)
    | _inclusive(5731, 5745)
    | _inclusive(5851, 5865)
    | set(range(21793, 21904, 10))
)
_NEGATIVE_CASES = frozenset({605, 606, 607, 608, 609, 610, 611, 3840, 6996})


@lru_cache(maxsize=1)
def _compact_perf_case_sets() -> tuple[frozenset[int], frozenset[int]]:
    """Translate MATLAB's compact PERF and FAPI-only table projections."""

    rows, compact_gpu_tvs, _ranges, _full_gpu_tvs = perf_pattern_tv_table("ulmix")
    compact: set[int] = set()
    fapi_only: set[int] = set()
    for _pattern, start, stop, config_cells, compact_cells, _full_cells in rows:
        first = int(start)
        last = int(stop)
        stride = int(config_cells)
        keep = int(compact_cells)
        if stride <= 0 or keep < 0 or keep > stride:
            raise ValueError("invalid ULMIX PERF-pattern compact-cell row")
        if (last - first + 1) % stride:
            raise ValueError("ULMIX PERF-pattern range is not config-cell aligned")
        for base in range(first, last + 1, stride):
            compact.update(range(base, base + keep))
        row_cases = set(range(first, last + 1))
        row_cuphy_cases = set(range(first, last + 1, stride))
        fapi_only.update(row_cases - row_cuphy_cases)
    compact_gpu = {int(value) for value in compact_gpu_tvs}
    return frozenset(compact | compact_gpu), frozenset(fapi_only - compact_gpu)


@lru_cache(maxsize=1)
def compact_ulmix_case_ids() -> tuple[int, ...]:
    """Return MATLAB ``testCompGenTV_ulmix('compact')`` CFG rows."""

    compact_perf, _fapi_only = _compact_perf_case_sets()
    selected = (_COMPACT_NON_PERF_CASES | compact_perf) - _BYPASS_CASES
    return tuple(
        case_id for case_id in configured_ulmix_case_ids() if case_id in selected
    )


@lru_cache(maxsize=1)
def compact_ulmix_fapi_only_case_ids() -> tuple[int, ...]:
    """Return compact cases for which MATLAB suppresses the cuPHY TV."""

    _compact_perf, fapi_only = _compact_perf_case_sets()
    selected = set(compact_ulmix_case_ids())
    return tuple(
        case_id
        for case_id in configured_ulmix_case_ids()
        if case_id in selected and case_id in (fapi_only | _NEGATIVE_CASES)
    )


@lru_cache(maxsize=1)
def full_ulmix_case_ids() -> tuple[int, ...]:
    """Return MATLAB's full selector intersected with authored CFG rows."""

    rows, compact_gpu, ranges, full_gpu = perf_pattern_tv_table("ulmix")
    perf_range: set[int] = set()
    perf_keep: set[int] = set()
    for _pattern, start, stop, config_cells, _compact_cells, full_cells in rows:
        first, last, stride, keep = map(int, (start, stop, config_cells, full_cells))
        if stride <= 0 or not 0 <= keep <= stride or (last - first + 1) % stride:
            raise ValueError("invalid ULMIX PERF-pattern full-cell row")
        perf_range.update(range(first, last + 1))
        for base in range(first, last + 1, stride):
            perf_keep.update(range(base, base + keep))
    selected = (
        set(range(500, 1000))
        | set(range(1000, int(ranges["full_high"]) + 1))
        | set(range(20000, 30000))
    ) - perf_range
    selected.update(perf_keep)
    selected.update(map(int, compact_gpu))
    selected.update(map(int, full_gpu))
    return tuple(
        case_id
        for case_id in configured_ulmix_case_ids()
        if case_id in selected and case_id not in _BYPASS_CASES
    )


@lru_cache(maxsize=1)
def full_ulmix_fapi_only_case_ids() -> tuple[int, ...]:
    """Return full-set rows for which MATLAB emits FAPI but no cuPHY TV."""

    _rows, _compact_gpu, _ranges, full_gpu = perf_pattern_tv_table("ulmix")
    _compact_perf, compact_fapi_only = _compact_perf_case_sets()
    fapi_only = compact_fapi_only | _NEGATIVE_CASES | set(map(int, full_gpu))
    return tuple(case_id for case_id in full_ulmix_case_ids() if case_id in fapi_only)


@dataclass(frozen=True, slots=True)
class UlMixTableRow:
    """One authored/expanded LLS ULMIX CFG row."""

    case_id: int
    slot_index: int
    cell_config: int
    prach_configs: tuple[int, ...]
    pucch_configs: tuple[int, ...]
    pusch_configs: tuple[int, ...]
    srs_configs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class UlMixResolvedConfig:
    """Resolved ULMIX authoring state before numerical plan construction."""

    case_id: int
    row: UlMixTableRow
    authored: MixedAuthoredCase[UlMixTableRow]
    resolution: ResolvedGentvConfiguration[MatlabStruct]
    schema: str = ULMIX_CONFIG_SCHEMA

    @property
    def system(self) -> MatlabStruct:
        return self.resolution.value

    @property
    def provenance(self) -> ConfigurationProvenance:
        return self.resolution.provenance

    @property
    def allocation_counts(self) -> tuple[tuple[str, int], ...]:
        allocation = self.system.testAlloc
        return tuple(
            (name, int(getattr(allocation, name, 0)))
            for name in ("prach", "pucch", "pusch", "srs")
        )

    @property
    def executable_tv_case(self) -> bool:
        return ULMIX_TV_MIN_CASE <= self.case_id < ULMIX_TV_MAX_CASE_EXCLUSIVE

    @property
    def pattern_103_tv_case(self) -> bool:
        return self.case_id in set(executable_pattern_tv_case_ids(103, "ulmix"))

    @property
    def pattern_107_tv_case(self) -> bool:
        return self.case_id in set(executable_pattern_tv_case_ids(107, "ulmix"))

    def to_document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "case_id": self.case_id,
            "cfg_row": {
                "slot_index": self.row.slot_index,
                "cell_config": self.row.cell_config,
                "prach_configs": list(self.row.prach_configs),
                "pucch_configs": list(self.row.pucch_configs),
                "pusch_configs": list(self.row.pusch_configs),
                "srs_configs": list(self.row.srs_configs),
            },
            "resolved": _plain(self.system),
        }

    def to_yaml(self, path: Path | str) -> Path:
        destination = Path(path)
        return write_artifact_text(
            destination,
            yaml.safe_dump(self.to_document(), sort_keys=False),
            media_type="application/yaml; charset=utf-8",
        )


def _plain(value: Any) -> Any:
    """Convert resolver state to deterministic YAML-safe builtin values."""

    if isinstance(value, Mapping):
        return {
            str(key): _plain(item)
            for key, item in value.items()
            if key not in {"matlabRngStream", "configuration_provenance"}
        }
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"ULMIX configuration contains unsupported value {type(value)!r}")


def _tuple(value: object) -> tuple[int, ...]:
    if value in (None, []):
        return ()
    if isinstance(value, list):
        return tuple(int(item) for item in value)
    return (int(value),)


@lru_cache(maxsize=1)
def ulmix_table_rows() -> tuple[UlMixTableRow, ...]:
    """Load the complete 6,717-row human-readable Python CFG inventory."""

    if CFG and len(CFG[0]) != len(CFG_FIELD_NAMES):
        raise ValueError("ULMIX CFG table must match CFG_FIELD_NAMES")
    result = []
    for row in CFG:
        result.append(
            UlMixTableRow(
                case_id=int(row[0]),
                slot_index=int(row[1]),
                cell_config=int(row[2]),
                prach_configs=_tuple(row[3]),
                pucch_configs=_tuple(row[4]),
                pusch_configs=_tuple(row[5]),
                srs_configs=_tuple(row[6]),
            )
        )
    return tuple(result)


@lru_cache(maxsize=1)
def configured_ulmix_case_ids() -> tuple[int, ...]:
    return tuple(row.case_id for row in ulmix_table_rows())


def ulmix_table_row(case_id: int) -> UlMixTableRow:
    selected = next(
        (row for row in ulmix_table_rows() if row.case_id == int(case_id)), None
    )
    if selected is None:
        raise ValueError(f"ULMIX case {case_id} is not configured")
    return selected


@lru_cache(maxsize=1)
def executable_ulmix_tv_case_ids() -> tuple[int, ...]:
    return tuple(
        case_id
        for case_id in configured_ulmix_case_ids()
        if ULMIX_TV_MIN_CASE <= case_id < ULMIX_TV_MAX_CASE_EXCLUSIVE
    )


@lru_cache(maxsize=1)
def pattern_103_ulmix_tv_case_ids() -> tuple[int, ...]:
    """Return high ULMIX rows authorized only by pattern 103."""

    configured = set(configured_ulmix_case_ids())
    selected = executable_pattern_tv_case_ids(103, "ulmix")
    missing = tuple(case_id for case_id in selected if case_id not in configured)
    if missing:
        raise ValueError(f"pattern 103 ULMIX case {missing[0]} is not configured")
    return selected


@lru_cache(maxsize=1)
def pattern_107_ulmix_tv_case_ids() -> tuple[int, ...]:
    """Return high ULMIX rows authorized only by pattern 107."""

    configured = set(configured_ulmix_case_ids())
    selected = executable_pattern_tv_case_ids(107, "ulmix")
    missing = tuple(case_id for case_id in selected if case_id not in configured)
    if missing:
        raise ValueError(f"pattern 107 ULMIX case {missing[0]} is not configured")
    return selected


def resolve_ulmix_case(
    case_id: int,
    *,
    rel_num: int = 10000,
    algorithm_overrides: tuple[tuple[str, object], ...] = (),
    vary_prb_num: int = -1,
) -> UlMixResolvedConfig:
    """Return an isolated accepted graph from declarative package data."""

    selected = int(case_id)
    if int(rel_num) != 10000 or algorithm_overrides or int(vary_prb_num) != -1:
        raise ValueError(
            "accepted ULMIX resolution requires rel_num=10000, no algorithm "
            "overrides, and vary_prb_num=-1"
        )
    rows = {row.case_id: row for row in ulmix_table_rows()}
    try:
        row = rows[selected]
    except KeyError as error:
        raise ValueError(f"ULMIX case {selected} is not configured") from error
    authored = mixed_authored_case("ulmix", selected, row)
    resolved = authored.resolved
    # Preserve semantic identity when the same accepted SysPar is ingested by
    # RUNSIM.  This metadata is observer-only and is ignored by channel math.
    resolved.value.configuration_provenance = resolved.provenance
    return UlMixResolvedConfig(
        case_id=selected, row=row, authored=authored, resolution=resolved
    )


def clear_ulmix_resolution_cache() -> None:
    """Clear current-process MATLAB-derived mixed configuration bases."""

    clear_mixed_resolution_cache()


def write_ulmix_configs(
    case_ids: Iterable[int],
    output_root: Path | str,
) -> tuple[Path, ...]:
    """Resolve and export configurations without running numerical workflows."""

    root = Path(output_root)
    selected = tuple(int(case_id) for case_id in case_ids)
    row_by_case = {row.case_id: row for row in ulmix_table_rows()}
    unknown = tuple(value for value in selected if value not in row_by_case)
    if unknown:
        raise ValueError(f"ULMIX case {unknown[0]} is not configured")
    paths = []
    for case_id in selected:
        row = row_by_case[case_id]
        authored = mixed_authored_case("ulmix", case_id, row)
        resolved = UlMixResolvedConfig(
            case_id=case_id, row=row, authored=authored, resolution=authored.resolved
        )
        paths.append(resolved.to_yaml(root / f"Cfg_ULMIX_{int(case_id):05d}.yaml"))
    return tuple(paths)


__all__ = [
    "ULMIX_CONFIG_SCHEMA",
    "ULMIX_TV_MAX_CASE_EXCLUSIVE",
    "ULMIX_TV_MIN_CASE",
    "UlMixResolvedConfig",
    "UlMixTableRow",
    "clear_ulmix_resolution_cache",
    "configured_ulmix_case_ids",
    "compact_ulmix_case_ids",
    "compact_ulmix_fapi_only_case_ids",
    "executable_ulmix_tv_case_ids",
    "full_ulmix_case_ids",
    "full_ulmix_fapi_only_case_ids",
    "pattern_103_ulmix_tv_case_ids",
    "pattern_107_ulmix_tv_case_ids",
    "resolve_ulmix_case",
    "ulmix_table_rows",
    "ulmix_table_row",
    "write_ulmix_configs",
]
