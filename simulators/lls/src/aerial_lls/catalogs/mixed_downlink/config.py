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

"""Table-driven, real-time DLMIX configuration resolution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping

import numpy as np
import yaml

from aerial_lls.artifacts.serialization.hdf5_write_nv import write_artifact_text
from aerial_lls.catalogs.mixed_authoring import (
    MixedAuthoredCase,
    mixed_authored_case,
)
from aerial_lls.catalogs.mixed_downlink.config_catalog import CFG, CFG_FIELD_NAMES
from aerial_lls.catalogs.patterns import (
    executable_pattern_tv_case_ids,
    perf_pattern_tv_table,
)
from aerial_lls.runtime import ConfigurationProvenance, ResolvedGentvConfiguration

DLMIX_CONFIG_SCHEMA = "lls.dlmix.config.v1"
DLMIX_TV_MIN_CASE = 100
DLMIX_TV_MAX_CASE_EXCLUSIVE = 500


def _inclusive(start: int, stop: int) -> set[int]:
    return set(range(start, stop + 1))


_COMPACT_NON_PERF_CASES = frozenset(
    {103}
    | _inclusive(120, 128)
    | _inclusive(130, 135)
    | _inclusive(141, 144)
    | _inclusive(150, 190)
    | _inclusive(192, 195)
    | {204, 205, 228, 229, 480, 481, 482}
    | _inclusive(296, 461)
    | _inclusive(20000, 29999)
)
_NEGATIVE_CASES = frozenset(
    {480, 481, 482, 20584, 20585, 20594, 20595, 20831}
    | _inclusive(20950, 20989)
    | _inclusive(21270, 21309)
    | _inclusive(13547, 13696)
    | _inclusive(13802, 13951)
)


@lru_cache(maxsize=1)
def _compact_perf_case_sets() -> tuple[frozenset[int], frozenset[int]]:
    """Translate MATLAB's compact PERF and FAPI-only table projections."""

    rows, compact_gpu_tvs, _ranges, _full_gpu_tvs = perf_pattern_tv_table("dlmix")
    compact: set[int] = set()
    fapi_only: set[int] = set()
    for _pattern, start, stop, config_cells, compact_cells, _full_cells in rows:
        first = int(start)
        last = int(stop)
        stride = int(config_cells)
        keep = int(compact_cells)
        if stride <= 0 or keep < 0 or keep > stride:
            raise ValueError("invalid DLMIX PERF-pattern compact-cell row")
        if (last - first + 1) % stride:
            raise ValueError("DLMIX PERF-pattern range is not config-cell aligned")
        for base in range(first, last + 1, stride):
            compact.update(range(base, base + keep))
        row_cases = set(range(first, last + 1))
        row_cuphy_cases = set(range(first, last + 1, stride))
        fapi_only.update(row_cases - row_cuphy_cases)
    compact_gpu = {int(value) for value in compact_gpu_tvs}
    return frozenset(compact | compact_gpu), frozenset(fapi_only - compact_gpu)


@lru_cache(maxsize=1)
def compact_dlmix_case_ids() -> tuple[int, ...]:
    """Return MATLAB ``testCompGenTV_dlmix('compact')`` CFG rows."""

    compact_perf, _fapi_only = _compact_perf_case_sets()
    selected = _COMPACT_NON_PERF_CASES | compact_perf
    return tuple(
        case_id for case_id in configured_dlmix_case_ids() if case_id in selected
    )


@lru_cache(maxsize=1)
def compact_dlmix_fapi_only_case_ids() -> tuple[int, ...]:
    """Return compact cases for which MATLAB suppresses the cuPHY TV."""

    _compact_perf, fapi_only = _compact_perf_case_sets()
    selected = set(compact_dlmix_case_ids())
    return tuple(
        case_id
        for case_id in configured_dlmix_case_ids()
        if case_id in selected and case_id in (fapi_only | _NEGATIVE_CASES)
    )


@lru_cache(maxsize=1)
def full_dlmix_case_ids() -> tuple[int, ...]:
    """Return MATLAB's full selector intersected with authored CFG rows."""

    rows, compact_gpu, ranges, full_gpu = perf_pattern_tv_table("dlmix")
    perf_range: set[int] = set()
    perf_keep: set[int] = set()
    for _pattern, start, stop, config_cells, _compact_cells, full_cells in rows:
        first, last, stride, keep = map(int, (start, stop, config_cells, full_cells))
        if stride <= 0 or not 0 <= keep <= stride or (last - first + 1) % stride:
            raise ValueError("invalid DLMIX PERF-pattern full-cell row")
        perf_range.update(range(first, last + 1))
        for base in range(first, last + 1, stride):
            perf_keep.update(range(base, base + keep))
    selected = (
        set(range(100, 600))
        | set(range(1000, int(ranges["full_high"]) + 1))
        | set(range(20000, 30000))
    ) - perf_range
    selected.update(perf_keep)
    selected.update(map(int, compact_gpu))
    selected.update(map(int, full_gpu))
    return tuple(
        case_id for case_id in configured_dlmix_case_ids() if case_id in selected
    )


@lru_cache(maxsize=1)
def full_dlmix_fapi_only_case_ids() -> tuple[int, ...]:
    """Return full-set rows for which MATLAB emits FAPI but no cuPHY TV."""

    _rows, _compact_gpu, _ranges, full_gpu = perf_pattern_tv_table("dlmix")
    _compact_perf, compact_fapi_only = _compact_perf_case_sets()
    fapi_only = compact_fapi_only | _NEGATIVE_CASES | set(map(int, full_gpu))
    return tuple(case_id for case_id in full_dlmix_case_ids() if case_id in fapi_only)


@dataclass(frozen=True, slots=True)
class DlMixTableRow:
    """One authored/expanded LLS DLMIX CFG row."""

    case_id: int
    slot_index: int
    cell_config: int
    ssb_configs: tuple[int, ...]
    pdcch_configs: tuple[int, ...]
    pdsch_configs: tuple[int, ...]
    csirs_configs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DlMixResolvedConfig:
    """Resolved DLMIX state before the numerical GPU workflow."""

    case_id: int
    row: DlMixTableRow
    authored: MixedAuthoredCase[DlMixTableRow]
    resolution: ResolvedGentvConfiguration[Any]
    schema: str = DLMIX_CONFIG_SCHEMA

    @property
    def system(self) -> Any:
        return self.resolution.value

    @property
    def provenance(self) -> ConfigurationProvenance:
        return self.resolution.provenance

    @property
    def allocation_counts(self) -> tuple[tuple[str, int], ...]:
        allocation = self.system.testAlloc
        return tuple(
            (name, int(getattr(allocation, name, 0)))
            for name in ("ssb", "pdcch", "pdsch", "csirs")
        )

    @property
    def executable_tv_case(self) -> bool:
        """Whether direct DLMIX TV generation is authorized."""

        return DLMIX_TV_MIN_CASE <= self.case_id < DLMIX_TV_MAX_CASE_EXCLUSIVE

    @property
    def compact_tv_case(self) -> bool:
        """Whether MATLAB's compact selector authorizes this case."""

        return self.case_id in set(compact_dlmix_case_ids())

    @property
    def full_tv_case(self) -> bool:
        """Whether MATLAB's full selector authorizes this case."""

        return self.case_id in set(full_dlmix_case_ids())

    @property
    def pattern_103_tv_case(self) -> bool:
        """Whether pattern-103 orchestration may execute this high case."""

        return self.case_id in set(executable_pattern_tv_case_ids(103, "dlmix"))

    @property
    def pattern_107_tv_case(self) -> bool:
        """Whether pattern-107 orchestration may execute this high case."""

        return self.case_id in set(executable_pattern_tv_case_ids(107, "dlmix"))

    def authorizes_execution_scope(self, scope: str) -> bool:
        """Resolve catalog authorization without leaking catalogs into RUNSIM."""

        if scope == "direct":
            return self.executable_tv_case
        if scope == "compact":
            return self.compact_tv_case
        if scope == "full":
            return self.full_tv_case
        if not scope.startswith("pattern-"):
            return False
        pattern_id = scope.removeprefix("pattern-")
        try:
            return self.case_id in set(
                executable_pattern_tv_case_ids(pattern_id, "dlmix")
            )
        except (KeyError, TypeError, ValueError):
            return False

    def to_document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "case_id": self.case_id,
            "executable_tv_case": self.executable_tv_case,
            "pattern_103_tv_case": self.pattern_103_tv_case,
            "pattern_107_tv_case": self.pattern_107_tv_case,
            "cfg_row": {
                "slot_index": self.row.slot_index,
                "cell_config": self.row.cell_config,
                "ssb_configs": list(self.row.ssb_configs),
                "pdcch_configs": list(self.row.pdcch_configs),
                "pdsch_configs": list(self.row.pdsch_configs),
                "csirs_configs": list(self.row.csirs_configs),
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
    if isinstance(value, Mapping):
        return {
            str(key): _plain(item)
            for key, item in value.items()
            if key != "matlabRngStream"
        }
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"DLMIX configuration contains unsupported value {type(value)!r}")


def _tuple(value: object) -> tuple[int, ...]:
    if value in (None, []):
        return ()
    if isinstance(value, list):
        return tuple(int(item) for item in value)
    return (int(value),)


@lru_cache(maxsize=1)
def dlmix_table_rows() -> tuple[DlMixTableRow, ...]:
    """Load the complete 10,593-row human-readable Python CFG inventory."""

    if CFG and len(CFG[0]) != len(CFG_FIELD_NAMES):
        raise ValueError("DLMIX CFG table must match CFG_FIELD_NAMES")
    result = []
    for row in CFG:
        result.append(
            DlMixTableRow(
                case_id=int(row[0]),
                slot_index=int(row[1]),
                cell_config=int(row[2]),
                ssb_configs=_tuple(row[3]),
                pdcch_configs=_tuple(row[4]),
                pdsch_configs=_tuple(row[5]),
                csirs_configs=_tuple(row[6]),
            )
        )
    return tuple(result)


@lru_cache(maxsize=1)
def _dlmix_table_rows_by_case() -> Mapping[int, DlMixTableRow]:
    """Return the immutable case lookup without rebuilding it per case."""

    return MappingProxyType({row.case_id: row for row in dlmix_table_rows()})


@lru_cache(maxsize=1)
def configured_dlmix_case_ids() -> tuple[int, ...]:
    return tuple(row.case_id for row in dlmix_table_rows())


def dlmix_table_row(case_id: int) -> DlMixTableRow:
    try:
        return _dlmix_table_rows_by_case()[int(case_id)]
    except KeyError as error:
        raise ValueError(f"DLMIX case {case_id} is not configured") from error


@lru_cache(maxsize=1)
def executable_dlmix_tv_case_ids() -> tuple[int, ...]:
    """Return only authored direct-regression rows in ``[100, 500)``."""

    return tuple(
        case_id
        for case_id in configured_dlmix_case_ids()
        if DLMIX_TV_MIN_CASE <= case_id < DLMIX_TV_MAX_CASE_EXCLUSIVE
    )


@lru_cache(maxsize=1)
def pattern_103_dlmix_tv_case_ids() -> tuple[int, ...]:
    """Return high DLMIX rows authorized only by pattern 103."""

    configured = set(configured_dlmix_case_ids())
    selected = executable_pattern_tv_case_ids(103, "dlmix")
    missing = tuple(case_id for case_id in selected if case_id not in configured)
    if missing:
        raise ValueError(f"pattern 103 DLMIX case {missing[0]} is not configured")
    return selected


@lru_cache(maxsize=1)
def pattern_107_dlmix_tv_case_ids() -> tuple[int, ...]:
    """Return high DLMIX rows authorized only by pattern 107."""

    configured = set(configured_dlmix_case_ids())
    selected = executable_pattern_tv_case_ids(107, "dlmix")
    missing = tuple(case_id for case_id in selected if case_id not in configured)
    if missing:
        raise ValueError(f"pattern 107 DLMIX case {missing[0]} is not configured")
    return selected


def resolve_dlmix_case(
    case_id: int,
    *,
    rel_num: int = 10000,
    vary_prb_num: int = -1,
) -> DlMixResolvedConfig:
    """Resolve one accepted case from safe declarative package data."""

    selected = int(case_id)
    if int(rel_num) != 10000 or int(vary_prb_num) != -1:
        raise ValueError(
            "accepted DLMIX resolution requires rel_num=10000 and vary_prb_num=-1"
        )
    try:
        row = _dlmix_table_rows_by_case()[selected]
    except KeyError as error:
        raise ValueError(f"DLMIX case {selected} is not configured") from error
    authored = mixed_authored_case("dlmix", selected, row)
    return DlMixResolvedConfig(
        case_id=selected, row=row, authored=authored, resolution=authored.resolved
    )


def write_dlmix_configs(
    case_ids: Iterable[int],
    output_root: Path | str,
) -> tuple[Path, ...]:
    """Resolve and export any authored DLMIX configurations without CUDA."""

    root = Path(output_root)
    paths = []
    for case_id in case_ids:
        resolved = resolve_dlmix_case(int(case_id))
        paths.append(resolved.to_yaml(root / f"Cfg_DLMIX_{resolved.case_id:05d}.yaml"))
    return tuple(paths)


__all__ = [
    "DLMIX_CONFIG_SCHEMA",
    "DLMIX_TV_MAX_CASE_EXCLUSIVE",
    "DLMIX_TV_MIN_CASE",
    "DlMixResolvedConfig",
    "DlMixTableRow",
    "compact_dlmix_case_ids",
    "compact_dlmix_fapi_only_case_ids",
    "configured_dlmix_case_ids",
    "dlmix_table_row",
    "dlmix_table_rows",
    "executable_dlmix_tv_case_ids",
    "full_dlmix_case_ids",
    "full_dlmix_fapi_only_case_ids",
    "pattern_103_dlmix_tv_case_ids",
    "pattern_107_dlmix_tv_case_ids",
    "resolve_dlmix_case",
    "write_dlmix_configs",
]
