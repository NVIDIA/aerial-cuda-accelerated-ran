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

"""Runtime support for the MATLAB-derived ULMIX configuration builder."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from __future__ import annotations

from collections.abc import Mapping
import builtins
from copy import deepcopy
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any
from typing import Never as _Never

import numpy as np
from numpy import log10

from aerial_lls.sim.configuration.cfgChan import cfgChan as _cfg_chan
from aerial_lls.sim.configuration.cfgPrach import cfgPrach as _cfg_prach
from aerial_lls.sim.configuration.cfgPucch import cfgPucch as _cfg_pucch
from aerial_lls.sim.configuration.cfgPusch import cfgPusch as _cfg_pusch
from aerial_lls.sim.configuration.cfgSrs import cfgSrs as _cfg_srs
from aerial_lls.sim.configuration.initSysPar import initSysPar as _init_syspar
from aerial_lls.sim.configuration.updateAlgFlag import updateAlgFlag as _update_alg_flag
from aerial_lls.interop.matlab.structure import MatlabStruct
from aerial_lls.sim.configuration.convert_csi2 import (
    convert_CSI2_prms_from_FAPI_02_to_04 as _convert_csi2,
)
from aerial_lls.common.pxsch.dmrs_positions import findDmrsSymbPos
from aerial_lls.interop.matlab.payload import MatlabRngStream
from aerial_lls.catalogs.mixed_runtime import (
    NA as NA,
    abs as abs,
    any as any,
    arange as arange,
    assert_ as assert_,
    ceil as ceil,
    cell as cell,
    cellarray as cellarray,
    cellfun as cellfun,
    cellstr as cellstr,
    char as char,
    clc as clc,
    concat as concat,
    contains as contains,
    copyfile as copyfile,
    deal as deal,
    disp as disp,
    dot as dot,
    eig as eig,
    end as end,
    eps as eps,
    error as error,
    exist as exist,
    exp as exp,
    false as false,
    fflush as fflush,
    fft2 as fft2,
    filesep as filesep,
    find as find,
    fix as fix,
    flatten_cell as flatten_cell,
    floor as floor,
    fopen as fopen,
    fullfile as fullfile,
    function as function,
    gamma as gamma,
    inf as inf,
    intersect as intersect,
    inv as inv,
    isa as isa,
    iscell as iscell,
    iscellstr as iscellstr,
    ischar as ischar,
    isempty as isempty,
    isequal as isequal,
    ismatrix as ismatrix,
    isnumeric as isnumeric,
    isreal as isreal,
    isscalar as isscalar,
    isvector as isvector,
    isvector_or_scalar as isvector_or_scalar,
    load as load,
    log as log,
    logical_and as logical_and,
    logical_not as logical_not,
    logical_or as logical_or,
    matlabarray as matlabarray,
    mkdir as mkdir,
    mod as mod,
    multiply as multiply,
    ndims as ndims,
    numel as numel,
    numpy as numpy,
    os as os,
    print_usage as print_usage,
    prod as prod,
    qr as qr,
    randn as randn,
    ravel as ravel,
    reshape as reshape,
    roots as roots,
    round as round,
    rows as rows,
    schur as schur,
    set_launch_output_dir as set_launch_output_dir,
    shared as shared,
    shutil as shutil,
    size as size,
    size_equal as size_equal,
    sort as sort,
    sprintf as sprintf,
    sqrt as sqrt,
    stderr as stderr,
    stdin as stdin,
    stdout as stdout,
    strcat as strcat,
    strcmp as strcmp,
    string as string,
    strread as strread,
    strrep as strrep,
    struct as struct,
    sum as sum,
    sys as sys,
    tic as tic,
    time as time,
    toc as toc,
    toupper as toupper,
    true as true,
    unique as unique,
    unittest as unittest,
    version as version,
    warning as warning,
    warnings as warnings,
)
from aerial_lls.catalogs import mixed_runtime as _smop
from aerial_lls.catalogs.mixed_runtime import (
    _scalar_key as _scalar_key,
    _mapping_to_smop as _mapping_to_smop,
    _array_to_lls as _array_to_lls,
    _to_smop as _to_smop,
    _to_auto_cell as _to_auto_cell,
    _to_lls as _to_lls,
)
from aerial_lls.catalogs.patterns.config import perf_pattern_tv_table
from aerial_lls.catalogs.mixed_uplink.support_tables import MAPS, TABLES
# isort: on


class MatlabMap(dict):
    """Small callable map matching the translated ``containers.Map`` API."""

    def isKey(self, key: Any) -> bool:
        return _scalar_key(key) in self

    def __call__(self, key: Any) -> Any:
        return self[_scalar_key(key)]


class containers:
    @staticmethod
    def Map(*args: Any, **kwargs: Any) -> MatlabMap:
        return MatlabMap()


_rng_stream: ContextVar[MatlabRngStream | None] = ContextVar(
    "ulmix_rng_stream", default=None
)
_captured_syspar: ContextVar[MatlabStruct | None] = ContextVar(
    "ulmix_captured_syspar", default=None
)
_selected_case: ContextVar[int | None] = ContextVar("ulmix_selected_case", default=None)


class ConfigurationCaptured(RuntimeError):
    """Stop translated execution at the original simulator boundary."""


def select_cfg_case(case_id: int):
    return _selected_case.set(int(case_id))


def reset_cfg_case(token) -> None:
    _selected_case.reset(token)


def rng(seed: Any, generator: str = "threefry") -> None:
    """Select the per-case stream before configuration payload generation."""

    stream = MatlabRngStream(int(_scalar_key(seed)), generator=str(generator))
    _rng_stream.set(stream)


def rand(*shape: Any):
    if not shape:
        return float(_stream().rand(1)[0])
    dimensions = tuple(int(_scalar_key(item)) for item in shape)
    values = _stream().rand(int(np.prod(dimensions))).reshape(dimensions, order="F")
    return _smop.matlabarray(values)


def zeros(*shape: Any):
    if not shape:
        return 0
    dimensions = tuple(int(_scalar_key(item)) for item in shape)
    return _smop.matlabarray(np.zeros(dimensions, order="F"))


def ones(*shape: Any):
    if not shape:
        return 1
    dimensions = tuple(int(_scalar_key(item)) for item in shape)
    return _smop.matlabarray(np.ones(dimensions, order="F"))


def _stream() -> MatlabRngStream:
    stream = _rng_stream.get()
    if stream is None:
        stream = MatlabRngStream(0, generator="threefry")
        _rng_stream.set(stream)
    return stream


def initSysPar(test_alloc: Any = None):
    alloc = _to_lls(test_alloc) if test_alloc is not None else None
    return _to_smop(_init_syspar(alloc, rng_stream=_stream()), top_level=True)


def cfgPrach():
    return _to_smop(_cfg_prach())


def cfgChan():
    return _to_smop(_cfg_chan())


def cfgPucch():
    return _to_smop(_cfg_pucch())


def cfgPusch(sim_ctrl: Any):
    return _to_smop(_cfg_pusch(_to_lls(sim_ctrl)))


def cfgSrs():
    return _to_smop(_cfg_srs())


def convert_CSI2_prms_from_FAPI_02_to_04(syspar: Any):
    return _to_smop(_convert_csi2(_to_lls(syspar)), top_level=True)


def updateAlgFlag(syspar: Any):
    return _to_smop(_update_alg_flag(_to_lls(syspar)), top_level=True)


def nrSimulator(syspar: Any, *args: Any, **kwargs: Any) -> _Never:
    """Capture at the original simulation boundary without running waveforms."""

    _captured_syspar.set(_to_lls(syspar))
    raise ConfigurationCaptured


def WriteYaml(path: Any, value: Any) -> None:
    """Capture translated HARQ exports without writing intermediate files."""

    if Path(str(path)).name.startswith("cfg_HARQ_ULMIX_s"):
        _captured_syspar.set(_to_lls(value))


def checkDetError(*args: Any, **kwargs: Any) -> int:
    return 0


def isfield(value: Any, name: Any) -> bool:
    key = str(name)
    return key in value if isinstance(value, Mapping) else hasattr(value, key)


def smop_value(value: Any) -> Any:
    return _to_smop(value, top_level=isinstance(value, Mapping))


def take_captured_syspar() -> MatlabStruct:
    value = _captured_syspar.get()
    _captured_syspar.set(None)
    if value is None:
        raise RuntimeError("translated ULMIX builder did not reach nrSimulator")
    return value


def normalize_ulmix_syspar(syspar: MatlabStruct) -> MatlabStruct:
    """Normalize translated MATLAB column vectors to LLS parameter vectors."""
    # A translated local lookup cache is not part of SysPar.
    syspar.pop("table", None)
    # ULMIX snapshots omit unused DL/interference defaults.
    syspar.pdsch = []
    syspar.csirs = []
    syspar.Interf_Chan = []
    slot_indices = getattr(syspar.SimCtrl.genTV, "slotIdx", [])
    if not isinstance(slot_indices, (list, tuple)):
        syspar.SimCtrl.genTV.slotIdx = [int(slot_indices)]
    for name in (
        "csi2Maps_bufferStartIdxs",
        "csi2Maps_nPart1Prms",
        "csi2Maps_sumOfPrmSizes",
        "csi2Maps_part1PrmSizes",
    ):
        values = getattr(syspar.SimCtrl, name, [])
        if isinstance(values, list):
            setattr(syspar.SimCtrl, name, _unwrap_singleton_list_rows(values))
    for pdu in getattr(syspar, "pusch", []):
        for name in (
            "calcCsi2Size_csi2MapIdx",
            "calcCsi2Size_nPart1Prms",
            "calcCsi2Size_prmOffsets",
            "calcCsi2Size_prmSizes",
            "calcCsi2Size_prmValues",
        ):
            values = getattr(pdu, name, [])
            if isinstance(values, list):
                setattr(pdu, name, _unwrap_singleton_list_rows(values))
    return syspar


def ulmixTable(name: str):
    if name in MAPS:
        return MatlabMap(
            (_scalar_key(key), _table_value(value)) for key, value in MAPS[name]
        )
    rows = TABLES[name]
    selected = _selected_case.get()
    if name == "CFG" and selected is not None:
        rows = tuple(row for row in rows if int(row[0]) == selected)
    columns = len(rows[0]) if rows else 0
    matrix = np.empty((len(rows), columns), dtype=object, order="F")
    for row, values in enumerate(rows):
        for column, value in enumerate(values):
            matrix[row, column] = _table_cell(name, column, value)
    return _smop.cellarray(matrix)


def perfPatternTvYaml(action: Any, *args: Any, **kwargs: Any):
    if str(action).lower() != "tv_table":
        return _smop.perfPatternTvYaml(action, *args, **kwargs)
    channel = str(args[0]).lower()
    rows, compact_values, range_values, full_values = perf_pattern_tv_table(channel)
    table = _smop.matlabarray(rows)
    compact_gpu = _smop.matlabarray(compact_values)
    ranges = _smop.struct()
    ranges.selected_high = range_values["selected_high"]
    ranges.full_high = range_values["full_high"]
    full_gpu = _smop.matlabarray(full_values)
    return table, compact_gpu, ranges, full_gpu


def repelem(value: Any, repeats: Any):
    return _smop.matlabarray(
        np.repeat(np.asarray(value).reshape(-1, order="F"), int(_scalar_key(repeats)))
    )


def repmat(value: Any, rows: Any, columns: Any):
    source = np.asarray(value)
    return _smop.matlabarray(
        np.tile(source, (int(_scalar_key(rows)), int(_scalar_key(columns))))
    )


def setdiff(left: Any, right: Any):
    right_values = set(np.asarray(right).reshape(-1, order="F").tolist())
    return _smop.matlabarray(
        [
            item
            for item in np.asarray(left).reshape(-1, order="F").tolist()
            if item not in right_values
        ]
    )


def ismember(value: Any, collection: Any, *args: Any, **kwargs: Any):
    values = np.asarray(value).reshape(-1, order="F")
    collection_values = np.asarray(collection).reshape(-1, order="F")
    matches = np.isin(values, collection_values)
    if int(kwargs.get("nargout", 1)) == 2:
        indices = []
        for item in values:
            found = np.flatnonzero(collection_values == item)
            indices.append(int(found[0]) + 1 if found.size else 0)
        return _smop.matlabarray(matches), _smop.matlabarray(indices)
    return bool(matches[0]) if matches.size == 1 else _smop.matlabarray(matches)


def all(value: Any) -> bool:
    values = np.asarray(value)
    return bool(values.size and np.all(values))


def num2str(value: Any) -> str:
    values = np.asarray(value).reshape(-1, order="F").tolist()
    return " ".join(str(_scalar_key(item)) for item in values)


def int32(value: Any) -> int:
    return int(_scalar_key(value))


def fprintf(*args: Any, **kwargs: Any) -> None:
    """The configuration-only builder intentionally has no console output."""


def setfield(value: Any, name: Any, item: Any) -> Any:
    setattr(value, str(name), item)
    return value


def copy(value: Any) -> Any:
    if isinstance(value, (_smop.struct, _smop._AutoCell)):
        return _to_smop(_to_lls(value), top_level=isinstance(value, _smop.struct))
    if isinstance(value, np.ndarray):
        return value.copy(order="F")
    return deepcopy(value)


def cell2mat(value: Any):
    array = np.asarray(value, dtype=object)
    if array.size == 0:
        return _smop.matlabarray([])
    items = [
        np.asarray(item).reshape(-1, order="F") for item in array.reshape(-1, order="F")
    ]
    if builtins.all(item.size == 1 for item in items):
        return _smop.matlabarray([item[0] for item in items]).reshape(
            array.shape, order="F"
        )
    return _smop.matlabarray(np.concatenate(items))


def length(value: Any) -> int:
    if isinstance(value, _smop._AutoCell):
        return len(value.values())
    try:
        return builtins.max(np.asarray(value).shape)
    except ValueError:
        return 1


def min(left: Any, right: Any = None, *args: Any, **kwargs: Any):
    return np.amin(left) if right is None else np.minimum(left, right)


def max(left: Any, right: Any = None, *args: Any, **kwargs: Any):
    return np.amax(left) if right is None else np.maximum(left, right)


def rbgIdx2rbMap(indices: Any, size: Any, bwp_start: Any, bwp_size: Any):
    """Expand type-0 RBG indices to the MATLAB 288-bit RB allocation map."""

    group_size = int(_scalar_key(size))
    start = int(_scalar_key(bwp_start))
    width = int(_scalar_key(bwp_size))
    bitmap = np.zeros(288, dtype=int)
    for group in np.asarray(indices).reshape(-1, order="F"):
        group = int(group)
        first = group * group_size - (start % group_size)
        low = builtins.max(0, first)
        high = builtins.min(width, first + group_size)
        if high > low:
            bitmap[low:high] = 1
    return _smop.matlabarray(bitmap)


def bin2dec(value: Any) -> int:
    text = "".join(str(item) for item in np.asarray(value).reshape(-1, order="F"))
    text = text.replace(" ", "")
    return int(text or "0", 2)


def _table_cell(name: str, column: int, value: Any) -> Any:
    if name == "CFG" and column >= 3:
        return _smop.cellarray([_table_value(item) for item in value])
    return _table_value(value)


def _table_value(value: Any) -> Any:
    if isinstance(value, list):
        return _smop.matlabarray(value)
    return value


def _unwrap_singleton_list_rows(values: list[Any]) -> list[Any]:
    """Unwrap one-element list rows, retaining other row types and lengths."""
    return [
        item[0] if isinstance(item, list) and len(item) == 1 else item
        for item in values
    ]


# Preserve the historical export order independently of import formatting.
__all__ = [
    "annotations",
    "Mapping",
    "builtins",
    "deepcopy",
    "ContextVar",
    "lru_cache",
    "Path",
    "Any",
    "np",
    "log10",
    "MatlabStruct",
    "findDmrsSymbPos",
    "MatlabRngStream",
    "shutil",
    "warnings",
    "numpy",
    "sqrt",
    "prod",
    "exp",
    "log",
    "dot",
    "multiply",
    "inf",
    "fft2",
    "inv",
    "os",
    "sys",
    "copy",
    "time",
    "stdin",
    "stdout",
    "stderr",
    "unittest",
    "gamma",
    "fix",
    "isvector_or_scalar",
    "isvector",
    "matlabarray",
    "end",
    "cellarray",
    "cellstr",
    "char",
    "struct",
    "NA",
    "abs",
    "all",
    "any",
    "arange",
    "concat",
    "ceil",
    "cell",
    "clc",
    "deal",
    "disp",
    "eig",
    "logical_not",
    "logical_and",
    "logical_or",
    "exist",
    "false",
    "find",
    "floor",
    "fopen",
    "fflush",
    "fprintf",
    "fullfile",
    "iscellstr",
    "iscell",
    "ischar",
    "isempty",
    "isequal",
    "isfield",
    "ismatrix",
    "isnumeric",
    "isscalar",
    "length",
    "load",
    "max",
    "min",
    "mod",
    "ndims",
    "numel",
    "ones",
    "qr",
    "rand",
    "assert_",
    "shared",
    "randn",
    "ravel",
    "roots",
    "round",
    "rows",
    "schur",
    "size",
    "size_equal",
    "sort",
    "strcmp",
    "strread",
    "strrep",
    "sum",
    "toupper",
    "true",
    "tic",
    "toc",
    "version",
    "zeros",
    "isa",
    "print_usage",
    "function",
    "error",
    "isreal",
    "eps",
    "filesep",
    "set_launch_output_dir",
    "reshape",
    "sprintf",
    "string",
    "strcat",
    "cellfun",
    "flatten_cell",
    "ismember",
    "contains",
    "intersect",
    "unique",
    "cell2mat",
    "mkdir",
    "copyfile",
    "warning",
    "containers",
    "WriteYaml",
    "perfPatternTvYaml",
    "perf_pattern_tv_table",
    "MAPS",
    "TABLES",
    "MatlabMap",
    "ConfigurationCaptured",
    "select_cfg_case",
    "reset_cfg_case",
    "rng",
    "initSysPar",
    "cfgPrach",
    "cfgChan",
    "cfgPucch",
    "cfgPusch",
    "cfgSrs",
    "convert_CSI2_prms_from_FAPI_02_to_04",
    "updateAlgFlag",
    "nrSimulator",
    "checkDetError",
    "smop_value",
    "take_captured_syspar",
    "normalize_ulmix_syspar",
    "ulmixTable",
    "repelem",
    "repmat",
    "setdiff",
    "num2str",
    "int32",
    "setfield",
    "rbgIdx2rbMap",
    "bin2dec",
]
