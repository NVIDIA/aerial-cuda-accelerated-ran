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

"""Shared LDPC Tanner graph loading with packaged-data fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from aerial_lls.package_data import resource_path


@dataclass(frozen=True)
class TannerPar:
    nC: int
    nV: int
    nV_sym: int
    numNeighbors: Any
    NeighborIdx: Any
    NeighborShift: Any


def load_Tanner(BGN: int, i_LS: int, Zc: int, table: Any | None = None) -> TannerPar:
    if table is None or not _has_tanner_tables(table, BGN):
        return _load_tanner_cached(int(BGN), int(i_LS), int(Zc))
    return _build_tanner(
        BGN=int(BGN), i_LS=int(i_LS), Zc=int(Zc), data=_table_or_fallback(table, BGN)
    )


@lru_cache(maxsize=None)
def _load_tanner_cached(BGN: int, i_LS: int, Zc: int) -> TannerPar:
    return _build_tanner(BGN=BGN, i_LS=i_LS, Zc=Zc, data=_load_tanner_tables(BGN))


def _build_tanner(BGN: int, i_LS: int, Zc: int, data: dict[str, Any]) -> TannerPar:
    prefix = f"BG{BGN}_"
    NeighborIndicies = data[f"{prefix}NeighborIndicies"]
    NeighborShift = data[f"{prefix}NeighborPermutations_LS{i_LS}"]
    numNeighbors = data[f"{prefix}numNeighbors"]

    if BGN == 1:
        nC = 46
        nV = 68
        nV_sym = 22
    else:
        nC = 42
        nV = 52
        nV_sym = 10

    np = _import_numpy()
    NeighborShift = np.asarray(NeighborShift, dtype=object).copy()
    for c in range(nC):
        NeighborShift[c] = np.mod(np.asarray(NeighborShift[c], dtype=np.int64), Zc)

    return TannerPar(
        nC=nC,
        nV=nV,
        nV_sym=nV_sym,
        numNeighbors=np.asarray(numNeighbors, dtype=np.int64),
        NeighborIdx=np.asarray(NeighborIndicies, dtype=object),
        NeighborShift=NeighborShift,
    )


def _table_or_fallback(table: Any, BGN: int) -> dict[str, Any]:
    prefix = f"BG{BGN}_"
    required = [
        f"{prefix}NeighborIndicies",
        f"{prefix}numNeighbors",
        *[f"{prefix}NeighborPermutations_LS{i}" for i in range(1, 9)],
    ]
    if all(hasattr(table, key) for key in required):
        return {key: getattr(table, key) for key in required}
    return _load_tanner_tables(BGN)


def _has_tanner_tables(table: Any, BGN: int) -> bool:
    prefix = f"BG{BGN}_"
    required = [
        f"{prefix}NeighborIndicies",
        f"{prefix}numNeighbors",
        *[f"{prefix}NeighborPermutations_LS{i}" for i in range(1, 9)],
    ]
    return all(hasattr(table, key) for key in required)


@lru_cache(maxsize=2)
def _load_tanner_tables(BGN: int) -> dict[str, Any]:
    np = _import_numpy()
    path = resource_path(f"tanner_bg{BGN}.json")
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        f"BG{BGN}_numNeighbors": np.asarray(
            raw["numNeighbors"], dtype=np.int64
        ).reshape(-1),
        f"BG{BGN}_NeighborIndicies": np.asarray(
            [np.asarray(row, dtype=np.int64) for row in raw["NeighborIndicies"]],
            dtype=object,
        ),
        **{
            f"BG{BGN}_NeighborPermutations_LS{i_LS}": np.asarray(
                [
                    np.asarray(row, dtype=np.int64)
                    for row in raw[f"NeighborPermutations_LS{i_LS}"]
                ],
                dtype=object,
            )
            for i_LS in range(1, 9)
        },
    }


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PDSCH Tanner loading") from exc
    return np
