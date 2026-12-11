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

"""Frozen LLS PUCCH sequence and orthogonal-cover tables."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from numpy.typing import NDArray

from aerial_lls.package_data import resource_path
from aerial_lls.runtime.device_constants import device_resource


@dataclass(frozen=True, slots=True)
class PucchTables:
    base_sequences: NDArray[np.generic]
    time_domain_occ: tuple[tuple[NDArray[np.generic], ...], ...]
    time_domain_occ_cells: tuple[NDArray[np.generic], ...]

    def occ(self, count: int, index: int) -> NDArray[np.generic]:
        return self.time_domain_occ[int(count) - 1][int(index)]


@lru_cache(maxsize=1)
def load_pucch_tables() -> PucchTables:
    asset = resource_path("pucch_tables.npz")
    with asset.open("rb") as source, np.load(source, allow_pickle=True) as data:
        base = np.array(data["r"], dtype=np.complex128, copy=True)
        levels: list[tuple[NDArray[np.generic], ...]] = []
        cells: list[NDArray[np.generic]] = []
        count = 1
        while f"tOCC_cell_{count - 1}" in data:
            cell = np.array(data[f"tOCC_cell_{count - 1}"], copy=True)
            cells.append(cell)
            values = []
            index = 0
            while f"tOCC_{count - 1}_{index}" in data:
                values.append(
                    np.array(
                        data[f"tOCC_{count - 1}_{index}"],
                        dtype=np.complex128,
                        copy=True,
                    ).reshape(-1)
                )
                index += 1
            levels.append(tuple(values))
            count += 1
    return PucchTables(base, tuple(levels), tuple(cells))


@lru_cache(maxsize=8)
def _cs_cpu(dtype: torch.dtype) -> torch.Tensor:
    eye = torch.eye(12, dtype=dtype)
    return torch.conj(torch.fft.fft(eye, dim=0))


def cyclic_shift_table(*, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return _cs_device(str(device), dtype)


def _cs_device(device: str, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    return device_resource(
        "pucch:cyclic-shift-table",
        key,
        lambda: _cs_cpu(dtype).to(torch.device(device)),
        family="pucch",
        kind="device-table",
    )


def base_sequence_table(*, device: str, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    return device_resource(
        "pucch:base-sequence-table",
        key,
        lambda: torch.as_tensor(
            load_pucch_tables().base_sequences,
            dtype=dtype,
            device=torch.device(device),
        ),
        family="pucch",
        kind="device-table",
    )


def occ_table(
    count: int, index: int, *, device: str, dtype: torch.dtype
) -> torch.Tensor:
    key = (int(count), int(index), str(device), dtype)
    return device_resource(
        "pucch:occ-table",
        key,
        lambda: torch.as_tensor(
            load_pucch_tables().occ(count, index),
            dtype=dtype,
            device=torch.device(device),
        ),
        family="pucch",
        kind="device-table",
    )


__all__ = [
    "PucchTables",
    "base_sequence_table",
    "cyclic_shift_table",
    "load_pucch_tables",
    "occ_table",
]
