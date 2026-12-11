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

"""Line-by-line translation seed for ``nr_matlab/csirs/gen_csirs_remap.m``."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from aerial_lls.csirs.mapping import compile_csirs_plan, torch_csirs_plan


def gen_csirs_remap(
    csirs_list: list[Any], Xtf_remap: Any, Xtf_remap_trsnzp: Any, csirsTable: Any
):
    for thisCsirs in csirs_list:
        location = csirsTable.csirsLocTable
        has_full_plan = (
            hasattr(thisCsirs, "CDMType")
            and hasattr(location, "CDMGroupIndices")
            and all(
                hasattr(csirsTable, name)
                for name in ("noCdmTable", "fdCdm2Table", "cdm4Table", "cdm8Table")
            )
        )
        if not has_full_plan:
            remap_k, remap_l = _minimal_remap_indices(thisCsirs, location)
            if isinstance(Xtf_remap, torch.Tensor):
                remap_k = torch.as_tensor(
                    remap_k, dtype=torch.long, device=Xtf_remap.device
                )
                remap_l = torch.as_tensor(
                    remap_l, dtype=torch.long, device=Xtf_remap.device
                )
            Xtf_remap[remap_k, remap_l] = 1
            if int(thisCsirs.CSIType) < 2:
                Xtf_remap_trsnzp[remap_k, remap_l] = 1
            continue

        plan = compile_csirs_plan(thisCsirs, csirsTable)
        if isinstance(Xtf_remap, torch.Tensor):
            tensor_plan = torch_csirs_plan(plan, Xtf_remap.device, torch.complex64)
            Xtf_remap[tensor_plan.remap_k, tensor_plan.remap_l] = 1
            if int(thisCsirs.CSIType) < 2:
                Xtf_remap_trsnzp[tensor_plan.remap_k, tensor_plan.remap_l] = 1
        else:
            Xtf_remap[plan.remap_k, plan.remap_l] = 1
            if int(thisCsirs.CSIType) < 2:
                Xtf_remap_trsnzp[plan.remap_k, plan.remap_l] = 1

    return Xtf_remap, Xtf_remap_trsnzp


def _expand_minimal_csirs_resource_indices(
    parameters: Any,
    table_row: int,
    location_pairs: list[tuple[int, int]],
    frequency_offsets: np.ndarray,
    subcarrier_offsets: np.ndarray,
    symbol_offsets: np.ndarray,
    frequency_density: float,
    even_resource_blocks: bool | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand minimal CSI-RS table offsets into ordered subcarrier and symbol indices."""
    subcarrier_indices: list[int] = []
    symbol_indices: list[int] = []
    has_second_symbol = table_row in (13, 14, 16, 17)
    for resource_block in range(
        int(parameters.StartRB), int(parameters.StartRB) + int(parameters.NrOfRBs)
    ):
        if frequency_density == 0.5 and (
            even_resource_blocks
            and resource_block % 2
            or (not even_resource_blocks and (not resource_block % 2))
        ):
            continue
        for location_index, location_pair in enumerate(location_pairs):
            subcarrier_base = (
                int(frequency_offsets[0] + location_pair[0])
                if table_row in (1, 4)
                else int(frequency_offsets[location_pair[0]])
            )
            symbol_base = int(
                (
                    parameters.SymbL1
                    if has_second_symbol and location_index >= len(location_pairs) / 2
                    else parameters.SymbL0
                )
                + location_pair[1]
            )
            for symbol_offset in symbol_offsets:
                for subcarrier_offset in subcarrier_offsets:
                    subcarrier_indices.append(
                        int(subcarrier_base + subcarrier_offset + resource_block * 12)
                    )
                    symbol_indices.append(int(symbol_base + symbol_offset))
    return (
        np.asarray(subcarrier_indices, dtype=np.int64),
        np.asarray(symbol_indices, dtype=np.int64),
    )


def _minimal_remap_indices(prm: Any, location: Any) -> tuple[np.ndarray, np.ndarray]:
    """Build remap-only indices for callers that provide the legacy minimal table."""
    row = int(prm.Row)
    pairs = _location_pairs(_table_row(location.KBarLBar, row), np)
    kp = np.asarray(_table_row(location.KPrime, row)).reshape(-1)
    lp = np.asarray(_table_row(location.LPrime, row)).reshape(-1)
    bits = _freq_domain_flip(prm.FreqDomain)

    density = int(prm.FreqDensity)
    if density == 0:
        rho, even = 0.5, True
    elif density == 1:
        rho, even = 0.5, False
    elif density == 2:
        rho, even = 1.0, None
    elif density == 3:
        rho, even = 3.0, None
    else:
        raise ValueError("FreqDensity is not supported")

    if row == 1:
        ki = np.flatnonzero(bits[:4])
    elif row == 2:
        ki = np.flatnonzero(bits[:12])
    elif row == 4:
        ki = 4 * np.flatnonzero(bits[:3])
    else:
        ki = 2 * np.flatnonzero(bits[:6])

    return _expand_minimal_csirs_resource_indices(
        parameters=prm,
        table_row=row,
        location_pairs=pairs,
        frequency_offsets=ki,
        subcarrier_offsets=kp,
        symbol_offsets=lp,
        frequency_density=rho,
        even_resource_blocks=even,
    )


def _table_row(values: Any, row: int):
    """Return a zero-based Python row from a MATLAB cell-array equivalent."""
    return values[int(row) - 1]


def _location_pairs(values: Any, np: Any) -> list[tuple[int, int]]:
    """Normalize KBar/LBar cells while retaining their MATLAB row order."""
    array = np.asarray(values)
    if array.dtype != object:
        return [tuple(int(value) for value in pair) for pair in array.reshape(-1, 2)]
    return [
        tuple(int(value) for value in np.asarray(pair).reshape(-1)) for pair in values
    ]


def _freq_domain_flip(FreqDomain: Any):
    if isinstance(FreqDomain, list):
        value = int("".join(str(int(bit)) for bit in FreqDomain), 2)
    else:
        value = int(FreqDomain)
    bits = [int(bit) for bit in f"{value:012b}"]
    return list(reversed(bits))
