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

"""Shared workspace projections for multi-PDU PUSCH artifacts."""

from __future__ import annotations

import h5py
import numpy as np

from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.indications import artifact_dmrs_positions


def _complex_values(value: np.ndarray) -> np.ndarray:
    if value.dtype.fields:
        return value["re"].astype(np.float32) + 1j * value["im"].astype(np.float32)
    return np.asarray(value)


def _allocate_ree_inverse_workspace(
    parts: list[np.ndarray],
) -> tuple[np.ndarray, int]:
    """Allocate the rank-aware inverse-Ree workspace and return its antenna count."""
    max_rank = max(part.ndim for part in parts)
    receive_antennas = max(part.shape[-2] if part.ndim >= 3 else 1 for part in parts)
    if max_rank == 4:
        dmrs_positions = max(part.shape[0] if part.ndim == 4 else 1 for part in parts)
        output = np.zeros((dmrs_positions, 273, receive_antennas, 12), dtype=np.float32)
    else:
        output = np.zeros((273, receive_antennas, 12), dtype=np.float32)
    return output, receive_antennas


def merge_ree_inverse_workspaces(
    handles: list[h5py.File], configs: tuple[PuschCaseConfig, ...]
) -> np.ndarray:
    """Assemble LLS's group/layer-aware inverse-Ree input workspace."""

    parts = [handle["Ree_inv_ULPIA_input"][()] for handle in handles]
    output, receive_antennas = _allocate_ree_inverse_workspace(parts)

    grouped: dict[int, list[int]] = {}
    for index, config in enumerate(configs):
        grouped.setdefault(config.ue_group_index, []).append(index)
    for indices in grouped.values():
        layer_offset = 0
        for index in indices:
            config = configs[index]
            part = parts[index]
            if output.ndim == 4 and part.ndim == 3:
                part = part[None]
            layer_count = min(config.allocation.layers, receive_antennas - layer_offset)
            start = config.allocation.bwp_start + config.allocation.rb_start
            stop = start + config.allocation.rb_size
            if output.ndim == 3:
                output[start:stop, layer_offset : layer_offset + layer_count, :] = part[
                    start:stop, :layer_count, :
                ]
            else:
                positions = min(part.shape[0], artifact_dmrs_positions(config))
                output[
                    :positions,
                    start:stop,
                    layer_offset : layer_offset + layer_count,
                    :,
                ] = part[:positions, start:stop, :layer_count, :]
            layer_offset += layer_count
    return output


def merge_x72_workspaces(
    handles: list[h5py.File],
    configs: tuple[PuschCaseConfig, ...],
    *,
    projected_values: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Assemble LLS's group/layer-aware full-precision ULPIA workspace."""

    if projected_values is None:
        parts = [
            _complex_values(
                handle[
                    "X_ULPIA_input"
                    if "X_ULPIA_input" in handle
                    else "X_ULPIA_input_fp16"
                ][()]
            )
            for handle in handles
        ]
    else:
        if len(projected_values) != len(handles):
            raise ValueError("projected ULPIA inputs do not align with handles")
        parts = [np.asarray(value, dtype=np.complex64) for value in projected_values]
    first = parts[0][None, ...] if parts[0].ndim == 2 else parts[0]
    ree_parts = [handle["Ree_inv_ULPIA_input"][()] for handle in handles]
    receive_antennas = max(
        part.shape[-2] if part.ndim >= 3 else 1 for part in ree_parts
    )
    output = np.zeros(
        (receive_antennas, first.shape[1], first.shape[2]),
        dtype=np.complex64,
    )
    grouped: dict[int, list[int]] = {}
    for index, config in enumerate(configs):
        grouped.setdefault(config.ue_group_index, []).append(index)
    for indices in grouped.values():
        layer_offset = 0
        for index in indices:
            config = configs[index]
            part = parts[index]
            if part.ndim == 2:
                part = part[None]
            layer_count = min(
                config.allocation.layers,
                output.shape[0] - layer_offset,
            )
            start = 12 * (config.allocation.bwp_start + config.allocation.rb_start)
            stop = start + 12 * config.allocation.rb_size
            output[layer_offset : layer_offset + layer_count, :, start:stop] = part[
                :layer_count, :, start:stop
            ]
            layer_offset += layer_count
    return output


__all__ = ["merge_ree_inverse_workspaces", "merge_x72_workspaces"]
