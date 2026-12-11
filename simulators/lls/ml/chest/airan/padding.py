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

"""Allocation-type-aware pilot padding shared by the two inference backends."""

from __future__ import annotations

import torch


def cdm_layers(ports: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Select layers sharing a comb with their frequency-domain OCC partner."""
    cdm = torch.empty(len(ports), dtype=torch.bool, device=device)
    for layer, port in enumerate(ports):
        cdm[layer].fill_((port ^ 1) in ports)
    return cdm


def source_rows(
    n_pilots: int,
    start: int,
    rows: int,
    cdm: torch.Tensor,
    padding: str,
) -> torch.Tensor:
    """Return one source-pilot index per sample and padded frequency row."""
    relative = torch.arange(rows, device=cdm.device) - start
    replicate = relative.clamp(0, n_pilots - 1).expand(cdm.numel(), -1)
    if padding == "replicate":
        return replicate
    if padding != "type_aware":
        raise ValueError(f"unknown pilot padding {padding!r}")
    if n_pilots < 2 or n_pilots % 2 or start % 2:
        raise ValueError("type-aware padding requires an even band width and start")
    last_pair = n_pilots - 2
    edge_pair = torch.where(
        relative < 0,
        relative.remainder(2),
        torch.where(
            relative >= n_pilots,
            last_pair + (relative - last_pair).remainder(2),
            relative,
        ),
    )
    return torch.where(cdm.reshape(-1, 1), edge_pair, replicate)
