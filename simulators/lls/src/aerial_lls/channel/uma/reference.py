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

"""Owned conversion of gpu3gppchan's public exports, without loading the wheel."""

from __future__ import annotations

from dataclasses import fields
from math import prod
from numbers import Integral
from typing import Any

import torch

from .config import UmaConfig
from .state import UmaClusters, UmaLinkParameters, UmaRealization


def realization_from_reference(
    config: UmaConfig,
    link: Any,
    clusters: Any,
    *,
    sector_index: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> UmaRealization:
    """Copy exported reference link and cluster objects into owned Torch state.

    No wheel/CuPy import or RNG draw occurs. Source buffers may be reused after
    conversion; the result owns its tensor storage.

    Args:
        config: Fixed geometry, GCS orientation, arrays and synthesis policy
            matching the exported reference realization.
        link: One get_link_params_host()[i] export, with DS in nanoseconds.
        clusters: One get_cluster_params_host()[i] export. Delays are in
            nanoseconds; angles are degrees and phases are radians. Ray fields
            are flattened [cluster, ray], with twenty rays per cluster.
        sector_index: Sector phase vector to select, 0, 1 or 2. Each vector is
            flattened [cluster, ray, four polarization components].
        device: Torch device or device string for copied tensors.
        dtype: Real tensor precision, torch.float32 or torch.float64.

    Returns:
        Owned UmaRealization with cluster delays converted to seconds and
        tensor axes [cluster, ray] or [cluster, ray, polarization]. Scalar
        link.DS retains the reference's nanoseconds.
    """
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("state precision must be torch.float32 or torch.float64")
    if (
        isinstance(sector_index, bool)
        or not isinstance(sector_index, Integral)
        or not 0 <= sector_index < 3
    ):
        raise ValueError("sector_index must be 0, 1 or 2")
    if clusters.nRayPerCluster != 20 or not 1 <= clusters.nCluster <= 20:
        raise ValueError("UMa exports must contain 1–20 clusters with twenty rays each")
    count = clusters.nCluster
    if len(clusters.randomPhases) != 3:
        raise ValueError("reference randomPhases must contain three sector vectors")
    target = torch.device(device)

    def owned(
        value: Any, shape: tuple[int, ...], *, integer: bool = False
    ) -> torch.Tensor:
        # clone also protects ownership when callers pass tensors rather than lists.
        if integer:
            raw = torch.as_tensor(value, device=target)
            if not bool(torch.isfinite(raw).all()) or not bool(
                (raw == raw.to(torch.int64)).all()
            ):
                raise ValueError("reference cluster indices must be finite integers")
        tensor = torch.as_tensor(
            value, device=target, dtype=torch.int64 if integer else dtype
        )
        if tensor.numel() != prod(shape):
            raise ValueError(f"reference field must contain {prod(shape)} values")
        return tensor.reshape(shape).clone()

    native_link = UmaLinkParameters(
        **{
            descriptor.name: getattr(link, descriptor.name)
            for descriptor in fields(UmaLinkParameters)
        }
    )
    cluster_values = {}
    for name in ("phi_n_m_AoA", "phi_n_m_AoD", "theta_n_m_ZOA", "theta_n_m_ZOD", "xpr"):
        cluster_values[name] = owned(getattr(clusters, name), (count, 20))
    for name in ("phi_n_AoA", "phi_n_AoD", "theta_n_ZOA", "theta_n_ZOD"):
        cluster_values[name] = owned(getattr(clusters, name), (count,))
    native_clusters = UmaClusters(
        delays=owned(clusters.delays, (count,)) * 1e-9,
        powers=owned(clusters.powers, (count,)),
        strongest2clustersIdx=owned(clusters.strongest2clustersIdx, (2,), integer=True),
        randomPhases=owned(clusters.randomPhases[sector_index], (count, 20, 4)),
        **cluster_values,
    )
    return UmaRealization(config, native_link, native_clusters)
