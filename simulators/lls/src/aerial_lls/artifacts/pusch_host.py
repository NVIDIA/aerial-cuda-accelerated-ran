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

"""Slot-scoped host views and projection cache for PUSCH artifacts."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.fronthaul.compression import oran_compress
from aerial_lls.pusch.config import PuschCaseConfig

ArtifactCache = dict[tuple[object, ...], object]


def tensor_identity(value: torch.Tensor) -> tuple[object, ...]:
    """Identify an exact tensor view without synchronizing or hashing it."""

    return (
        str(value.device),
        str(value.dtype),
        int(value.data_ptr()),
        int(value.storage_offset()),
        tuple(value.shape),
        tuple(value.stride()),
    )


def cache_identity(
    value: torch.Tensor, cache: ArtifactCache | None
) -> tuple[object, ...]:
    identity = tensor_identity(value)
    if cache is None:
        return identity
    alias = cache.get(("alias", *identity))
    return alias if isinstance(alias, tuple) else identity


def alias_equal_tensors(values: tuple[torch.Tensor, ...], cache: ArtifactCache) -> None:
    """Alias distinct tensor storage only after bit-exact GPU comparison."""

    representatives: list[torch.Tensor] = []
    for value in values:
        identity = tensor_identity(value)
        for representative in representatives:
            if (
                value.shape == representative.shape
                and value.dtype == representative.dtype
                and value.device == representative.device
                and torch.equal(value, representative)
            ):
                cache[("alias", *identity)] = tensor_identity(representative)
                break
        else:
            representatives.append(value)


def host_snapshot(
    value: torch.Tensor,
    cache: ArtifactCache | None,
) -> np.ndarray:
    """Reuse a host view while the artifact scope keeps source tensors stable.

    CPU tensors share storage with the writable ndarray; CUDA tensors copy to
    host. The caller owns the cache lifetime and must discard it before source
    mutation or storage reuse. Explicitly registered equal-tensor aliases reuse
    the representative view. This cache does not track tensor versions."""

    if cache is None:
        return value.detach().cpu().numpy()
    key = ("host", *cache_identity(value, cache))
    cached = cache.get(key)
    if cached is None:
        cached = value.detach().cpu().numpy()
        cache[key] = cached
    assert isinstance(cached, np.ndarray)
    return cached


def oran_projection(
    value: torch.Tensor,
    config: PuschCaseConfig,
    cache: ArtifactCache | None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Reuse exact O-RAN projections for slot-shared receive grids."""

    key = (
        "oran",
        *cache_identity(value, cache),
        config.oran_maximum_resource_elements,
        config.maximum_uplink_amplitude,
    )
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached  # type: ignore[return-value]
    projected = oran_compress(
        host_snapshot(value, cache),
        1,
        maximum_resource_elements=config.oran_maximum_resource_elements,
        maximum_uplink_amplitude=config.maximum_uplink_amplitude,
    )
    if cache is not None:
        cache[key] = projected
    return projected


__all__ = [
    "ArtifactCache",
    "alias_equal_tensors",
    "host_snapshot",
    "oran_projection",
]
