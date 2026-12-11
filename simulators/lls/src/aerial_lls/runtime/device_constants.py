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

"""Bounded device copies of immutable configuration values."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Any, Callable

import torch

from .resources import active_runtime_resources

_DEVICE_TUPLES: OrderedDict[tuple[tuple[Any, ...], torch.dtype, str], torch.Tensor] = (
    OrderedDict()
)
_DEVICE_RESOURCES: OrderedDict[tuple[str, tuple[object, ...]], object] = OrderedDict()


def device_resource[ValueT](
    namespace: str,
    key: tuple[object, ...],
    builder: Callable[[], ValueT],
    *,
    family: str,
    kind: str = "device-constant",
    estimated_peak_bytes: int = 0,
) -> ValueT:
    """Resolve one immutable device value through the worker resource owner.

    Runtime-bound execution records every value in the worker registry.  The
    bounded process fallback preserves direct numerical-function compatibility
    for callers that intentionally execute without a ``DeviceRuntime``.
    """

    if not namespace or not family:
        raise ValueError("device-resource namespace and family must not be empty")
    cache_key = (namespace, key)
    resources = active_runtime_resources()
    if resources is not None:
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()
        return resources.get_or_create(
            f"{namespace}:{digest}",
            builder,
            kind=kind,
            family=family,
            estimated_peak_bytes=int(estimated_peak_bytes),
        )
    cached = _DEVICE_RESOURCES.get(cache_key)
    if cached is None:
        cached = builder()
        _DEVICE_RESOURCES[cache_key] = cached
        while len(_DEVICE_RESOURCES) > 1024:
            _DEVICE_RESOURCES.popitem(last=False)
    else:
        _DEVICE_RESOURCES.move_to_end(cache_key)
    return cached  # type: ignore[return-value]


def device_tuple(
    values: tuple[Any, ...], dtype: torch.dtype, device: str
) -> torch.Tensor:
    """Materialize a hashable immutable sequence once per device and dtype."""

    cache_key = (values, dtype, device)
    resources = active_runtime_resources()
    if resources is not None:
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()
        return resources.get_or_create(
            f"constant:tuple:{digest}",
            lambda: torch.as_tensor(values, dtype=dtype, device=torch.device(device)),
            kind="device-constant",
            family="shared",
            estimated_peak_bytes=len(values)
            * torch.empty((), dtype=dtype).element_size(),
        )
    cached = _DEVICE_TUPLES.get(cache_key)
    if cached is None:
        cached = torch.as_tensor(values, dtype=dtype, device=torch.device(device))
        _DEVICE_TUPLES[cache_key] = cached
        while len(_DEVICE_TUPLES) > 512:
            _DEVICE_TUPLES.popitem(last=False)
    else:
        _DEVICE_TUPLES.move_to_end(cache_key)
    return cached


_OWNER_VALUES: OrderedDict[tuple[object, ...], tuple[object, torch.Tensor]] = (
    OrderedDict()
)


def device_owner_value(
    owner: object,
    name: object,
    value: Any,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Cache an array owned by a prepared table/configuration object."""

    # Runtime snapshots may reconstruct an equivalent immutable owner object.
    # Key by the constant content, not Python identity, so reversible
    # preflight and the committed run resolve the same sealed resource.
    key = (
        f"{type(owner).__module__}.{type(owner).__qualname__}",
        name,
        _constant_fingerprint(value),
        dtype,
        str(device),
    )
    resources = active_runtime_resources()
    if resources is not None:
        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
        entry = resources.get_or_create(
            f"constant:owner:{digest}",
            lambda: (owner, torch.as_tensor(value, dtype=dtype, device=device)),
            kind="device-constant",
            family=type(owner).__name__,
        )
        return entry[1]
    entry = _OWNER_VALUES.get(key)
    if entry is not None:
        _OWNER_VALUES.move_to_end(key)
        return entry[1]
    cached = torch.as_tensor(value, dtype=dtype, device=device)
    # Retain a bounded strong owner reference for the lifetime of the cached
    # projection.  Identity is intentionally not part of lookup: graph warm-up
    # and capture can reconstruct equal immutable tuples, and a device copy
    # during capture is illegal.
    _OWNER_VALUES[key] = (owner, cached)
    while len(_OWNER_VALUES) > 256:
        _OWNER_VALUES.popitem(last=False)
    return cached


def _constant_fingerprint(value: object) -> tuple[object, ...]:
    shape = getattr(value, "shape", None)
    data_type = getattr(value, "dtype", None)
    to_bytes = getattr(value, "tobytes", None)
    if shape is not None and data_type is not None and callable(to_bytes):
        digest = hashlib.sha256(to_bytes()).hexdigest()
        return (
            type(value).__qualname__,
            tuple(int(item) for item in shape),
            str(data_type),
            digest,
        )
    if isinstance(value, torch.Tensor):
        host = value.detach().contiguous().cpu()
        digest = hashlib.sha256(host.numpy().tobytes()).hexdigest()
        return (
            "Tensor",
            tuple(int(item) for item in host.shape),
            str(host.dtype),
            digest,
        )
    if isinstance(value, (tuple, list)):
        return (
            type(value).__qualname__,
            *(_constant_fingerprint(item) for item in value),
        )
    return (type(value).__qualname__, repr(value))


__all__ = ["device_owner_value", "device_resource", "device_tuple"]
