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

"""Stable tensor workspace used by prepare-once/run-many plans."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable

import torch

from .policy import DeviceContext
from .telemetry import RuntimeTelemetry


@dataclass(frozen=True, slots=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device


class TensorWorkspace:
    """Own named tensors and reject unplanned allocation after sealing."""

    def __init__(self, context: DeviceContext, telemetry: RuntimeTelemetry) -> None:
        self._context = context
        self._telemetry = telemetry
        self._tensors: dict[str, torch.Tensor] = {}
        self._specs: dict[str, TensorSpec] = {}
        self._sealed = False

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    @property
    def allocated_bytes(self) -> int:
        return sum(
            value.numel() * value.element_size() for value in self._tensors.values()
        )

    @property
    def specs(self) -> dict[str, TensorSpec]:
        return dict(self._specs)

    def reserve(
        self,
        name: str,
        shape: Iterable[int],
        *,
        dtype: torch.dtype | None = None,
        zero: bool = False,
    ) -> torch.Tensor:
        if not name:
            raise ValueError("workspace tensor name must not be empty")
        resolved_shape = tuple(int(size) for size in shape)
        if any(size < 0 for size in resolved_shape):
            raise ValueError("workspace dimensions must be non-negative")
        resolved_dtype = dtype or self._context.policy.real_dtype
        spec = TensorSpec(resolved_shape, resolved_dtype, self._context.device)
        existing = self._tensors.get(name)
        if existing is not None:
            if self._specs[name] != spec:
                raise ValueError(
                    f"workspace tensor {name!r} already has spec {self._specs[name]}; "
                    f"requested {spec}"
                )
            if zero:
                existing.zero_()
            return existing
        if self._sealed:
            raise RuntimeError(f"workspace is sealed; cannot allocate {name!r}")
        factory = torch.zeros if zero else torch.empty
        tensor = factory(
            resolved_shape, dtype=resolved_dtype, device=self._context.device
        )
        self._tensors[name] = tensor
        self._specs[name] = spec
        self._telemetry.increment("workspace_allocation_count")
        self._telemetry.increment(
            "workspace_allocated_bytes", tensor.numel() * tensor.element_size()
        )
        return tensor

    def tensor(self, name: str) -> torch.Tensor:
        try:
            return self._tensors[name]
        except KeyError as error:
            raise KeyError(f"unknown workspace tensor: {name!r}") from error

    def copy_from(self, name: str, value: torch.Tensor) -> torch.Tensor:
        target = self.tensor(name)
        if (
            target.shape != value.shape
            or target.dtype != value.dtype
            or target.device != value.device
        ):
            raise ValueError(
                "workspace copy requires matching shape, dtype, and device"
            )
        target.copy_(value)
        return target

    def seal(self) -> None:
        self._sealed = True

    def reset(self, *, release: bool = True) -> None:
        if release:
            self._tensors.clear()
            self._specs.clear()
        else:
            for tensor in self._tensors.values():
                tensor.zero_()
        self._sealed = False
        self._telemetry.increment("workspace_reset_count")


class TensorArena(TensorWorkspace):
    """Plan-owned named storage with explicit double-buffered result slots."""

    def reserve_double_buffer(
        self,
        name: str,
        shape: Iterable[int],
        *,
        dtype: torch.dtype | None = None,
        zero: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.reserve(f"{name}.0", shape, dtype=dtype, zero=zero),
            self.reserve(f"{name}.1", shape, dtype=dtype, zero=zero),
        )

    def result_buffer(self, name: str, generation: int) -> torch.Tensor:
        if generation < 1:
            raise ValueError("result-buffer generation must be positive")
        return self.tensor(f"{name}.{(generation - 1) % 2}")

    @contextmanager
    def allocation_census(self, *, allowed_growth_bytes: int = 0):
        """Fail when a sealed CUDA hot path grows live allocation unexpectedly."""

        if not self.sealed:
            raise RuntimeError("allocation census requires a sealed tensor arena")
        if allowed_growth_bytes < 0:
            raise ValueError("allowed allocation growth must be non-negative")
        device = self._context.device
        before = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
        try:
            yield
        finally:
            after = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
            growth = max(0, after - before)
            self._telemetry.increment("arena_allocation_census_count")
            self._telemetry.increment("arena_hot_path_growth_bytes", growth)
            if growth > allowed_growth_bytes:
                self._telemetry.increment("arena_unplanned_allocation_count")
                raise RuntimeError(
                    "sealed tensor arena observed unplanned hot-path allocation: "
                    f"{growth} bytes > {allowed_growth_bytes} bytes"
                )
