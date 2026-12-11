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

"""Stable graph input storage for GPU and pinned-CPU producers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .policy import DeviceContext
from .telemetry import RuntimeTelemetry


@dataclass(slots=True)
class GraphInputBuffer:
    """Fixed producer and device pointers owned by one prepared signature."""

    source: torch.Tensor
    device_value: torch.Tensor
    cpu_producer: bool

    def load(self, value: torch.Tensor) -> None:
        if value.shape != self.source.shape or value.dtype != self.source.dtype:
            raise ValueError("graph input shape or dtype changed")
        if self.cpu_producer:
            if value.device.type != "cpu":
                raise ValueError("pinned graph input requires a CPU producer")
            self.source.copy_(value)
        else:
            if value.device != self.source.device:
                raise ValueError("stable graph input device changed")
            self.source.copy_(value)

    def stage(self) -> torch.Tensor:
        """Issue the fixed-pointer device copy; call inside capture/replay."""

        if self.cpu_producer:
            self.device_value.copy_(self.source, non_blocking=True)
        elif self.device_value.data_ptr() != self.source.data_ptr():
            self.device_value.copy_(self.source)
        return self.device_value


class GraphInputArena:
    """Prepare fixed pinned/device graph operands outside the critical path."""

    def __init__(
        self, context: DeviceContext, telemetry: RuntimeTelemetry | None = None
    ) -> None:
        self.context = context
        self.telemetry = telemetry or RuntimeTelemetry()
        self._values: dict[str, GraphInputBuffer] = {}
        self._sealed = False

    def reserve(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        cpu_producer: bool = False,
    ) -> GraphInputBuffer:
        if self._sealed:
            raise RuntimeError("graph input arena is sealed")
        if not name or name in self._values:
            raise ValueError("graph input names must be unique and non-empty")
        if cpu_producer:
            source = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            device_value = torch.empty(shape, dtype=dtype, device=self.context.device)
            self.telemetry.increment("pinned_graph_input_count")
        else:
            source = torch.empty(shape, dtype=dtype, device=self.context.device)
            device_value = source
            self.telemetry.increment("stable_device_graph_input_count")
        value = GraphInputBuffer(source, device_value, cpu_producer)
        self._values[name] = value
        return value

    def seal(self) -> None:
        self._sealed = True

    def buffer(self, name: str) -> GraphInputBuffer:
        return self._values[name]


__all__ = ["GraphInputArena", "GraphInputBuffer"]
