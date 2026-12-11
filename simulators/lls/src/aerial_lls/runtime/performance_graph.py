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

"""Bounded, plan-owned CUDA graph cache for repeated performance signatures."""

from __future__ import annotations

from collections.abc import Callable
from threading import get_ident
from typing import TypeVar

import torch

from .cuda_graph import CudaGraphRunner, TensorTree
from .numerical_policy import active_plan_cache_bytes
from .telemetry import RuntimeTelemetry

OutputT = TypeVar("OutputT")


class PerformanceGraphCache:
    """Own CUDA graph executables for one performance point and one thread.

    ``bounded=False`` and ``enforce_owner=False`` retain legacy manual-cache
    policy for callers whose lifecycle already owns admission and thread access.

    Keys describe only fixed numerical structure.  Frame number, absolute slot,
    payload, SNR, noise, and fading coefficients must cross the boundary as
    device tensors so cache size is independent of the requested frame count.
    """

    def __init__(
        self,
        *,
        telemetry: RuntimeTelemetry,
        stream: torch.cuda.Stream,
        warmup: int,
        counter_prefix: str,
        max_signatures: int = 256,
        max_memory_bytes: int | None = None,
        bounded: bool = True,
        enforce_owner: bool = True,
    ) -> None:
        if warmup < 0:
            raise ValueError("performance graph warmup must be nonnegative")
        if not counter_prefix:
            raise ValueError("performance graph counter prefix must be nonempty")
        if max_signatures < 1:
            raise ValueError("performance graph signature limit must be positive")
        self._bounded = bounded
        self._enforce_owner = enforce_owner
        self._telemetry = telemetry
        self._stream = stream
        self._warmup = int(warmup)
        self._counter_prefix = str(counter_prefix)
        self._max_signatures = int(max_signatures)
        self._max_memory_bytes = (
            active_plan_cache_bytes()
            if max_memory_bytes is None
            else int(max_memory_bytes)
        )
        if self._max_memory_bytes < 1:
            raise ValueError("performance graph memory limit must be positive")
        self._owner_thread_id = get_ident()
        self._runners: dict[object, CudaGraphRunner[object]] = {}

    @property
    def signature_count(self) -> int:
        return len(self._runners)

    @property
    def keys(self) -> tuple[object, ...]:
        return tuple(self._runners)

    def execute(
        self,
        key: object,
        function: Callable[[TensorTree], OutputT],
        inputs: TensorTree,
        *,
        rng_generator: torch.Generator | None = None,
        stable_inputs: bool = False,
        warmup: int | None = None,
    ) -> OutputT:
        self._require_owner()
        runner = self._runners.get(key)
        if runner is None:
            if self._bounded and len(self._runners) >= self._max_signatures:
                self._telemetry.increment(
                    f"{self._counter_prefix}_graph_signature_limit_count"
                )
                raise RuntimeError(
                    f"{self._counter_prefix} performance graph signature "
                    f"limit {self._max_signatures} exceeded"
                )
            runner = CudaGraphRunner(
                function,
                telemetry=self._telemetry,
                warmup=self._warmup if warmup is None else warmup,
                rng_generator=rng_generator,
                allow_fallback=False,
                stream=self._stream,
                stable_inputs=stable_inputs,
            )
            self._runners[key] = runner  # type: ignore[assignment]
            self._telemetry.increment(f"{self._counter_prefix}_graph_signature_count")
        output = runner(inputs)
        if self._bounded:
            memory_bytes = sum(value.memory_bytes for value in self._runners.values())
            if memory_bytes > self._max_memory_bytes:
                runner.reset()
                del self._runners[key]
                self._telemetry.increment(
                    f"{self._counter_prefix}_graph_memory_limit_count"
                )
                raise RuntimeError(
                    f"{self._counter_prefix} performance graph cache requires "
                    f"{memory_bytes} bytes, exceeding its "
                    f"{self._max_memory_bytes}-byte limit"
                )
        return output  # type: ignore[return-value]

    def close(self) -> None:
        self._require_owner()
        # Complete every replay before graph executables and their private
        # pools are destroyed.  This also prevents a delayed Python graph
        # destructor from invalidating capture in the next performance point.
        self._stream.synchronize()
        self.reset()

    def reset(self) -> None:
        """Release runners without adding synchronization to the caller lifecycle."""
        self._require_owner()
        for runner in self._runners.values():
            runner.reset()
        self._runners.clear()

    def _require_owner(self) -> None:
        if self._enforce_owner and get_ident() != self._owner_thread_id:
            raise RuntimeError("performance graph cache used from a non-owner thread")


__all__ = ["PerformanceGraphCache"]
