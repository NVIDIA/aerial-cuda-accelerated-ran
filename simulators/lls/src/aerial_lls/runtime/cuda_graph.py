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

"""Raw, resettable CUDA-graph replay for nested tensor inputs and outputs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from threading import get_ident
from typing import Any as Any
from typing import cast

import torch

from .graph_completion import _GraphResultCompletion
from .telemetry import RuntimeTelemetry

type TensorTree = (
    torch.Tensor
    | list["TensorTree"]
    | tuple["TensorTree", ...]
    | dict[str, "TensorTree"]
)


def _clone_tree(tree: TensorTree) -> TensorTree:
    if isinstance(tree, torch.Tensor):
        return tree.detach().clone()
    if isinstance(tree, list):
        return [_clone_tree(value) for value in tree]
    if isinstance(tree, tuple):
        return tuple(_clone_tree(value) for value in tree)
    if isinstance(tree, Mapping):
        return {key: _clone_tree(value) for key, value in tree.items()}
    raise TypeError(f"unsupported tensor-tree node: {type(tree).__name__}")


def _tensors(tree: TensorTree) -> list[torch.Tensor]:
    if isinstance(tree, torch.Tensor):
        return [tree]
    if isinstance(tree, Mapping):
        return [tensor for value in tree.values() for tensor in _tensors(value)]
    if isinstance(tree, (list, tuple)):
        return [tensor for value in tree for tensor in _tensors(value)]
    raise TypeError(f"unsupported tensor-tree node: {type(tree).__name__}")


def _copy_tree(target: TensorTree, source: TensorTree, path: str = "input") -> None:
    if isinstance(target, torch.Tensor) and isinstance(source, torch.Tensor):
        if (
            target.shape != source.shape
            or target.dtype != source.dtype
            or target.device != source.device
        ):
            raise ValueError(
                f"{path} shape/dtype/device changed after capture: expected "
                f"{tuple(target.shape)}/{target.dtype}/{target.device}, got "
                f"{tuple(source.shape)}/{source.dtype}/{source.device}"
            )
        target.copy_(source)
        return
    if isinstance(target, dict) and isinstance(source, Mapping):
        if tuple(target) != tuple(source):
            raise ValueError(f"{path} mapping keys changed after capture")
        for key in target:
            _copy_tree(target[key], source[key], f"{path}.{key}")
        return
    if isinstance(target, (list, tuple)) and isinstance(source, type(target)):
        if len(target) != len(source):
            raise ValueError(f"{path} sequence length changed after capture")
        for index, (target_value, source_value) in enumerate(
            zip(target, source, strict=True)
        ):
            _copy_tree(target_value, source_value, f"{path}[{index}]")
        return
    raise ValueError(f"{path} tensor-tree structure changed after capture")


def _validate_stable_tree(
    target: TensorTree, source: TensorTree, path: str = "input"
) -> None:
    if isinstance(target, torch.Tensor) and isinstance(source, torch.Tensor):
        if (
            target.shape != source.shape
            or target.dtype != source.dtype
            or target.device != source.device
            or target.data_ptr() != source.data_ptr()
        ):
            raise ValueError(f"{path} stable CUDA graph input changed after capture")
        return
    if isinstance(target, dict) and isinstance(source, Mapping):
        if tuple(target) != tuple(source):
            raise ValueError(f"{path} mapping keys changed after capture")
        for key in target:
            _validate_stable_tree(target[key], source[key], f"{path}.{key}")
        return
    if isinstance(target, (list, tuple)) and isinstance(source, type(target)):
        if len(target) != len(source):
            raise ValueError(f"{path} sequence length changed after capture")
        for index, (target_value, source_value) in enumerate(
            zip(target, source, strict=True)
        ):
            _validate_stable_tree(target_value, source_value, f"{path}[{index}]")
        return
    raise ValueError(f"{path} tensor-tree structure changed after capture")


class CudaGraphRunner[OutputT]:
    """Capture one fixed-structure tensor tree and replay into stable outputs."""

    def __init__(
        self,
        function: Callable[[TensorTree], OutputT],
        *,
        telemetry: RuntimeTelemetry | None = None,
        warmup: int = 3,
        rng_generator: torch.Generator | None = None,
        allow_fallback: bool = False,
        stream: torch.cuda.Stream | None = None,
        stable_inputs: bool = False,
    ) -> None:
        if warmup < 0:
            raise ValueError("warmup must be non-negative")
        self._function = function
        self._telemetry = telemetry or RuntimeTelemetry()
        self._warmup = int(warmup)
        self._rng_generator = rng_generator
        self._allow_fallback = allow_fallback
        self._stream = stream
        self._stable_inputs = bool(stable_inputs)
        self._owner_thread_id = get_ident()
        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_input: TensorTree | None = None
        self._static_output: OutputT | None = None
        self._fallback = False
        self._memory_bytes = 0
        self._invalidation_reason: str | None = None
        self._result_completion = _GraphResultCompletion()

    @property
    def captured(self) -> bool:
        return self._graph is not None

    @property
    def telemetry(self) -> RuntimeTelemetry:
        return self._telemetry

    @property
    def memory_bytes(self) -> int:
        return self._memory_bytes

    @property
    def invalidation_reason(self) -> str | None:
        return self._invalidation_reason

    def __call__(self, inputs: TensorTree) -> OutputT:
        if get_ident() != self._owner_thread_id:
            raise RuntimeError("CUDA graph runner used from a non-owner thread")
        if self._fallback:
            self._telemetry.increment("graph_fallback_execution_count")
            return self._function(inputs)
        if self._graph is None:
            try:
                self._capture(inputs)
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
                self.reset()
                self._invalidation_reason = reason
                self._telemetry.increment("graph_fallback_count")
                if not self._allow_fallback:
                    raise
                self._fallback = True
                if any(tensor.device.type == "cpu" for tensor in _tensors(inputs)):
                    self._telemetry.increment("cpu_fallback_count")
                return self._function(inputs)
        assert self._static_input is not None
        assert self._graph is not None
        if self._stable_inputs:
            _validate_stable_tree(self._static_input, inputs)
        else:
            _copy_tree(self._static_input, inputs)
        if self._stream is None:
            self._graph.replay()
        else:
            # Input staging and stable-input producers run on the caller's
            # stream. Order replay after those writes on every execution.
            current = torch.cuda.current_stream(self._stream.device)
            self._stream.wait_stream(current)
            with torch.cuda.stream(self._stream):
                self._graph.replay()
            # The graph owns a private non-default stream.  Callers consume
            # the returned stable output on their current stream, so publish
            # an explicit dependency before returning.  Without this edge a
            # following plan (or runner teardown) can race an in-flight replay;
            # the combined performance suite exposed that as an otherwise
            # nondeterministic ``cudaErrorStreamCaptureInvalidated``.
            if current != self._stream:
                current.wait_stream(self._stream)
        self._telemetry.increment("graph_replay_count")
        return cast("OutputT", self._result_completion.complete(self._static_output))

    def _capture_function(self, inputs: TensorTree) -> OutputT:
        with self._result_completion.recording():
            return self._function(inputs)

    def _capture(self, inputs: TensorTree) -> None:
        tensors = _tensors(inputs)
        if not tensors:
            raise ValueError("CUDA graph inputs must contain at least one tensor")
        if any(not tensor.is_cuda for tensor in tensors):
            raise ValueError(
                "CudaGraphRunner requires every input tensor to be on CUDA"
            )
        devices = {tensor.device for tensor in tensors}
        if len(devices) != 1:
            raise ValueError("all CUDA graph inputs must belong to one device")
        device = next(iter(devices))
        allocated_before = torch.cuda.memory_allocated(device)
        self._static_input = inputs if self._stable_inputs else _clone_tree(inputs)
        rng_state = (
            self._rng_generator.clone_state()
            if self._rng_generator is not None
            else None
        )
        if self._stream is None or self._stream == torch.cuda.default_stream(device):
            # Capture is illegal on CUDA's default stream.  Callers commonly
            # forward their current stream, which is the default stream in
            # top-level and mixed-channel workflows.  Lazily replace it with
            # a private stream once the input device is known; the runner
            # retains ownership for every later replay.
            self._stream = torch.cuda.Stream(device=device)
        capture_stream = self._stream
        if torch.device(capture_stream.device) != device:
            raise ValueError("CUDA graph stream belongs to a different device")
        current = torch.cuda.current_stream(device)
        capture_stream.wait_stream(current)
        with torch.cuda.stream(capture_stream):
            for _ in range(self._warmup):
                self._capture_function(self._static_input)
                self._telemetry.increment("graph_warmup_count")
        current.wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        if self._rng_generator is not None:
            assert rng_state is not None
            self._rng_generator.graphsafe_set_state(rng_state)
            graph.register_generator_state(self._rng_generator)
        with self._telemetry.measure("graph_capture_submission_seconds"):
            with torch.cuda.graph(graph, stream=capture_stream):
                self._static_output = self._capture_function(self._static_input)
        self._graph = graph
        self._memory_bytes = max(
            0, torch.cuda.memory_allocated(device) - allocated_before
        )
        self._telemetry.increment("graph_memory_bytes", self._memory_bytes)
        self._telemetry.increment("graph_capture_count")

    def reset(self) -> None:
        if get_ident() != self._owner_thread_id:
            raise RuntimeError("CUDA graph runner reset from a non-owner thread")
        self._result_completion.clear()
        if self._graph is not None and hasattr(self._graph, "reset"):
            self._graph.reset()
        self._graph = None
        self._static_input = None
        self._static_output = None
        self._fallback = False
        self._memory_bytes = 0
        self._invalidation_reason = None
        self._telemetry.increment("graph_reset_count")
