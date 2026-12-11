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

"""Private, runner-owned host materialization after CUDA graph replay."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import fields, is_dataclass
from typing import Any, Callable

_ACTIVE_GRAPH_COMPLETION: ContextVar[Any] = ContextVar(
    "lls_graph_result_completion", default=None
)


class _GraphResultCompletion:
    def __init__(self) -> None:
        self._callbacks: dict[int, tuple[Any, Callable[[], Any]]] = {}

    @contextmanager
    def recording(self):
        # Warmups and capture each build their own result objects. Keep only
        # the last invocation's closures and device validity storage alive.
        self._callbacks.clear()
        token = _ACTIVE_GRAPH_COMPLETION.set(self)
        try:
            yield
        finally:
            _ACTIVE_GRAPH_COMPLETION.reset(token)

    def complete(self, output):
        if not self._callbacks:
            return output
        replacements = {}
        for key, (original, finalize) in self._callbacks.items():
            updated = finalize()
            if updated is not original:
                replacements[key] = updated
        if not replacements:
            return output
        return _replace_graph_results(output, replacements)

    def clear(self) -> None:
        self._callbacks.clear()


def _defer_graph_result(result, finalize: Callable[[], Any]) -> bool:
    completion = _ACTIVE_GRAPH_COMPLETION.get()
    if completion is None:
        return False
    completion._callbacks[id(result)] = (result, finalize)
    return True


def _replace_graph_results(value, replacements):
    if id(value) in replacements:
        return replacements[id(value)]
    if isinstance(value, dict):
        result = value.copy()
        for key, child in value.items():
            result[key] = _replace_graph_results(child, replacements)
        return result
    if isinstance(value, list):
        return [_replace_graph_results(child, replacements) for child in value]
    if isinstance(value, tuple):
        children = tuple(_replace_graph_results(child, replacements) for child in value)
        return type(value)(*children) if hasattr(value, "_fields") else children
    if is_dataclass(value) and not isinstance(value, type):
        return _replace_graph_dataclass_results(value, replacements)
    return value


def _replace_graph_dataclass_results(value, replacements):
    changes = {}
    for field in fields(value):
        original = getattr(value, field.name)
        updated = _replace_graph_results(original, replacements)
        if updated is not original:
            changes[field.name] = updated
    if not changes:
        return value
    # Preserve init=False fields and avoid rerunning user __post_init__ code
    # while replacing a completed child in an otherwise stable result object.
    result = copy(value)
    for name, updated in changes.items():
        object.__setattr__(result, name, updated)
    return result
