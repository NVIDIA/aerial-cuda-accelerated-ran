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

"""Explicit lifetime contract for workspace-backed execution results."""

from __future__ import annotations

from typing import Protocol
from weakref import ref


class _ResultOwner(Protocol):
    @property
    def prepared(self) -> bool: ...

    @property
    def result_generation(self) -> int: ...


class ResultLease:
    """A view lease valid until the owning plan attempts another run or resets.

    The lease does not retain tensor storage independently. Callers that need
    an indefinite result lifetime must materialize the tensors they own before
    the next plan execution.
    """

    __slots__ = ("_owner", "generation")

    def __init__(self, owner: _ResultOwner, generation: int) -> None:
        self._owner = ref(owner)
        self.generation = int(generation)

    @property
    def valid(self) -> bool:
        owner = self._owner()
        return bool(
            owner is not None
            and owner.prepared
            and owner.result_generation == self.generation
        )

    @property
    def storage(self) -> str:
        return "workspace_view"

    @property
    def valid_until(self) -> str:
        return "next_run_attempt_or_reset"

    def assert_valid(self) -> None:
        if not self.valid:
            raise RuntimeError(
                "workspace-backed result lease was invalidated by plan reuse or reset"
            )


class DoubleBufferedResultLease(ResultLease):
    """View lease retained through one subsequent run using alternate storage."""

    @property
    def valid(self) -> bool:
        owner = self._owner()
        return bool(
            owner is not None
            and owner.prepared
            and self.generation <= owner.result_generation <= self.generation + 1
        )

    @property
    def storage(self) -> str:
        return "double_buffered_workspace_view"

    @property
    def valid_until(self) -> str:
        return "second_next_run_attempt_or_reset"
