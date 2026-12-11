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

"""Channel-neutral numerical stage boundary capture."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator

StageHook = Callable[[str], None]

_ACTIVE_STAGE_HOOK: ContextVar[StageHook | None] = ContextVar(
    "lls_active_numerical_stage_hook", default=None
)


@contextmanager
def numerical_stage_capture(hook: StageHook | None) -> Iterator[None]:
    """Bind one transaction checkpoint sink around numerical execution."""

    token = _ACTIVE_STAGE_HOOK.set(hook)
    try:
        yield
    finally:
        _ACTIVE_STAGE_HOOK.reset(token)


def numerical_stage(name: str) -> None:
    """Publish completion of one real numerical/component boundary."""

    if not name:
        raise ValueError("numerical stage name must not be empty")
    hook = _ACTIVE_STAGE_HOOK.get()
    if hook is not None:
        hook(name)


__all__ = ["StageHook", "numerical_stage", "numerical_stage_capture"]
