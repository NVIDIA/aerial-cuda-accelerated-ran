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

"""Lazy public simulation API facade.

Configuration leaves live below :mod:`aerial_lls.sim` and must be importable while
catalogs are being resolved.  Loading the full execution API from this package
initializer created a catalogs -> configuration -> sim -> RUNSIM -> catalogs
cycle, so the curated facade is materialized only on first public API access.
"""

# Preserve compatibility initialization and rebinding order.
# isort: off
from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Iterator
# isort: on


if _TYPE_CHECKING:
    # Mirror the canonical static API without duplicating its export list.
    # Type-only imports keep configuration leaves independent of runtime API loading.
    from .api import *  # noqa: F403 - mirror canonical exports for static typing only


_API: ModuleType | None = None


def _load_api() -> ModuleType:
    global _API
    if _API is None:
        _API = import_module(".api", __name__)
    return _API


class _LazyExports(list[str]):
    """List-compatible view preserving the historical ``sim.__all__`` API."""

    def _values(self) -> list[str]:
        return _load_api().__all__

    def __iter__(self) -> Iterator[str]:
        return iter(self._values())

    def __len__(self) -> int:
        return len(self._values())

    def __getitem__(self, index):
        return self._values()[index]

    def __contains__(self, value: object) -> bool:
        return value in self._values()

    def __eq__(self, other: object) -> bool:
        return self._values() == other

    def __repr__(self) -> str:
        return repr(self._values())


__all__: list[str] = _LazyExports()


def __getattr__(name: str) -> object:
    return getattr(_load_api(), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_load_api().__all__))
