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

"""Small helpers for MATLAB-like structs used by the line-by-line port."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class MatlabStruct(dict[str, Any]):
    """Dictionary with MATLAB struct-like dot access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def copy(self) -> "MatlabStruct":
        return MatlabStruct(self)


def struct(**fields: Any) -> MatlabStruct:
    """Create a MATLAB-like struct."""

    return MatlabStruct(fields)


def matlab_first(value: Any) -> Any:
    """Return MATLAB ``value(1)`` for either a scalar or an array-like value."""

    if isinstance(value, (list, tuple)):
        return value[0]
    try:
        shape = value.shape
    except AttributeError:
        return value
    if shape == ():
        return value.item()
    return value.reshape(-1)[0]


def to_plain(value: Any) -> Any:
    """Recursively convert MATLAB-like structs into builtin Python objects."""

    if isinstance(value, Mapping):
        return {key: to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_plain(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_plain(item) for item in value)
    return value


def from_plain(value: Any) -> Any:
    """Recursively convert builtin mappings to MATLAB-like structs."""

    if isinstance(value, Mapping):
        return MatlabStruct({str(key): from_plain(item) for key, item in value.items()})
    if isinstance(value, list):
        return [from_plain(item) for item in value]
    if isinstance(value, tuple):
        return tuple(from_plain(item) for item in value)
    return value
