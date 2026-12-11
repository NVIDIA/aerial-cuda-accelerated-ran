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

"""Complete translation of ``nr_matlab/shared/updateStruct.m``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aerial_lls.interop.matlab.structure import from_plain


def updateStruct(destination: Any, source: Any) -> Any:
    """Recursively update fields that already exist in ``destination``.

    MATLAB deliberately ignores unknown fields and struct/non-struct type
    mismatches after printing ``<field> is not found``. That behavior is
    retained for configuration compatibility.
    """

    return _recfun(destination, from_plain(source))


def _recfun(destination: Any, source: Any) -> Any:
    if not isinstance(destination, Mapping) or not isinstance(source, Mapping):
        return destination

    for name, source_value in source.items():
        if name not in destination:
            print(f"{name} is not found")
            continue
        destination_value = destination[name]
        destination_is_struct = isinstance(destination_value, Mapping)
        source_is_struct = isinstance(source_value, Mapping)
        if destination_is_struct and source_is_struct:
            destination[name] = _recfun(destination_value, source_value)
        elif not destination_is_struct and not source_is_struct:
            destination[name] = _merge_cell_like(destination_value, source_value)
        else:
            print(f"{name} is not found")
    return destination


def _merge_cell_like(destination: Any, source: Any) -> Any:
    if not isinstance(source, list):
        return source
    if not source:
        return []

    if all(isinstance(item, Mapping) for item in source):
        existing = destination if isinstance(destination, list) else []
        merged: list[Any] = []
        for index, item in enumerate(source):
            if index < len(existing) and isinstance(existing[index], Mapping):
                merged.append(_recfun(existing[index], item))
            else:
                merged.append(_recfun(from_plain(item), item))
        return merged

    scalar_cell = all(_matlab_length(item) == 1 for item in source)
    if not scalar_cell:
        return source
    return list(source)


def recfun(destination: Any, source: Any) -> Any:
    """File-local MATLAB subfunction exposed for translation fidelity."""

    return _recfun(destination, from_plain(source))


def _matlab_length(value: Any) -> int:
    if isinstance(value, (str, bytes, list, tuple, Mapping)):
        return len(value)
    return 1
