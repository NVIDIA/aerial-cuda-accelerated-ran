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

"""Flat integer sequence operations used by MATLAB mixed-channel CFG rows.

These mirror the one-dimensional ``ones``/``repelem``/``repmat`` expressions
in the MATLAB DLMIX and ULMIX channel tables. They return lists because the
original cell-array translations contain lists, not tuples.
"""

from __future__ import annotations

from collections.abc import Iterable


def repeat_value(value: int, count: int) -> list[int]:
    """Return a constant-valued row, as with MATLAB ``value * ones``."""

    return [value] * count


def repeat_each(values: Iterable[int], count: int) -> list[int]:
    """Repeat each element consecutively, as with MATLAB ``repelem``."""

    return [value for value in values for _ in range(count)]


def tile(values: Iterable[int], count: int) -> list[int]:
    """Repeat the full row, as with one-dimensional MATLAB ``repmat``."""

    return list(values) * count
