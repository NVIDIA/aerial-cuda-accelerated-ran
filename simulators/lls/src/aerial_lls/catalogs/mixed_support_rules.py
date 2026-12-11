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

"""Expand compact MATLAB-style range and cycle rules for mixed-case maps.

Each rule is ``(first_case, stop_case_exclusive, repeating_values)``. Rules
are expanded in authored order because the compatibility layer preserves
MATLAB map insertion order. A one-case rule represents an explicit exception.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

MapRule = tuple[int, int, tuple[Any, ...]]


def expand_map_rules(
    rules: Mapping[str, Sequence[MapRule]],
) -> dict[str, tuple[tuple[int, Any], ...]]:
    """Build ordered map entries, keeping repeated mutable values distinct."""

    expanded = {}
    for name, spans in rules.items():
        entries = []
        for first, stop, values in spans:
            if stop <= first or not values:
                raise ValueError(f"invalid {name} map rule: {first}:{stop}")
            for offset, case_id in enumerate(range(first, stop)):
                entries.append((case_id, deepcopy(values[offset % len(values)])))
        expanded[name] = tuple(entries)
    return expanded
