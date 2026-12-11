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

"""Donor-compatible MATLAB structure vector projection."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any, TypeVar

import numpy as np

_MappingT = TypeVar("_MappingT", bound=MutableMapping[str, Any])


def force1dArray(value: _MappingT) -> _MappingT:
    for name in value:
        value[name] = np.asarray(value[name]).reshape(-1, order="F")
    return value
