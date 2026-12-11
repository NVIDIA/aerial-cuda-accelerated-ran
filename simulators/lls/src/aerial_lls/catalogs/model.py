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

"""Shared typed metadata for regression and test-vector catalogs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class CaseProvenance:
    source_model: str
    source_revision: str
    catalog_sha256: str
    builder: str


@dataclass(frozen=True, slots=True)
class CaseStatus:
    state: Literal["accepted", "blocked", "disabled"]
    dependencies: tuple[str, ...] = ()
    reason: str = ""

    @property
    def runnable(self) -> bool:
        return self.state == "accepted"


__all__ = ["CaseProvenance", "CaseStatus"]
