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

"""Typed public SSB configuration surface.

The authored compatibility catalog remains the exact source of truth while
callers migrate from the historical ``config_catalog`` module name.
"""

from dataclasses import dataclass

from .config_catalog import (
    SsbCfgRow,
    build_system,
    compliance_bypassed,
    config_case_ids,
    config_manifest,
    config_row,
)


@dataclass(frozen=True, slots=True)
class SsbCaseConfig:
    case_id: int
    row: SsbCfgRow

    def __post_init__(self) -> None:
        if self.case_id != self.row.case_num:
            raise ValueError("SSB case ID does not match its catalog row")


def resolve_case(case_id: int) -> SsbCaseConfig:
    row = config_row(int(case_id))
    return SsbCaseConfig(case_id=row.case_num, row=row)


__all__ = [
    "SsbCfgRow",
    "build_system",
    "compliance_bypassed",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "resolve_case",
    "SsbCaseConfig",
]
