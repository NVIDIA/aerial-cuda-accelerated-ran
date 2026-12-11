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

"""Public PDCCH configuration surface."""

from dataclasses import dataclass

from .config_catalog import (
    CFG_FIELD_NAMES,
    PdcchCfgRow,
    build_system,
    compliance_bypassed,
    config_case_ids,
    config_manifest,
    config_row,
    detection_bypassed,
)


@dataclass(frozen=True, slots=True)
class PdcchCaseConfig:
    case_id: int
    row: PdcchCfgRow

    def __post_init__(self) -> None:
        if self.case_id != self.row.caseNum:
            raise ValueError("PDCCH case ID does not match its catalog row")


def resolve_case(case_id: int) -> PdcchCaseConfig:
    row = config_row(int(case_id))
    return PdcchCaseConfig(case_id=row.caseNum, row=row)


__all__ = [
    "CFG_FIELD_NAMES",
    "PdcchCfgRow",
    "build_system",
    "compliance_bypassed",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "detection_bypassed",
    "PdcchCaseConfig",
    "resolve_case",
]
