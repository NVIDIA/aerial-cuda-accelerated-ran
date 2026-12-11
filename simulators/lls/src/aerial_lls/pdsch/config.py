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

"""Public PDSCH configuration surface."""

from dataclasses import dataclass

from aerial_lls.case_policy import AcceptancePolicy, resolve_pdsch_acceptance_policy

from .config_catalog import (
    CFG_FIELD_NAMES,
    PdschCfgRow,
    PdschConfigBuilder,
    PdschConfigOverride,
    config_case_ids,
    config_manifest,
    config_row,
    selected_case_ids,
)


@dataclass(frozen=True, slots=True)
class PdschCaseConfig:
    case_id: int
    row: PdschCfgRow
    acceptance: AcceptancePolicy
    prepared_tx: bool = False

    def __post_init__(self) -> None:
        if self.case_id != self.row.caseNum:
            raise ValueError("PDSCH case ID does not match its catalog row")


def resolve_case(case_id: int) -> PdschCaseConfig:
    row = config_row(int(case_id))
    return PdschCaseConfig(
        case_id=row.caseNum,
        row=row,
        acceptance=resolve_pdsch_acceptance_policy(row.caseNum),
        prepared_tx=row.caseNum == 3201,
    )


__all__ = [
    "CFG_FIELD_NAMES",
    "PdschCfgRow",
    "PdschConfigBuilder",
    "PdschConfigOverride",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "selected_case_ids",
    "PdschCaseConfig",
    "resolve_case",
]
