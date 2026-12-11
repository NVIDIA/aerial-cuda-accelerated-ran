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

"""Workload-neutral compact PUCCH semantic and performance catalogs."""

from dataclasses import dataclass

from aerial_lls.pucch.config import (
    PucchCaseConfig,
    PucchCfgRow,
    PucchPerformanceConfig,
    PucchPerformanceRow,
    gentv_case_ids,
    gentv_cfg_row,
    performance_cfg_row,
    performance_selection,
    resolve_gentv_case,
    resolve_performance_case,
)
from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import NamedResolutionRule

PUCCH_GENTV_SOURCE_SHA256 = (
    "c19af14b36b39891a9e38f15b35d9a95917b29b65201c18e0f2b62b51401beae"
)
PUCCH_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.pucch.config.resolve_gentv_case")
    for name, kind in (
        ("standard-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("format-and-case-overrides", "override"),
        ("payload-and-resource-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
PUCCH_TEST_FAMILY: TestFamilySpec[PucchCfgRow, PucchCaseConfig] = TestFamilySpec(
    "pucch",
    CallableTestCaseCatalog(
        family="pucch",
        case_ids=gentv_case_ids,
        row_loader=gentv_cfg_row,
        authored_source="lls/test/testCompGenTV_pucch.py:CFG",
        authored_digest=PUCCH_GENTV_SOURCE_SHA256,
    ),
    NamedRuleTestCaseResolver(
        "lls.pucch.resolve-semantic-case",
        PUCCH_RULES,
        lambda authored: resolve_gentv_case(authored.row.case_id),
    ),
)


@dataclass(frozen=True, slots=True)
class PucchPerformanceAuthoredRow:
    row: PucchPerformanceRow
    format_type: int
    test_mode: int
    version: str

    @property
    def case_id(self) -> int:
        return self.row.case_id


def pucch_performance_family(
    format_type: int, test_mode: int, version: str = "38.104.v16.4"
) -> TestFamilySpec[PucchPerformanceAuthoredRow, PucchPerformanceConfig]:
    rows = lambda: performance_selection(format_type, test_mode, version)
    loader = lambda case_id: PucchPerformanceAuthoredRow(
        row=performance_cfg_row(case_id, version),
        format_type=int(format_type),
        test_mode=int(test_mode),
        version=version,
    )
    rules = tuple(
        NamedResolutionRule(
            name, kind, "aerial_lls.pucch.config.resolve_performance_case"
        )
        for name, kind in (
            ("performance-defaults", "defaults"),
            ("compact-performance-row", "row"),
            ("format-and-mode-rules", "override"),
            ("pdu-and-channel-derivation", "derivation"),
            ("typed-config-validation", "validation"),
        )
    )
    return TestFamilySpec(
        "pucch",
        CallableTestCaseCatalog(
            family="pucch",
            case_ids=rows,
            row_loader=loader,
            authored_source=f"lls/test/testPerformance_pucch.py:CFG:{format_type}:{test_mode}:{version}",
            authored_digest="b68bc0ccde95f7785d690bb9371f6164d633def6ddfb83c88958db4d0e30850a",
        ),
        NamedRuleTestCaseResolver(
            "lls.pucch.resolve-performance-case",
            rules,
            lambda authored: resolve_performance_case(
                authored.row.case_id,
                format_type=authored.row.format_type,
                test_mode=authored.row.test_mode,
                version=authored.row.version,
            ),
        ),
    )


__all__ = [
    "PUCCH_GENTV_SOURCE_SHA256",
    "PUCCH_RULES",
    "PUCCH_TEST_FAMILY",
    "PucchPerformanceAuthoredRow",
    "pucch_performance_family",
]
