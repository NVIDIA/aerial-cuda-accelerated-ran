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

"""Workload-neutral compact SRS semantic catalog."""

from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import NamedResolutionRule, TestCaseState
from aerial_lls.srs.config import (
    DISABLED_RELEASE_10000,
    SrsCaseConfig,
    SrsCfgRow,
    SrsPerformanceConfig,
    SrsPerformanceRow,
    gentv_case_ids,
    gentv_cfg_row,
    performance_case_ids,
    performance_rows,
    resolve_gentv_case,
    resolve_performance_case,
)
from aerial_lls.srs.gentv_registry import (
    DFT_GENTV_CASE_IDS,
    DFT_GENTV_SOURCE_SHA256,
    dft_gentv_case_config,
    dft_gentv_cfg_row,
)

SRS_GENTV_SOURCE_SHA256 = (
    "81d779254489cfa12cb0d18a2ab96023e1e09f240b5e7b903b076dbaf49d96ca"
)
SRS_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.srs.config.resolve_gentv_case")
    for name, kind in (
        ("standard-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("early-and-late-case-rules", "override"),
        ("scheduled-ue-and-buffer-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
SRS_TEST_FAMILY: TestFamilySpec[SrsCfgRow, SrsCaseConfig] = TestFamilySpec(
    "srs",
    CallableTestCaseCatalog(
        family="srs",
        case_ids=lambda: tuple(
            case_id
            for case_id in gentv_case_ids(include_disabled=True)
            if case_id not in DFT_GENTV_CASE_IDS
        ),
        row_loader=gentv_cfg_row,
        authored_source="lls/test/testCompGenTV_srs.py:CFG",
        authored_digest=SRS_GENTV_SOURCE_SHA256,
        status=lambda case_id: (
            TestCaseState.DISABLED
            if case_id in DISABLED_RELEASE_10000
            else TestCaseState.ACCEPTED
        ),
    ),
    NamedRuleTestCaseResolver(
        "lls.srs.resolve-semantic-case",
        SRS_RULES,
        lambda authored: resolve_gentv_case(authored.row.case_id),
    ),
)

SRS_DFT_TEST_FAMILY: TestFamilySpec[SrsCfgRow, SrsCaseConfig] = TestFamilySpec(
    "srs",
    CallableTestCaseCatalog(
        "srs",
        lambda: DFT_GENTV_CASE_IDS,
        dft_gentv_cfg_row,
        "aerial_lls.srs.config_catalog",
        DFT_GENTV_SOURCE_SHA256,
        lambda _case_id: TestCaseState.DISABLED,
    ),
    NamedRuleTestCaseResolver(
        "lls.srs.resolve-dft-gentv-case",
        SRS_RULES,
        lambda authored: dft_gentv_case_config(authored.row.case_id),
    ),
)


def _performance_row(case_id: int) -> SrsPerformanceRow:
    try:
        return next(row for row in performance_rows() if row.case_id == int(case_id))
    except StopIteration as error:
        raise ValueError(f"unknown SRS performance case {case_id}") from error


SRS_PERFORMANCE_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.srs.config.resolve_performance_case")
    for name, kind in (
        ("performance-defaults", "defaults"),
        ("compact-performance-row", "row"),
        ("channel-rules", "override"),
        ("pdu-and-channel-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
SRS_PERFORMANCE_FAMILY: TestFamilySpec[SrsPerformanceRow, SrsPerformanceConfig] = (
    TestFamilySpec(
        "srs",
        CallableTestCaseCatalog(
            family="srs",
            case_ids=performance_case_ids,
            row_loader=_performance_row,
            authored_source="lls/test/testPerformance_srs.py:CFG",
            authored_digest="0ed2902a84ce2abb5ee81404a080f98d5293d8ecf851c435eddc61d05661f1c2",
        ),
        NamedRuleTestCaseResolver(
            "lls.srs.resolve-performance-case",
            SRS_PERFORMANCE_RULES,
            lambda authored: resolve_performance_case(authored.row.case_id),
        ),
    )
)

__all__ = [
    "SRS_DFT_TEST_FAMILY",
    "SRS_GENTV_SOURCE_SHA256",
    "SRS_PERFORMANCE_FAMILY",
    "SRS_PERFORMANCE_RULES",
    "SRS_RULES",
    "SRS_TEST_FAMILY",
]
