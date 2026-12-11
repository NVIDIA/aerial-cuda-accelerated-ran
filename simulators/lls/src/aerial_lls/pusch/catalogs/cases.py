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

"""Canonical compact PUSCH semantic and performance testcase ownership."""

from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.config_catalog import DISABLED_CASES
from aerial_lls.pusch.gentv_catalog import (
    SOURCE_SHA256,
    completed_gentv_case_ids,
    disabled_gentv_case_ids,
    gentv_case_ids,
    gentv_cfg_row,
    gentv_manifest,
)
from aerial_lls.pusch.gentv_registry import (
    DFT_GENTV_CASE_IDS,
    DFT_GENTV_SOURCE_SHA256,
    dft_gentv_cfg_row,
    dft_gentv_manifest,
)
from aerial_lls.pusch.performance_config import (
    FULL_PERFORMANCE_CASES,
    MMIMO_PERFORMANCE_CASES,
    PuschMmimoPerformanceConfig,
    PuschPerformanceCaseSpec,
    mmimo_performance_config,
    performance_case_config,
    performance_case_spec,
)
from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import NamedResolutionRule, TestCaseState

from ..gentv_config import PuschCfgRow
from .gentv import _case_configs

PUSCH_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.pusch.gentv_catalog")
    for name, kind in (
        ("base-semantic-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("ordered-case-overrides", "override"),
        ("multi-ue-and-workflow-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
PUSCH_PERFORMANCE_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.pusch.performance_config")
    for name, kind in (
        ("performance-base-defaults", "defaults"),
        ("compact-performance-row", "row"),
        ("frc-profile-and-family-overrides", "override"),
        ("runtime-and-mmimo-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)


def _status(case_id: int) -> TestCaseState:
    if case_id in set(disabled_gentv_case_ids()):
        return TestCaseState.DISABLED
    if case_id not in set(completed_gentv_case_ids()):
        return TestCaseState.BLOCKED
    return TestCaseState.ACCEPTED


PUSCH_TEST_FAMILY: TestFamilySpec[PuschCfgRow, tuple[PuschCaseConfig, ...]] = (
    TestFamilySpec(
        "pusch",
        CallableTestCaseCatalog(
            family="pusch",
            case_ids=lambda: tuple(
                case_id
                for case_id in gentv_case_ids()
                if case_id not in DFT_GENTV_CASE_IDS
            ),
            row_loader=gentv_cfg_row,
            authored_source="lls/test/testCompGenTV_pusch.py:CFG",
            authored_digest=SOURCE_SHA256,
            status=_status,
        ),
        NamedRuleTestCaseResolver(
            "lls.pusch.resolve-semantic-case",
            PUSCH_RULES,
            lambda authored: _case_configs(gentv_manifest(authored.row.caseNum)),
        ),
    )
)

PUSCH_DFT_TEST_FAMILY: TestFamilySpec[PuschCfgRow, tuple[PuschCaseConfig, ...]] = (
    TestFamilySpec(
        "pusch",
        CallableTestCaseCatalog(
            "pusch",
            lambda: DFT_GENTV_CASE_IDS,
            dft_gentv_cfg_row,
            "aerial_lls.pusch.config_catalog",
            DFT_GENTV_SOURCE_SHA256,
            lambda case_id: (
                TestCaseState.DISABLED
                if case_id in DISABLED_CASES
                else TestCaseState.ACCEPTED
            ),
        ),
        NamedRuleTestCaseResolver(
            "lls.pusch.resolve-dft-gentv-case",
            PUSCH_RULES,
            lambda authored: _case_configs(dft_gentv_manifest(authored.row.caseNum)),
        ),
    )
)


def _resolve_performance(authored):
    case_id = authored.row.case_id
    return (
        mmimo_performance_config(case_id)
        if case_id in MMIMO_PERFORMANCE_CASES
        else performance_case_config(case_id)
    )


PUSCH_PERFORMANCE_FAMILY: TestFamilySpec[
    PuschPerformanceCaseSpec, PuschCaseConfig | PuschMmimoPerformanceConfig
] = TestFamilySpec(
    "pusch",
    CallableTestCaseCatalog(
        family="pusch",
        case_ids=lambda: FULL_PERFORMANCE_CASES,
        row_loader=performance_case_spec,
        authored_source="lls/test/testPerformance_pusch.py:CFG",
        authored_digest="8a7983c48c9a2e6c10a96ea90c3d2c36a4ff57d489cbf9164ec67857d8cd8c89",
    ),
    NamedRuleTestCaseResolver(
        "lls.pusch.resolve-performance-case",
        PUSCH_PERFORMANCE_RULES,
        _resolve_performance,
    ),
)

__all__ = [
    "PUSCH_DFT_TEST_FAMILY",
    "PUSCH_PERFORMANCE_FAMILY",
    "PUSCH_PERFORMANCE_RULES",
    "PUSCH_RULES",
    "PUSCH_TEST_FAMILY",
]
