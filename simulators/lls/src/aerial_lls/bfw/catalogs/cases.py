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

"""Workload-neutral compact BFW semantic catalog."""

from aerial_lls.bfw.config import (
    DISABLED_RELEASE_10000,
    BfwCaseConfig,
    BfwCfgRow,
    gentv_case_ids,
    gentv_cfg_row,
    resolve_gentv_case,
)
from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import NamedResolutionRule, TestCaseState

BFW_GENTV_SOURCE_SHA256 = (
    "3b38a200f28b3bb53d422fe693fe399c48ab53b5b9dddafc0354262405e939a6"
)
BFW_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.bfw.config.resolve_gentv_case")
    for name, kind in (
        ("standard-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("group-and-port-overrides", "override"),
        ("dependency-and-estimate-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
BFW_TEST_FAMILY: TestFamilySpec[BfwCfgRow, BfwCaseConfig] = TestFamilySpec(
    "bfw",
    CallableTestCaseCatalog(
        family="bfw",
        case_ids=lambda: gentv_case_ids(include_disabled=True, include_load_only=True),
        row_loader=gentv_cfg_row,
        authored_source="lls/test/testCompGenTV_bfw.py:CFG",
        authored_digest=BFW_GENTV_SOURCE_SHA256,
        status=lambda case_id: (
            TestCaseState.DISABLED
            if case_id in DISABLED_RELEASE_10000
            else TestCaseState.ACCEPTED
        ),
    ),
    NamedRuleTestCaseResolver(
        "lls.bfw.resolve-semantic-case",
        BFW_RULES,
        lambda authored: resolve_gentv_case(authored.row.case_id),
    ),
)

__all__ = ["BFW_GENTV_SOURCE_SHA256", "BFW_RULES", "BFW_TEST_FAMILY"]
