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

"""Compact workload-neutral SSB semantic catalog."""

from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import NamedResolutionRule
from aerial_lls.ssb.config import (
    SsbCfgRow,
    config_case_ids,
    config_manifest,
    config_row,
)

SSB_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.ssb.config_catalog.build_system")
    for name, kind in (
        ("standard-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("grid-and-precoding-overrides", "override"),
        ("ssb-placement-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
SSB_TEST_FAMILY: TestFamilySpec[SsbCfgRow, dict[str, object]] = TestFamilySpec(
    "ssb",
    CallableTestCaseCatalog(
        family="ssb",
        case_ids=config_case_ids,
        row_loader=config_row,
        authored_source="lls/test/testCompGenTV_ssb.py:CFG",
        authored_digest="750d2e56ae336f2d4c86f1f012dd66b82c7509a1c112c27e1364007417c691d4",
    ),
    NamedRuleTestCaseResolver(
        "lls.ssb.resolve-semantic-case",
        SSB_RULES,
        lambda authored: config_manifest(authored.row.case_num),
    ),
)

__all__ = ["SSB_RULES", "SSB_TEST_FAMILY"]
