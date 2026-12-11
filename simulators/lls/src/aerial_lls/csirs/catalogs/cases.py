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

"""Compact workload-neutral CSI-RS semantic catalog."""

from aerial_lls.csirs.config import (
    CsirsCfgRow,
    config_case_ids,
    config_manifest,
    config_row,
)
from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import NamedResolutionRule

CSIRS_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.csirs.config_catalog.build_system")
    for name, kind in (
        ("standard-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("compression-and-grid-overrides", "override"),
        ("resource-mapping-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
CSIRS_TEST_FAMILY: TestFamilySpec[CsirsCfgRow, dict[str, object]] = TestFamilySpec(
    "csirs",
    CallableTestCaseCatalog(
        family="csirs",
        case_ids=config_case_ids,
        row_loader=config_row,
        authored_source="lls/test/testCompGenTV_csirs.py:CFG",
        authored_digest="6ab39dff01e3d4db0a08105da4ead52527d2378c7fab2137adaa60a43d5c2eb5",
    ),
    NamedRuleTestCaseResolver(
        "lls.csirs.resolve-semantic-case",
        CSIRS_RULES,
        lambda authored: config_manifest(authored.row.caseNum),
    ),
)

__all__ = ["CSIRS_RULES", "CSIRS_TEST_FAMILY"]
