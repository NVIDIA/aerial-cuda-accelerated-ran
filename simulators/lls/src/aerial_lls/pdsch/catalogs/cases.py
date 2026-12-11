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

"""Compact workload-neutral PDSCH semantic catalog."""

from aerial_lls.pdsch.config import (
    PdschCfgRow,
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

PDSCH_RULES = tuple(
    NamedResolutionRule(
        name, kind, "aerial_lls.pdsch.config_catalog.PdschConfigBuilder"
    )
    for name, kind in (
        ("base-semantic-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("ordered-case-overrides", "override"),
        ("multi-ue-and-dmrs-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
PDSCH_TEST_FAMILY: TestFamilySpec[PdschCfgRow, dict[str, object]] = TestFamilySpec(
    "pdsch",
    CallableTestCaseCatalog(
        family="pdsch",
        case_ids=config_case_ids,
        row_loader=config_row,
        authored_source="lls/test/testCompGenTV_pdsch.py:CFG",
        authored_digest="9f4b07c7d1cb0a39df746b14a524170c0f59fa4007ddaac0afa80c7fc329a22c",
    ),
    NamedRuleTestCaseResolver(
        "lls.pdsch.resolve-semantic-case",
        PDSCH_RULES,
        lambda authored: config_manifest(authored.row.caseNum),
    ),
)

__all__ = ["PDSCH_RULES", "PDSCH_TEST_FAMILY"]
