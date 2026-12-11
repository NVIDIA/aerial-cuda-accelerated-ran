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

"""Compact workload-neutral PDCCH semantic catalog."""

from aerial_lls.pdcch.config import (
    PdcchCfgRow,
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

PDCCH_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.pdcch.config_catalog.build_system")
    for name, kind in (
        ("standard-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("aggregation-and-payload-overrides", "override"),
        ("coreset-and-dci-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)
PDCCH_TEST_FAMILY: TestFamilySpec[PdcchCfgRow, dict[str, object]] = TestFamilySpec(
    "pdcch",
    CallableTestCaseCatalog(
        family="pdcch",
        case_ids=config_case_ids,
        row_loader=config_row,
        authored_source="lls/test/testCompGenTV_pdcch.py:CFG",
        authored_digest="2c1a03ad25100b0e75775fa291b6ea91f4c197041989b69a5294a932ce1cafcc",
    ),
    NamedRuleTestCaseResolver(
        "lls.pdcch.resolve-semantic-case",
        PDCCH_RULES,
        lambda authored: config_manifest(authored.row.caseNum),
    ),
)

__all__ = ["PDCCH_RULES", "PDCCH_TEST_FAMILY"]
