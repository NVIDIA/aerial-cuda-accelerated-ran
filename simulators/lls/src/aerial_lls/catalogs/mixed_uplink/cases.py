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

"""Workload-neutral ULMIX catalog over the retained compatibility decoder."""

from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import NamedResolutionRule

from .config import (
    UlMixTableRow,
    configured_ulmix_case_ids,
    resolve_ulmix_case,
    ulmix_table_row,
)

ULMIX_RULES = tuple(
    NamedResolutionRule(
        name, kind, "aerial_lls.catalogs.mixed_uplink.resolve_ulmix_case"
    )
    for name, kind in (
        ("accepted-compatibility-base", "defaults"),
        ("compact-mixed-cfg-row", "row"),
        ("ordered-algorithm-overrides", "override"),
        ("slot-allocation-derivation", "derivation"),
        ("typed-slot-validation", "validation"),
    )
)
ULMIX_TEST_FAMILY: TestFamilySpec[UlMixTableRow, object] = TestFamilySpec(
    "ulmix",
    CallableTestCaseCatalog(
        family="ulmix",
        case_ids=configured_ulmix_case_ids,
        row_loader=ulmix_table_row,
        authored_source="lls/test/testCompGenTV_ulmix.py:CFG",
        authored_digest="8250de4e7a3f23f9a5bd98d96e80074b91366cfaab3214ff59c22b2701f816d7",
    ),
    NamedRuleTestCaseResolver(
        "lls.ulmix.resolve-semantic-case",
        ULMIX_RULES,
        lambda authored: resolve_ulmix_case(authored.row.case_id).system,
    ),
)

__all__ = ["ULMIX_RULES", "ULMIX_TEST_FAMILY"]
