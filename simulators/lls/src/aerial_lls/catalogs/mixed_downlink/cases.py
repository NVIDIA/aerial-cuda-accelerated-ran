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

"""Workload-neutral DLMIX catalog over the retained compatibility decoder."""

from aerial_lls.regression.testcases import (
    CallableTestCaseCatalog,
    NamedRuleTestCaseResolver,
    TestFamilySpec,
)
from aerial_lls.runtime import NamedResolutionRule

from .config import (
    DlMixTableRow,
    configured_dlmix_case_ids,
    dlmix_table_row,
    resolve_dlmix_case,
)

DLMIX_RULES = tuple(
    NamedResolutionRule(
        name, kind, "aerial_lls.catalogs.mixed_downlink.resolve_dlmix_case"
    )
    for name, kind in (
        ("accepted-compatibility-base", "defaults"),
        ("compact-mixed-cfg-row", "row"),
        ("ordered-algorithm-overrides", "override"),
        ("slot-allocation-derivation", "derivation"),
        ("typed-slot-validation", "validation"),
    )
)
DLMIX_TEST_FAMILY: TestFamilySpec[DlMixTableRow, object] = TestFamilySpec(
    "dlmix",
    CallableTestCaseCatalog(
        family="dlmix",
        case_ids=configured_dlmix_case_ids,
        row_loader=dlmix_table_row,
        authored_source="lls/test/testCompGenTV_dlmix.py:CFG",
        authored_digest="6fe4faf5507036386dde183202d2004690892cdfb12b4a1cabe65a215c2a5416",
    ),
    NamedRuleTestCaseResolver(
        "lls.dlmix.resolve-semantic-case",
        DLMIX_RULES,
        lambda authored: resolve_dlmix_case(authored.row.case_id).system,
    ),
)

__all__ = ["DLMIX_RULES", "DLMIX_TEST_FAMILY"]
