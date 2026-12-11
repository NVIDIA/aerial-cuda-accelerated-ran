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

"""Compact workload-neutral PRACH semantic case catalogs and resolvers."""

from __future__ import annotations

from dataclasses import dataclass

from aerial_lls.prach.config import (
    DISABLED_CASES,
    PrachCaseConfig,
    PrachCfgRow,
    PrachPerformanceConfig,
    PrachPerformanceRow,
    gentv_case_ids,
    gentv_cfg_row,
    performance_case_ids,
    performance_cfg_row,
    resolve_gentv_case,
    resolve_performance_case,
)
from aerial_lls.regression.testcases import TestFamilySpec
from aerial_lls.runtime import (
    AuthoredTestCase,
    NamedResolutionRule,
    ResolvedTestCase,
    TestCaseIdentity,
    TestCaseState,
)

from .gentv import PRACH_GENTV_SOURCE_SHA256

PRACH_PERFORMANCE_SOURCE_SHA256 = (
    "659e85e87588ea8c9af01b269e15dec1153c16614efe28f452730f27914c829e"
)

_GENTV_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.prach.config.resolve_gentv_case")
    for name, kind in (
        ("standard-defaults", "defaults"),
        ("compact-cfg-row", "row"),
        ("named-case-overrides", "override"),
        ("dependent-field-derivation", "derivation"),
        ("typed-config-validation", "validation"),
    )
)

_PERFORMANCE_RULES = tuple(
    NamedResolutionRule(name, kind, "aerial_lls.prach.config.resolve_performance_case")
    for name, kind in (
        ("performance-defaults", "defaults"),
        ("compact-performance-row", "row"),
        ("channel-delay-derivation", "derivation"),
        ("performance-config-validation", "validation"),
    )
)


@dataclass(frozen=True, slots=True)
class PrachSemanticCatalog:
    """Ordered LLS PRACH GenTV/compliance semantic inventory."""

    def identities(self) -> tuple[TestCaseIdentity, ...]:
        return tuple(self._identity(case_id) for case_id in gentv_case_ids())

    def authored_case(self, authored_key: str) -> AuthoredTestCase[PrachCfgRow]:
        case_id = int(authored_key)
        return AuthoredTestCase(self._identity(case_id), gentv_cfg_row(case_id))

    @staticmethod
    def _identity(case_id: int) -> TestCaseIdentity:
        return TestCaseIdentity.numeric(
            "prach",
            case_id,
            authored_source="lls/test/testCompGenTV_prach.py:CFG",
            authored_digest=PRACH_GENTV_SOURCE_SHA256,
            status=(
                TestCaseState.DISABLED
                if case_id in DISABLED_CASES
                else TestCaseState.ACCEPTED
            ),
        )


@dataclass(frozen=True, slots=True)
class PrachSemanticResolver:
    def resolve(
        self, authored: AuthoredTestCase[PrachCfgRow]
    ) -> ResolvedTestCase[PrachCaseConfig]:
        case_id = authored.identity.legacy_case_id
        if case_id is None or authored.row.case_id != case_id:
            raise ValueError("PRACH authored identity and row do not match")
        return authored.resolve(
            resolve_gentv_case(case_id),
            resolver="lls.prach.resolve-semantic-case",
            rules=_GENTV_RULES,
        )


@dataclass(frozen=True, slots=True)
class PrachPerformanceCatalog:
    """Separate workload inventory using the same compact-row convention."""

    def identities(self) -> tuple[TestCaseIdentity, ...]:
        return tuple(self._identity(case_id) for case_id in performance_case_ids())

    def authored_case(self, authored_key: str) -> AuthoredTestCase[PrachPerformanceRow]:
        case_id = int(authored_key)
        return AuthoredTestCase(self._identity(case_id), performance_cfg_row(case_id))

    @staticmethod
    def _identity(case_id: int) -> TestCaseIdentity:
        return TestCaseIdentity.numeric(
            "prach",
            case_id,
            authored_source="lls/test/testPerformance_prach.py:CFG",
            authored_digest=PRACH_PERFORMANCE_SOURCE_SHA256,
        )


@dataclass(frozen=True, slots=True)
class PrachPerformanceResolver:
    def resolve(
        self, authored: AuthoredTestCase[PrachPerformanceRow]
    ) -> ResolvedTestCase[PrachPerformanceConfig]:
        case_id = authored.identity.legacy_case_id
        if case_id is None or authored.row.case_id != case_id:
            raise ValueError("PRACH performance identity and row do not match")
        return authored.resolve(
            resolve_performance_case(case_id),
            resolver="lls.prach.resolve-performance-case",
            rules=_PERFORMANCE_RULES,
        )


PRACH_TEST_FAMILY = TestFamilySpec(
    "prach", PrachSemanticCatalog(), PrachSemanticResolver()
)
PRACH_PERFORMANCE_FAMILY = TestFamilySpec(
    "prach", PrachPerformanceCatalog(), PrachPerformanceResolver()
)


__all__ = [
    "PRACH_PERFORMANCE_FAMILY",
    "PRACH_TEST_FAMILY",
    "PrachPerformanceCatalog",
    "PrachPerformanceResolver",
    "PrachSemanticCatalog",
    "PrachSemanticResolver",
]
