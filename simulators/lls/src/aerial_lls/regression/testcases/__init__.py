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

"""Workload-neutral semantic testcase catalogs and family specifications."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, Protocol, TypeVar, runtime_checkable

from aerial_lls.runtime.test_configuration import (
    AuthoredTestCase,
    ResolvedTestCase,
    TestCaseIdentity,
    TestCaseResolver,
    TestCaseState,
    NamedResolutionRule,
    explain_case,
)
# isort: on


RowT = TypeVar("RowT")
ConfigT = TypeVar("ConfigT")


@runtime_checkable
class TestCaseCatalog(Protocol[RowT]):
    """Ordered compact authored inventory owned by one PHY family."""

    def identities(self) -> tuple[TestCaseIdentity, ...]: ...

    def authored_case(self, authored_key: str) -> AuthoredTestCase[RowT]: ...


@dataclass(frozen=True, slots=True)
class TestFamilySpec(Generic[RowT, ConfigT]):
    """Composition root for one channel's semantic configuration lifecycle."""

    family: str
    catalog: TestCaseCatalog[RowT]
    resolver: TestCaseResolver[RowT, ConfigT]

    def __post_init__(self) -> None:
        if not self.family:
            raise ValueError("test family name cannot be empty")
        if not isinstance(self.catalog, TestCaseCatalog):
            raise TypeError("test family requires a typed authored catalog")
        if not isinstance(self.resolver, TestCaseResolver):
            raise TypeError("test family requires a typed runtime resolver")

    def resolve(self, authored_key: str | int) -> ResolvedTestCase[ConfigT]:
        authored = self.catalog.authored_case(str(authored_key))
        if authored.identity.family != self.family:
            raise ValueError("authored case belongs to a different family")
        return self.resolver.resolve(authored)

    def explain_case(self, authored_key: str | int) -> tuple[dict[str, object], ...]:
        return explain_case(self.resolve(authored_key))


@dataclass(frozen=True, slots=True)
class CallableTestCaseResolver(Generic[RowT, ConfigT]):
    """Small adapter for channel-owned pure resolver functions."""

    callback: Callable[[AuthoredTestCase[RowT]], ResolvedTestCase[ConfigT]]

    def resolve(self, authored: AuthoredTestCase[RowT]) -> ResolvedTestCase[ConfigT]:
        return self.callback(authored)


@dataclass(frozen=True, slots=True)
class CallableTestCaseCatalog(Generic[RowT]):
    """Reusable ordered adapter for existing compact typed channel tables."""

    family: str
    case_ids: Callable[[], tuple[int, ...]]
    row_loader: Callable[[int], RowT]
    authored_source: str
    authored_digest: str
    status: Callable[[int], TestCaseState] = lambda _case_id: TestCaseState.ACCEPTED

    def identities(self) -> tuple[TestCaseIdentity, ...]:
        return tuple(self._identity(case_id) for case_id in self.case_ids())

    def authored_case(self, authored_key: str) -> AuthoredTestCase[RowT]:
        case_id = int(authored_key)
        configured = set(self.case_ids())
        if case_id not in configured:
            raise ValueError(f"{self.family} test case {case_id} is not configured")
        return AuthoredTestCase(self._identity(case_id), self.row_loader(case_id))

    def _identity(self, case_id: int) -> TestCaseIdentity:
        return TestCaseIdentity.numeric(
            self.family,
            case_id,
            authored_source=self.authored_source,
            authored_digest=self.authored_digest,
            status=self.status(case_id),
        )


@dataclass(frozen=True, slots=True)
class NamedRuleTestCaseResolver(Generic[RowT, ConfigT]):
    """Adapt a pure channel resolver and expose its ordered semantic rules."""

    resolver_name: str
    rules: tuple[NamedResolutionRule, ...]
    callback: Callable[[AuthoredTestCase[RowT]], ConfigT]

    def resolve(self, authored: AuthoredTestCase[RowT]) -> ResolvedTestCase[ConfigT]:
        return authored.resolve(
            self.callback(authored),
            resolver=self.resolver_name,
            rules=self.rules,
        )


__all__ = [
    "CallableTestCaseResolver",
    "CallableTestCaseCatalog",
    "NamedRuleTestCaseResolver",
    "TestCaseCatalog",
    "TestFamilySpec",
]
