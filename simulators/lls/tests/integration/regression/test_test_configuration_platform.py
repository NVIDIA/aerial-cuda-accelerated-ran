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

"""CPU-only contracts for the converged testcase configuration platform."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from aerial_lls.prach.catalogs.cases import (
    PRACH_PERFORMANCE_FAMILY,
    PRACH_TEST_FAMILY,
)
from aerial_lls.regression.gentv_runner import (
    GentvCampaignMode,
    GentvCampaignRunner,
    GentvFamilySpec,
)
from aerial_lls.regression.testcases import (
    CallableTestCaseResolver,
)
from aerial_lls.regression.testcases import (
    TestFamilySpec as FamilySpec,
)
from aerial_lls.runtime import (
    AuthoredTestCase,
    NamedResolutionRule,
)
from aerial_lls.runtime import (
    TestCaseIdentity as CaseIdentity,
)


def test_prach_authored_and_resolved_signatures_are_real_and_distinct() -> None:
    resolved = PRACH_TEST_FAMILY.resolve(5001)
    assert resolved.identity.legacy_case_id == 5001
    assert resolved.provenance.authored_signature != resolved.fingerprint
    trace = PRACH_TEST_FAMILY.explain_case(5001)
    assert tuple(tuple(step["rule"].split(":")[-2:]) for step in trace) == (
        ("defaults", "standard-defaults"),
        ("row", "compact-cfg-row"),
        ("override", "named-case-overrides"),
        ("derivation", "dependent-field-derivation"),
        ("validation", "typed-config-validation"),
    )


def test_prach_performance_inventory_uses_compact_runtime_resolution() -> None:
    resolved = PRACH_PERFORMANCE_FAMILY.resolve(5001)
    assert resolved.value.row.case_id == 5001
    assert resolved.provenance.authored_signature != resolved.fingerprint


def test_expanded_configuration_is_rejected_as_catalog_input() -> None:
    @dataclass(frozen=True)
    class ExpandedRow:
        case_id: int
        system: object

    identity = CaseIdentity.numeric(
        "unit", 1, authored_source="unit", authored_digest="digest"
    )
    with pytest.raises(ValueError, match="expanded configurations"):
        AuthoredTestCase(identity, ExpandedRow(1, object()))


def test_both_mode_resolves_and_executes_once_and_shares_identity() -> None:
    @dataclass(frozen=True)
    class Row:
        case_id: int

    @dataclass(frozen=True)
    class Catalog:
        def identities(self):
            return (identity,)

        def authored_case(self, authored_key: str):
            assert authored_key == "7"
            return AuthoredTestCase(identity, Row(7))

    class Artifacts:
        def declare(self, resolved, accepted_summary, output_root):
            del resolved, accepted_summary, output_root
            from aerial_lls.runtime import (
                ArtifactInventory,
                ArtifactKind,
                ArtifactOmission,
            )

            return ArtifactInventory(
                family="unit",
                case_id=7,
                declarations=(),
                omissions=tuple(
                    ArtifactOmission(kind, "unit") for kind in ArtifactKind
                ),
            )

        def snapshot(self, resolved, execution, accepted):
            seen.append((id(resolved), id(execution), id(accepted)))
            return ()

        def render(self, snapshot, inventory):
            del snapshot, inventory
            return ()

    class Compliance:
        def evaluate(self, resolved, accepted):
            seen.append((id(resolved), execution_ids[0], id(accepted)))
            return True

    identity = CaseIdentity.numeric(
        "unit", 7, authored_source="unit", authored_digest="digest"
    )
    rules = (NamedResolutionRule("row", "row", "unit"),)
    resolutions = 0

    def resolve(authored):
        nonlocal resolutions
        resolutions += 1
        return authored.resolve({"case_id": 7}, resolver="unit.resolve", rules=rules)

    executions = 0
    execution_ids: list[int] = []

    class Execution:
        accepted = object()

    def execute(_resolved):
        nonlocal executions
        executions += 1
        value = Execution()
        execution_ids.append(id(value))
        return value

    base = FamilySpec("unit", Catalog(), CallableTestCaseResolver(resolve))
    family = GentvFamilySpec(
        base=base,
        executor=execute,
        accepted=lambda value: value.accepted,
        artifacts=Artifacts(),
        compliance=Compliance(),
    )
    seen: list[tuple[int, int, int]] = []
    outcome = GentvCampaignRunner().execute_case(
        family,
        7,
        mode=GentvCampaignMode.BOTH,
        output_root=Path("."),
    )
    assert resolutions == executions == 1
    assert outcome.compliance is True
    assert len(seen) == 2
    assert seen[0] == seen[1]


def test_numeric_selection_preserves_catalog_order() -> None:
    assert GentvCampaignRunner.select_numeric_cases(
        (10, 12, 11, 13), (13, 10, 11), (1, 2)
    ) == (11, 13)
