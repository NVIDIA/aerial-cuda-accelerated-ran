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

"""Cross-family source and semantic-resolution governance."""

from __future__ import annotations

from aerial_lls.regression.family_registry import DIRECT_TEST_FAMILIES
from aerial_lls.runtime import AuthoredSourceKind
from aerial_lls.runtime import TestCaseState as CaseState


def test_every_direct_phy_family_has_an_ordered_compact_catalog() -> None:
    assert tuple(DIRECT_TEST_FAMILIES) == (
        "ssb",
        "pdcch",
        "pdsch",
        "csirs",
        "prach",
        "pucch",
        "pusch",
        "srs",
        "dlmix",
        "ulmix",
        "bfw",
    )
    for name, family in DIRECT_TEST_FAMILIES.items():
        identities = family.catalog.identities()
        assert identities, name
        assert len({value.authored_key for value in identities}) == len(identities)
        authored = family.catalog.authored_case(identities[0].authored_key)
        assert authored.source_kind is AuthoredSourceKind.COMPACT_ROW
        assert authored.identity.status in CaseState


def test_every_direct_family_resolves_from_authored_to_distinct_final_state() -> None:
    for name, family in DIRECT_TEST_FAMILIES.items():
        identity = family.catalog.identities()[0]
        authored = family.catalog.authored_case(identity.authored_key)
        resolved = family.resolver.resolve(authored)
        assert resolved.identity is authored.identity
        assert resolved.provenance.authored_signature == authored.authored_signature
        assert resolved.provenance.resolved_signature == resolved.fingerprint
        assert len(resolved.provenance.resolution_sequence) >= 4, name
        assert (
            resolved.provenance.resolution_sequence[-1].output_signature
            == resolved.fingerprint
        )


def test_configuration_only_resolution_never_writes_files(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    before = tuple(tmp_path.rglob("*"))
    for family in DIRECT_TEST_FAMILIES.values():
        identity = family.catalog.identities()[0]
        family.resolve(identity.authored_key)
    assert tuple(tmp_path.rglob("*")) == before
