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

"""Allocation history is indexed by identity and retained until its generation is released."""

from __future__ import annotations

from dataclasses import replace

import pytest

from aerial_sls.harq.history import (
    HarqAllocationHistory,
    HarqAllocationHistoryStore,
    HarqAllocationRef,
    OriginalHarqAllocation,
)
from aerial_sls.harq.transmission import HarqTransmissionId


def _record(
    ue: int = 7,
    process: int = 3,
    slot: int = 4,
    *,
    width: int = 8,
    partners: tuple[HarqAllocationRef, ...] = (),
) -> HarqAllocationHistory:
    return HarqAllocationHistory(
        HarqTransmissionId(ue, process, slot), (OriginalHarqAllocation(width, partners),)
    )


def test_record_derives_ue_and_process_keys_from_the_record_identity() -> None:
    history = HarqAllocationHistoryStore()
    first = _record()
    second = _record(ue=3, process=7)

    history.record(first, second)

    assert history.get(HarqTransmissionId(7, 3, 4)) is first
    assert history.get(HarqTransmissionId(3, 7, 4)) is second
    assert history.get(HarqTransmissionId(0, 0, 4)) is None


@pytest.mark.parametrize("operation", ["get", "release", "record"])
def test_different_generation_cannot_read_remove_or_replace_an_active_record(
    operation: str,
) -> None:
    history = HarqAllocationHistoryStore()
    original = _record()
    other = _record(slot=9)
    history.record(original)

    with pytest.raises(ValueError, match="different TB generation"):
        getattr(history, operation)(other if operation == "record" else other.identity)

    assert history.get(original.identity) is original


def test_release_allows_process_reuse_without_changing_old_partner_references() -> None:
    history = HarqAllocationHistoryStore()
    original = _record()
    partner = _record(ue=1, partners=(HarqAllocationRef(original.identity, 0),))
    replacement = _record(slot=9)
    history.record(original, partner)

    history.release(original.identity)
    assert history.get(original.identity) is None
    history.release(original.identity)
    history.record(replacement)

    assert history.get(replacement.identity) is replacement
    assert history.get(partner.identity) is partner
    assert partner.allocations[0].partners == (HarqAllocationRef(original.identity, 0),)
    with pytest.raises(ValueError, match="different TB generation"):
        history.release(original.identity)
    assert history.get(replacement.identity) is replacement


def test_same_generation_keeps_its_original_partner_metadata() -> None:
    history = HarqAllocationHistoryStore()
    original = _record(partners=(HarqAllocationRef(HarqTransmissionId(1, 0, 2), 0),))
    history.record(original)

    history.record(_record())

    assert history.get(original.identity) is original


@pytest.mark.parametrize("problem", ["generation", "width"])
def test_failed_batch_does_not_record_other_new_transmissions(problem: str) -> None:
    history = HarqAllocationHistoryStore()
    original = _record()
    history.record(original)
    new = _record(ue=1)
    invalid = _record(slot=9) if problem == "generation" else _record(width=9)

    with pytest.raises(ValueError, match="generation|original allocation widths"):
        history.record(new, invalid)

    assert history.get(new.identity) is None
    assert history.get(original.identity) is original


@pytest.mark.parametrize("problem", ["generation", "width"])
def test_conflicting_records_in_one_new_batch_are_rejected_before_any_insertion(
    problem: str,
) -> None:
    history = HarqAllocationHistoryStore()
    first = _record()
    second = _record(slot=9) if problem == "generation" else _record(width=9)

    with pytest.raises(ValueError, match="generations|original allocation widths"):
        history.record(first, second)

    assert history.get(first.identity) is None


def test_validation_does_not_commit_history() -> None:
    history = HarqAllocationHistoryStore()
    record = _record()

    history.validate(record)

    assert history.get(record.identity) is None
    history.record(record, replace(record))
    assert history.get(record.identity) is record
