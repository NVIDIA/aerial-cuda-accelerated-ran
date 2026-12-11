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

"""Allocation members distinguish new data from complete retransmission references."""

from __future__ import annotations

from dataclasses import replace

import pytest

from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.scheduler.baseline.groups import AllocationMember


def _retransmission(**overrides: object) -> AllocationMember:
    fields = {
        "ue_id": 2,
        "queue_index": 0,
        "process_id": 1,
        "rank": 1,
        "bits_per_prb": 0.0,
        "harq": HarqTransmissionId(2, 1, 4),
        "original_allocation_index": 0,
    }
    return AllocationMember(**(fields | overrides))  # ty: ignore[invalid-argument-type]  # Deliberately allow invalid field values for validation tests.


@pytest.mark.parametrize("missing", ["harq", "original_allocation_index"])
def test_incomplete_retransmission_metadata_is_rejected(missing: str) -> None:
    with pytest.raises(ValueError, match="must be set together"):
        _retransmission(**{missing: None})


@pytest.mark.parametrize("index", [-1, 1.5, True, False])
def test_original_allocation_index_requires_a_nonnegative_non_boolean_integer(
    index: float | bool,
) -> None:
    with pytest.raises(ValueError, match="original_allocation_index"):
        _retransmission(original_allocation_index=index)


@pytest.mark.parametrize("density", [-1.0, 1.0, float("nan"), float("inf"), float("-inf")])
def test_retransmission_rejects_nonzero_or_nonfinite_sizing_density(density: float) -> None:
    with pytest.raises(ValueError, match="bits_per_prb must be zero"):
        _retransmission(bits_per_prb=density)


def test_replacing_one_metadata_field_cannot_create_an_incomplete_reference() -> None:
    member = _retransmission()

    with pytest.raises(ValueError, match="must be set together"):
        replace(member, harq=None)
