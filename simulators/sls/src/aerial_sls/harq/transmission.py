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

"""Canonical identity and fixed transmission parameters for a HARQ process."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..state import HarqState


@dataclass(frozen=True)
class HarqTransmissionId:
    """Identify a TB by global UE, process, and its first zero-based slot."""

    ue_id: int
    process_id: int
    initial_slot: int


def transmission_identity(harq: HarqState, ue: int, process: int) -> HarqTransmissionId:
    """Read the current TB identity from the common process state."""
    slot = int(harq.initial_slot[ue, process])
    if slot < 0 or not bool(harq.process_occupied[ue, process]):
        raise ValueError(f"UE {ue} process {process} has no committed HARQ transmission")
    return HarqTransmissionId(ue, process, slot)


def validate_transmission(
    harq: HarqState,
    ue: int,
    process: int,
    *,
    rank: int,
    mcs: int,
    coded_tbs: float,
    payload_bits: float,
) -> None:
    """Require valid TB parameters and preserve them for an initialized process."""
    if rank < 1 or mcs < 0 or not math.isfinite(coded_tbs) or coded_tbs <= 0:
        raise ValueError("HARQ transmission parameters must describe a valid TB")
    if not 0 <= payload_bits <= coded_tbs:
        raise ValueError("HARQ payload bits must be between zero and the transport-block size")
    if int(harq.initial_slot[ue, process]) >= 0:
        original = (
            int(harq.rank[ue, process]),
            int(harq.mcs[ue, process]),
            float(harq.coded_tbs[ue, process]),
            float(harq.payload_bits[ue, process]),
        )
        if (rank, mcs, coded_tbs, payload_bits) != original:
            raise ValueError(
                "HARQ retransmissions must preserve original rank, MCS, "
                "transport-block size, and payload size"
            )


def record_transmission(
    harq: HarqState,
    ue: int,
    process: int,
    *,
    slot: int,
    rank: int,
    mcs: int,
    coded_tbs: float,
    payload_bits: float,
) -> None:
    """Initialize a TB once; subsequent attempts validate the retained parameters."""
    if slot < 0:
        raise ValueError("a HARQ transmission requires a nonnegative slot")
    validate_transmission(
        harq, ue, process, rank=rank, mcs=mcs, coded_tbs=coded_tbs, payload_bits=payload_bits
    )
    if int(harq.initial_slot[ue, process]) < 0:
        harq.initial_slot[ue, process] = slot
        harq.rank[ue, process] = rank
        harq.mcs[ue, process] = mcs
        harq.coded_tbs[ue, process] = coded_tbs
        harq.payload_bits[ue, process] = payload_bits
    harq.process_occupied[ue, process] = True
