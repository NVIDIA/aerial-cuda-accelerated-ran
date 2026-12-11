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

"""Transport-block outcomes retained before HARQ processes are released."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .transmission import HarqTransmissionId, transmission_identity, validate_transmission

if TYPE_CHECKING:
    from ..state import HarqState
    from .protocol import HarqStepInput

type PrepareHarqOutcomes = Callable[[tuple[HarqOutcome, ...]], Callable[[], None]]


@dataclass(frozen=True)
class HarqOutcome:
    """Describe one received TB without depending on its mutable process state.

    Args:
        transmission: Global UE, process, and initial slot identifying the TB.
        kind: ``"ack"`` for delivery, ``"retry"`` for a retained NACK, or
            ``"drop"`` for a NACK with no further transmission opportunity.
        slot: Zero-based wall-clock slot of the reception decision.
        payload_bits: Useful payload in bits, excluding padding and FEC bits;
            identical for every attempt of the same TB.

    Raises:
        ValueError: The outcome kind is unknown, the slot is not a nonnegative
            integer at or after the initial transmission, or payload is boolean,
            nonfinite, or negative.
    """

    transmission: HarqTransmissionId
    kind: Literal["ack", "retry", "drop"]
    slot: int
    payload_bits: float

    def __post_init__(self) -> None:
        """Require a recognized decision and valid reception metadata."""
        if self.kind not in {"ack", "retry", "drop"}:
            raise ValueError("HARQ outcome kind must be 'ack', 'retry', or 'drop'")
        if (
            isinstance(self.slot, bool)
            or not isinstance(self.slot, int)
            or self.slot < 0
            or self.slot < self.transmission.initial_slot
        ):
            raise ValueError("HARQ outcome slot must be an integer at or after the initial slot")
        if (
            isinstance(self.payload_bits, bool)
            or not math.isfinite(self.payload_bits)
            or self.payload_bits < 0
        ):
            raise ValueError("HARQ outcome payload must be finite and nonnegative")


def _capture_outcomes(
    harq: HarqState,
    inputs: list[HarqStepInput],
    *,
    max_retrans: int,
) -> tuple[HarqOutcome, ...]:
    """Validate and snapshot the whole batch before any process is changed."""
    outcomes = []
    processes = set()
    for entry in inputs:
        key = (entry.uu, entry.cp)
        if key in processes:
            raise ValueError("a HARQ outcome batch must contain distinct processes")
        processes.add(key)
        if entry.slot != inputs[0].slot:
            raise ValueError("a HARQ outcome batch must belong to one slot")
        identity = transmission_identity(harq, entry.uu, entry.cp)
        validate_transmission(
            harq,
            entry.uu,
            entry.cp,
            rank=entry.ri_harq,
            mcs=entry.mcs_ue,
            coded_tbs=entry.coded_tbs,
            payload_bits=entry.payload_bits,
        )
        if not entry.is_harq:
            kind = "ack"
        elif entry.n_attempts < max_retrans:
            kind = "retry"
        else:
            kind = "drop"
        if harq.allocation_history is not None:
            harq.allocation_history.get(identity)
        outcomes.append(
            HarqOutcome(
                transmission=identity,
                kind=kind,
                slot=entry.slot,
                payload_bits=entry.payload_bits,
            )
        )
    return tuple(outcomes)
