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

"""HarqModel Protocol + data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

import torch

if TYPE_CHECKING:
    from ..state import HarqState
    from .outcome import PrepareHarqOutcomes

__all__ = ["HarqClassification", "HarqModel", "HarqStepInput"]


@dataclass
class HarqClassification:
    """Per-UE HARQ status returned by :meth:`HarqModel.classify`.

    ``status``:
      1 = no pending retransmissions → scheduler allocates a fresh process.
      2 = one pending retransmission + capacity for a new process.
      3 = two pending retransmissions → no new packet this slot.

    ``active_processes``: 0-based process IDs allocated/retransmitting this slot.

    ``retx_alloc``: length-``n_alloc`` list; entry ``ia`` is 0 (no retx),
      1 (process active_processes[0] retransmits on allocation ia), or
      2 (process active_processes[1] retransmits on allocation ia).
      Only non-zero for status=3 UEs.
      These values map directly to scheduler's ``order_last_mcs[ia, i_ue]`` for wiring
      retransmission decisions into the scheduler.
    """

    status: int
    active_processes: list[int]
    retx_alloc: list[int] = field(default_factory=list)


@dataclass
class HarqStepInput:
    """Per-process receiver output consumed by :meth:`HarqModel.step`.

    Carries everything produced by the receiver for one HARQ process so that
    ``step`` can update the HARQ state machine without accessing receiver
    internals. All entries in a single batch share the same ``slot``.
    """

    uu: int  # global UE id (field kept as `uu` for back-compat; value is the UE)
    cp: int  # 0-based HARQ process index
    is_harq: int  # 1 = NACK, 0 = ACK
    n_attempts: int  # prior transmission count (0 on the first TX)
    sinr_f: torch.Tensor  # (rows, cols) accumulated SINR after combining
    slot: int  # current zero-based slot index
    payload_bits: float  # Useful payload [bits] to deliver on ACK.
    prb_inds: list[int]  # 0-based allocation indices for this process
    ri_harq: int  # rank (number of layers)
    mcs_ue: int  # MCS index used for this transmission
    coded_tbs: float  # Transport-block bits including padding, before FEC coding.


class HarqModel(Protocol):
    """Swappable HARQ block interface.

    Implementations: :class:`~aerial_sls.harq.chase.ChaseHarq`,
    :class:`~aerial_sls.harq.no_harq.NoHarq`,
    :class:`~aerial_sls.harq.ir.HarqIr`.
    """

    def classify(
        self,
        ue_id: int,
        harq: HarqState,
        slot: int,
        *,
        n_alloc: int,
    ) -> HarqClassification:
        """Classify one UE's HARQ status for scheduling.

        Reads ``harq.process_occupied[ue_id]`` and
        ``harq.retransmission_slots[ue_id]`` to determine how many
        retransmissions are due this slot. For status 1 or 2, allocates the
        next free process in the same HARQ state.

        Args:
            ue_id: 0-based global UE index.
            harq: HARQ process state, mutated in place for process allocation.
            slot: current zero-based slot index.
            n_alloc: number of scheduler PRBG allocations.

        Returns:
            :class:`HarqClassification` for this UE.
        """
        ...

    def step(
        self,
        harq: HarqState,
        inputs: list[HarqStepInput],
        *,
        retx_delay: int,
        max_retrans: int,
        pattern: tuple[str, ...] | None = None,
        direction: Literal["dl", "ul"] = "dl",
        prepare_outcomes: PrepareHarqOutcomes | None = None,
    ) -> list[float]:
        """Run the batched HARQ state machine over all process entries for a slot.

        Mutates ``harq`` in place per entry:
        - NACK + attempts < max: preserves the TB parameters, increments the
          attempt count, and stores retransmission allocations, timing, and SINR.
        - ACK or max retransmissions reached: releases the process.

        All entries are assumed to belong to the same slot (same ``slot``).

        Args:
            harq: HARQ process state.
            inputs: one :class:`HarqStepInput` per active HARQ process this slot.
            retx_delay: slots between retransmissions (``p.harq.retransmission_delay_slots``).
            max_retrans: ``p.harq.max_harq_retransmission``.
            pattern: optional wall-clock TDD slot pattern.
            direction: link direction used to defer retries to eligible slots.
            prepare_outcomes: Optional callback accepting the tuple of
                ``HarqOutcome`` records for the reception batch. It validates and
                computes payload updates without changing live state, then returns
                a no-argument commit function that must not raise or validate again.
                Preparation errors leave HARQ and payload state unchanged; the
                commit runs in the same call, with no intervening external callbacks.

        Returns:
            Delivered payload bits per input entry, excluding padding; ``0.0``
            for entries that NACK or reach max-retx without a final ACK.

        Raises:
            ValueError: An input changes retained TB parameters, or an outcome
                batch repeats a process, has an invalid slot, or lacks a committed TB.
        """
        ...

    def combine(
        self,
        current: torch.Tensor,
        stored: torch.Tensor | None,
        *,
        mcs_ue: int,
        n_attempts: int,
        mcs_table: torch.Tensor,
        harq_retr: bool,
    ) -> tuple[torch.Tensor, int, int]:
        """Return combined SINR, effective MCS, and the EESM transmission count."""
        ...
