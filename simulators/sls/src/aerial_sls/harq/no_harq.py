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

"""No-retransmission HARQ model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from .mac import find_next_avail_harq_process
from .outcome import PrepareHarqOutcomes, _capture_outcomes
from .protocol import HarqClassification, HarqStepInput

if TYPE_CHECKING:
    from ..state import HarqState
    from .params import HarqParams

__all__ = ["NoHarq"]


@dataclass
class NoHarq:
    """Disabled Hybrid Automatic Repeat Request (HARQ).

    Packets are delivered on acknowledgment (ACK) or dropped on negative
    acknowledgment (NACK). No retransmission state is carried across slots.
    """

    params: HarqParams

    def classify(
        self,
        ue_id: int,
        harq: HarqState,
        slot: int,
        *,
        n_alloc: int,
    ) -> HarqClassification:
        """Always status=1 — no retransmissions, allocate one fresh process."""
        avail = harq.process_occupied[ue_id]
        num_proc_out = find_next_avail_harq_process(avail)
        if num_proc_out is not None:
            harq.process_occupied[ue_id, num_proc_out] = True
            return HarqClassification(
                status=1,
                active_processes=[num_proc_out],
                retx_alloc=[0] * n_alloc,
            )
        return HarqClassification(status=1, active_processes=[], retx_alloc=[0] * n_alloc)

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
        """Release completed processes, delivering acknowledged payloads in input order.

        Args:
            harq: Mutable HARQ process tensors indexed by UE and process, plus
                any original allocation history to release.
            inputs: Receive outcomes with global UE and process IDs, ACK/NACK
                decisions, and payload sizes in bits; repeated IDs are allowed
                when no outcome consumer is supplied.
            retx_delay: Unused retransmission delay in slots.
            max_retrans: Unused maximum retransmission count.
            pattern: Unused slot pattern for duplex-aware retransmissions.
            direction: Unused link direction, ``"dl"`` or ``"ul"``.
            prepare_outcomes: Optional outcome-batch callback returning a commit
                function. See [HarqModel.step][aerial_sls.harq.protocol.HarqModel.step]
                for the callback contract.

        Returns:
            Payload bits for each ACK and zero for each NACK, retaining input
            order and returning an empty list for empty input.

        Raises:
            ValueError: Outcome preparation is requested and a process repeats or an input
                has an invalid slot, lacks a committed TB, or changes its parameters.
        """
        del retx_delay, max_retrans, pattern, direction
        if prepare_outcomes is not None:
            outcomes = _capture_outcomes(harq, inputs, max_retrans=0)
            commit_payload = prepare_outcomes(outcomes)
        harq.release_processes([(entry.uu, entry.cp) for entry in inputs])
        if prepare_outcomes is not None:
            commit_payload()
        return [0.0 if entry.is_harq else entry.payload_bits for entry in inputs]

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
        """No combining — retx are never scheduled under ``mode='off'``."""
        del stored, n_attempts, mcs_table, harq_retr
        return current, mcs_ue, 1
