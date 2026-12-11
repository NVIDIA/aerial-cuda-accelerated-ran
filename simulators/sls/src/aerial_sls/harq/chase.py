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

"""Chase-combining HARQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from .mac import classify_harq, step_harq
from .protocol import HarqClassification, HarqStepInput

if TYPE_CHECKING:
    from ..state import HarqState
    from .outcome import PrepareHarqOutcomes
    from .params import HarqParams

__all__ = ["ChaseHarq"]


@dataclass
class ChaseHarq:
    """Chase-combining Hybrid Automatic Repeat Request (HARQ).

    Retransmissions repeat the same coded bits at a fixed modulation and coding
    scheme (MCS). The receiver sums aligned SINRs before link abstraction.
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
        """Classify one UE's HARQ status."""
        return classify_harq(ue_id, harq, slot, n_alloc=n_alloc)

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
        """Prepare and commit HARQ and optional payload updates for a reception batch.

        Args:
            harq: Shared HARQ process state, updated in place.
            inputs: Receiver decisions for distinct processes in one wall-clock slot.
            retx_delay: Minimum delay in wall-clock slots before a retransmission.
            max_retrans: Maximum retransmissions after the initial attempt.
            pattern: TDD slot types, or ``None`` for fixed-delay FDD timing.
            direction: Link direction used to select eligible TDD retry slots.
            prepare_outcomes: Optional outcome-batch callback returning a commit
                function. See [HarqModel.step][aerial_sls.harq.protocol.HarqModel.step]
                for the callback contract.

        Returns:
            Delivered payload bits per input, excluding padding; zero for every NACK.

        Raises:
            ValueError: An input changes retained TB parameters, or an outcome
                batch repeats a process, has an invalid slot, or lacks a committed TB.
        """
        return step_harq(
            harq,
            inputs,
            retx_delay=retx_delay,
            max_retrans=max_retrans,
            pattern=pattern,
            direction=direction,
            prepare_outcomes=prepare_outcomes,
        )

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
        """Sum aligned retransmission SINRs and keep the scheduled MCS."""
        del n_attempts, mcs_table
        if not harq_retr:
            return current, mcs_ue, 1
        if stored is None:
            raise ValueError("Chase retransmission is missing stored SINR")
        if current.shape != stored.shape:
            raise ValueError(
                "Chase combine requires matching SINR shapes, got "
                f"{current.shape} vs {stored.shape}"
            )
        return current + stored, mcs_ue, 1
