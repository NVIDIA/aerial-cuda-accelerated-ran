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

"""HARQ runtime constants.

Leaf module: imports nothing from ``config`` so the aggregate ``SimParams`` can
import this without forming a cycle.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Harq

from dataclasses import dataclass

__all__ = ["HarqParams"]


@dataclass
class HarqParams:
    """HARQ (hybrid ARQ) constants."""

    max_harq_retransmission: int = 4
    """Maximum retransmissions of a transport block (``maxHarqRetransmission``)."""
    max_harq_processes: int = 16
    """Maximum parallel stop-and-wait HARQ processes per UE (``maxHarqProcesses``)."""
    retransmission_delay_slots: int = 4
    """Minimum round-trip feedback delay [slots] from a transmission to its
    retransmission opportunity (``retrasmissionDelaySlots``). TDD retries use the
    first link-eligible slot at or after this delay."""
    max_harq_proc_per_slot: int = 2
    """Maximum HARQ processes (TBs) per UE per slot/TTI (``max_harq_proc_per_slot``)."""
    retx_csi_rank: str = "locked"
    """``"locked"`` pins a retransmitting UE's reported rank to the original
    transmission's; ``"free"`` re-selects it at each CSI opportunity."""
    mode: str = "off"
    """Combining mode: ``"off"`` | ``"chase"`` | ``"ir"``."""

    @classmethod
    def from_block(cls, harq: Harq) -> HarqParams:
        """Construct runtime parameters from a public HARQ block.

        Args:
            harq: Public ``Harq`` configuration with combining mode, retry
                limit, rank policy and minimum retry delay in wall-clock slots.

        Returns:
            HarqParams containing the configured values and remaining runtime
            defaults.
        """
        return cls(
            max_harq_retransmission=harq.max_retx,
            retransmission_delay_slots=harq.min_delay_slots,
            retx_csi_rank=getattr(harq, "retx_csi_rank", "locked"),
            mode=harq.mode,
        )
