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

"""Typed SSB contribution contract for mixed downlink composition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SsbTxContribution:
    allocation_id: str
    pdu_index: int
    ue_indices: tuple[int, ...]
    pdu: Any
    closes_group: bool
    channel: str = "ssb"


def ssb_tx_contribution(
    pdu: Any,
    pdu_index: int,
    *,
    ue_count: int,
) -> SsbTxContribution:
    return SsbTxContribution(
        allocation_id=f"ssb-{pdu_index}",
        pdu_index=int(pdu_index),
        ue_indices=tuple(range(int(ue_count))),
        pdu=pdu,
        closes_group=bool(getattr(pdu, "lastSsbPdu", True)),
    )


__all__ = ["SsbTxContribution", "ssb_tx_contribution"]
