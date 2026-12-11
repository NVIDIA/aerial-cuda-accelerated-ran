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

"""Typed BFW control contribution for mixed downlink composition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class BfwTxContribution:
    allocation_id: str
    pdu_index: int
    ue_indices: tuple[int, ...]
    pdu: Any
    closes_group: bool
    channel: str = "bfw"


def bfw_tx_contribution(pdu: Any, pdu_index: int) -> BfwTxContribution:
    values = pdu.srsChestBufferIndex
    if hasattr(values, "reshape") and hasattr(values, "tolist"):
        values = values.reshape(-1).tolist()
    elif not isinstance(values, (list, tuple)):
        values = (values,)
    return BfwTxContribution(
        allocation_id=f"bfw-{pdu_index}",
        pdu_index=int(pdu_index),
        ue_indices=tuple(dict.fromkeys(int(value) for value in values)),
        pdu=pdu,
        closes_group=bool(getattr(pdu, "lastBfwPdu", True)),
    )


__all__ = ["BfwTxContribution", "bfw_tx_contribution"]
