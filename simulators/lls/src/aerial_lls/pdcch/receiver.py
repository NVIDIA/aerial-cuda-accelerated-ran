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

"""Public UE PDCCH receiver boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass(frozen=True, slots=True)
class PdcchRxResult:
    outputs: tuple[Any, ...]
    pdu_list: tuple[Any, ...]


def receive_pdcch(
    pdu_list: Sequence[Any],
    tables: Any,
    carrier: Any,
    resource_grid: torch.Tensor,
) -> PdcchRxResult:
    """Detect one complete PDCCH PDU group."""

    from .detector import detPdcch

    pdus = tuple(pdu_list)
    outputs = detPdcch(list(pdus), tables, carrier, resource_grid)
    return PdcchRxResult(outputs=tuple(outputs), pdu_list=pdus)


__all__ = ["PdcchRxResult", "receive_pdcch"]
