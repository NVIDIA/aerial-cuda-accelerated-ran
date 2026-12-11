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

"""Public PDSCH transmitter boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass(frozen=True, slots=True)
class PdschTxResult:
    """Device-resident products from one complete PDSCH PDU group."""

    resource_grid: torch.Tensor
    component_grid: torch.Tensor
    remapped_grid: Any
    remapped_transpose: Any
    pdu_list: tuple[Any, ...]
    csirs_pdu_list: tuple[Any, ...]
    params: tuple[Any, ...]
    payloads: tuple[torch.Tensor, ...]
    tx_data: tuple[Any, ...]
    compatibility_state: Any
    case_id: int | None = None
    rng_final_offset: int | None = None


def transmit_pdsch(
    pdu_list: Sequence[Any],
    tables: Any,
    carrier: Any,
    resource_grid: torch.Tensor,
    *,
    csirs_pdu_list: Sequence[Any] = (),
    downlink_channels: Sequence[Any] = (),
) -> PdschTxResult:
    """Map one complete PDSCH group while preserving accepted kernel behavior."""

    from .waveform import genPdsch

    pdus = tuple(pdu_list)
    csirs_pdus = tuple(csirs_pdu_list)
    state = genPdsch(
        list(pdus),
        tables,
        carrier,
        Xtf=resource_grid,
        csirsPduList=list(csirs_pdus),
        Chan_DL=list(downlink_channels),
    )
    return PdschTxResult(
        resource_grid=state.Xtf,
        component_grid=state.Xtf1,
        remapped_grid=state.Xtf_remap,
        remapped_transpose=state.Xtf_remap_trsnzp,
        pdu_list=pdus,
        csirs_pdu_list=csirs_pdus,
        params=tuple(state.PdschParamsList),
        payloads=tuple(state.pdsch_payload_list),
        tx_data=tuple(state.txDataList),
        compatibility_state=state,
    )


__all__ = ["PdschTxResult", "transmit_pdsch"]
