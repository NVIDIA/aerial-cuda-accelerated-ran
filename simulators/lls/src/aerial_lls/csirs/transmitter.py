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

"""Public CSI-RS transmitter boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass(frozen=True, slots=True)
class CsirsTxResult:
    resource_grid: torch.Tensor
    remapped_grid: Any
    remapped_transpose: Any
    pdu_list: tuple[Any, ...]


def transmit_csirs(
    pdu_list: Sequence[Any],
    tables: Any,
    carrier: Any,
    resource_grid: torch.Tensor,
) -> CsirsTxResult:
    """Map one complete CSI-RS PDU group into ``resource_grid``."""

    from .waveform import genCsirs

    pdus = tuple(pdu_list)
    output, remapped, transpose = genCsirs(list(pdus), tables, carrier, resource_grid)
    return CsirsTxResult(
        resource_grid=output,
        remapped_grid=remapped,
        remapped_transpose=transpose,
        pdu_list=pdus,
    )


__all__ = ["CsirsTxResult", "transmit_csirs"]
