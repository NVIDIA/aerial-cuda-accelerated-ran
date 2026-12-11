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

"""Public UE PDSCH receiver boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch

PdschArtifactMode = Literal["write", "defer", "skip"]


@dataclass(frozen=True, slots=True)
class PdschRxResult:
    outputs: tuple[Any, ...]
    remapped_grid: Any
    pdu_list: tuple[Any, ...]
    artifact_snapshot: Any | None = None


@dataclass(frozen=True, slots=True)
class PdschPuschStyleRequest:
    """PDSCH-owned input contract for the cross-channel detector composition."""

    pdu_list: tuple[Any, ...]
    tables: Any
    carrier: Any
    resource_grid: torch.Tensor
    noiseless_resource_grid: torch.Tensor
    data_reference_symbols: tuple[torch.Tensor | None, ...] = ()


def receive_pdsch(
    pdu_list: Sequence[Any],
    tables: Any,
    carrier: Any,
    resource_grid: torch.Tensor,
    *,
    csirs_pdu_list: Sequence[Any] = (),
    artifact_mode: PdschArtifactMode = "write",
    shared_cache: Any | None = None,
) -> PdschRxResult:
    """Detect one PDSCH group through the native channel algorithm."""

    pdus = tuple(pdu_list)
    from .detector import detPdsch

    result = detPdsch(
        pduList=list(pdus),
        table=tables,
        carrier=carrier,
        Xtf=resource_grid,
        csirsPduList=list(csirs_pdu_list),
        artifact_mode=artifact_mode,
        shared_cache=shared_cache,
    )
    if artifact_mode == "defer":
        outputs, remapped, snapshot = result
    else:
        outputs, remapped = result
        snapshot = None
    return PdschRxResult(
        outputs=tuple(outputs),
        remapped_grid=remapped,
        pdu_list=pdus,
        artifact_snapshot=snapshot,
    )


def write_pdsch_artifact_snapshot(snapshot: Any) -> bool:
    """Queue a deferred snapshot for the post-commit artifact observer."""

    from aerial_lls.runtime.artifact_request import request_artifact

    return request_artifact("pdsch.ue", snapshot)


__all__ = [
    "PdschArtifactMode",
    "PdschPuschStyleRequest",
    "PdschRxResult",
    "receive_pdsch",
    "write_pdsch_artifact_snapshot",
]
