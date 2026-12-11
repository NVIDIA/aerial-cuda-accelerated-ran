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

"""Public UE SSB/PBCH receiver boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class SsbRxResult:
    payload: np.ndarray
    error: Any


def receive_ssb(
    pdu: Any,
    ssb_config: Any,
    carrier: Any,
    resource_grid: torch.Tensor,
) -> SsbRxResult:
    """Detect PBCH from one SSB allocation without changing detector math."""

    from .detector import detSsb

    payload, error = detSsb(pdu, ssb_config, carrier, resource_grid)
    return SsbRxResult(payload=payload, error=error)


__all__ = ["SsbRxResult", "receive_ssb"]
