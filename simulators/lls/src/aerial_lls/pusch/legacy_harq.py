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

"""Device-resident PUSCH HARQ LLR buffer handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, MutableMapping

import torch

from aerial_lls.pusch.llr_processing import quantize_llr_torch, saturate_llr_torch
from aerial_lls.runtime.numerical_policy import resolve_device


@dataclass
class TorchHarqBuffer:
    rxAttemptCount: int
    llrBuffer: torch.Tensor


def combine_harq_llrs_torch(
    harq_state: MutableMapping[str, Any],
    harq_key: str,
    derate_cbs: Any,
    fp_flag: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    target = (
        derate_cbs.device
        if isinstance(derate_cbs, torch.Tensor) and device is None
        else resolve_device(device)
    )
    current = torch.as_tensor(derate_cbs, device=target)
    if harq_key not in harq_state:
        harq_state[harq_key] = TorchHarqBuffer(1, current.clone())
        return current

    state = harq_state[harq_key]
    previous = torch.as_tensor(state.llrBuffer, dtype=current.dtype, device=target)
    combined = quantize_llr_torch(previous, fp_flag) + quantize_llr_torch(
        current, fp_flag
    )
    combined = saturate_llr_torch(combined, 10000.0)
    state.rxAttemptCount = int(state.rxAttemptCount) + 1
    state.llrBuffer = combined
    harq_state[harq_key] = state
    return combined


__all__ = ["TorchHarqBuffer", "combine_harq_llrs_torch"]
