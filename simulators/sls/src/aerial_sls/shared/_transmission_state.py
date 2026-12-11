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

"""Prepared candidates encoded as ``2 * retransmission_count + has_initial``.

CPU int8 histories use -1 for unrecorded slots. Recorded values are 0: none,
1: initial, 2: RETX, 3: initial + RETX, 4: two RETX, and so on, up to 63 retries.
This metadata encoding is independent of the schedulers' HARQ classifications.
"""

import torch

_RETX_SCALE = 2
_MAX_RETRIES = torch.iinfo(torch.int8).max // _RETX_SCALE


def _encode_transmission_state(retries: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Encode nonnegative retry counts and initial availability on their input device."""
    if bool((retries > _MAX_RETRIES).any()):
        raise ValueError("transmission_state cannot represent more than 63 retries per slot")
    return (retries * _RETX_SCALE + initial).to(torch.int8)


def _decode_transmission_state(state: int) -> tuple[int, bool]:
    """Decode a recorded nonnegative state into retry count and initial availability."""
    retries, initial = divmod(state, _RETX_SCALE)
    return retries, bool(initial)
