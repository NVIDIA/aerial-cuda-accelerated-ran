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

"""Line-by-line translation of ``ssb/pbch_scrambling.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.common.gold import build_Gold_sequence, build_Gold_sequence_torch


def pbch_scrambling(e, E, N_id, L_max, block_idx):
    length = int(E)
    v = int(block_idx) % (4 if int(L_max) == 4 else 8)
    if isinstance(e, torch.Tensor):
        sequence = (
            build_Gold_sequence_torch(int(N_id), (v + 1) * length, device=e.device)
            .to(torch.uint8)
            .reshape(-1)
        )
        bits = e.to(torch.uint8).reshape(-1)[:length]
        return torch.bitwise_xor(sequence[v * length : (v + 1) * length], bits).reshape(
            -1, 1
        )
    sequence = np.asarray(
        build_Gold_sequence(int(N_id), (v + 1) * length), dtype=np.uint8
    ).reshape(-1)
    bits = np.asarray(e, dtype=np.uint8).reshape(-1)[:length]
    return np.bitwise_xor(sequence[v * length : (v + 1) * length], bits).reshape(-1, 1)
