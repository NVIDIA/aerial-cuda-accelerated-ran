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

"""Line-to-line translation of ``nr_matlab/pdcch/pdcch_scrambling.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.common.gold import build_Gold_sequence, build_Gold_sequence_torch


def pdcch_scrambling(e, E: int, rnti: int, N_id: int):
    E = int(E)
    c_init = (int(rnti) * 2**16 + int(N_id)) % 2**31
    if isinstance(e, torch.Tensor):
        sequence = (
            build_Gold_sequence_torch(c_init, E, device=e.device)
            .to(torch.uint8)
            .reshape(-1)
        )
        bits = e.to(torch.uint8).reshape(-1)[:E]
        return torch.bitwise_xor(sequence, bits).reshape(-1, 1), sequence.reshape(-1, 1)
    sequence = np.asarray(build_Gold_sequence(c_init, E), dtype=np.uint8).reshape(-1)
    bits = np.asarray(e, dtype=np.uint8).reshape(-1)[:E]
    return np.bitwise_xor(sequence, bits).reshape(-1, 1), sequence.reshape(-1, 1)
