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

"""Line-to-line translation of ``nr_matlab/shared/polar_rate_match.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.fec.polar.constants import P


def polar_rate_match(d, N: int, K: int, E: int):
    N = int(N)
    K = int(K)
    E = int(E)
    tensor_path = isinstance(d, torch.Tensor)
    encoded = (
        torch.as_tensor(d, dtype=torch.uint8, device=d.device).reshape(-1)[:N]
        if tensor_path
        else np.asarray(d, dtype=np.uint8).reshape(-1)[:N]
    )
    encoded_size = encoded.numel() if tensor_path else encoded.size
    if encoded_size != N:
        raise ValueError(f"polar_rate_match expected N={N} bits, got {encoded_size}")

    indices = np.asarray(
        [P[(32 * index) // N] * (N // 32) + index % (N // 32) for index in range(N)],
        dtype=np.int64,
    )
    interleaved = (
        encoded.index_select(
            0, torch.as_tensor(indices, dtype=torch.long, device=encoded.device)
        )
        if tensor_path
        else encoded[indices]
    )
    if E >= N:
        output = (
            interleaved.index_select(0, torch.arange(E, device=encoded.device) % N)
            if tensor_path
            else interleaved[np.arange(E) % N]
        )
    elif K / E <= 7 / 16:
        output = interleaved[N - E :]
    else:
        output = interleaved[:E]
    return output.reshape(-1, 1)
