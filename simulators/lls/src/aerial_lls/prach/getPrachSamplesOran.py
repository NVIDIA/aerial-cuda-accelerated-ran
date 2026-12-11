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

"""Translation of ``prach/getPrachSamplesOran.m``."""

import numpy as np
import torch


def getPrachSamplesOran(PrachParams, y_uv_rx):
    left, length, repetitions = (
        int(PrachParams.kBar),
        int(PrachParams.L_RA),
        int(PrachParams.N_rep),
    )
    oran_length = 144 if length == 139 else 864
    right = oran_length - length - left
    tensor_path = isinstance(y_uv_rx, torch.Tensor)
    source = y_uv_rx if tensor_path else np.asarray(y_uv_rx)
    antennas, samples = source.shape
    per_repetition = samples // repetitions
    output = (
        torch.zeros(
            (antennas, oran_length * repetitions),
            dtype=source.dtype,
            device=source.device,
        )
        if tensor_path
        else np.zeros((antennas, oran_length * repetitions), dtype=source.dtype)
    )
    for antenna in range(antennas):
        if tensor_path:
            matrix = source[antenna].reshape(repetitions, per_repetition).T
            padded = torch.cat(
                (
                    torch.zeros(
                        (left, repetitions), dtype=source.dtype, device=source.device
                    ),
                    matrix,
                    torch.zeros(
                        (right, repetitions), dtype=source.dtype, device=source.device
                    ),
                ),
                dim=0,
            )
            output[antenna] = padded.T.contiguous().reshape(-1)
        else:
            matrix = source[antenna].reshape((per_repetition, repetitions), order="F")
            padded = np.vstack(
                (np.zeros((left, repetitions)), matrix, np.zeros((right, repetitions)))
            )
            output[antenna] = padded.reshape(-1, order="F")
    return output
