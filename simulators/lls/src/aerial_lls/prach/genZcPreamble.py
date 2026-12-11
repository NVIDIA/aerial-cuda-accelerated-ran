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

"""Line-by-line translation of ``nr_matlab/prach/genZcPreamble.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.prach.findDu import findDu


def genZcPreamble(L_RA, C_v, u, *, device=None):
    """Generate the Zadoff-Chu root, cyclic shift, and frequency preamble."""

    length = int(L_RA)
    shift = int(C_v)
    root_index = int(u)
    _d_u, q = findDu(root_index, length)

    if device is not None:
        indices = torch.arange(length, dtype=torch.float64, device=device)
        x_u = torch.exp(-1j * torch.pi * root_index * indices * (indices + 1) / length)
        x_uv = x_u[(indices.to(torch.long) + shift) % length]
        frequency_indices = torch.arange(length, dtype=torch.long, device=device)
        y_uv = torch.conj(x_u[(int(q) * frequency_indices + shift) % length])
        y_uv = torch.sum(x_u) * x_u[shift % length] * y_uv / np.sqrt(length)
        return y_uv, x_uv, x_u

    indices = np.arange(length)
    x_u = np.exp(-1j * np.pi * root_index * indices * (indices + 1) / length)
    x_uv = x_u[(indices + shift) % length]

    frequency_indices = np.arange(length)
    y_uv = np.conj(x_u[(int(q) * frequency_indices + shift) % length])
    y_uv = np.sum(x_u) * x_u[shift % length] * y_uv / np.sqrt(length)
    return y_uv, x_uv, x_u


__all__ = ["genZcPreamble"]
