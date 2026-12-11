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

"""Complete translation of ``ssb/gen_sss.m``."""

from __future__ import annotations

import numpy as np
import torch


def gen_sss(N_id1, N_id2, *, device=None):
    """Generate the 127-element NR SSS for ``N_id1`` and ``N_id2``."""
    if device is not None:
        x0 = torch.zeros(127, dtype=torch.int8, device=device)
        x1 = torch.zeros(127, dtype=torch.int8, device=device)
        x0[0] = x1[0] = 1
        for index in range(120):
            x0[index + 7] = torch.remainder(x0[index + 4] + x0[index], 2)
            x1[index + 7] = torch.remainder(x1[index + 1] + x1[index], 2)
        x0, x1 = 1 - 2 * x0, 1 - 2 * x1
        m0 = 15 * (int(N_id1) // 112) + 5 * int(N_id2)
        m1 = int(N_id1) % 112
        indices = torch.arange(127, device=device)
        return x0[(indices + m0) % 127] * x1[(indices + m1) % 127]
    x0 = np.zeros(127, dtype=np.int8)
    x1 = np.zeros(127, dtype=np.int8)
    x0[0] = 1
    x1[0] = 1
    for index in range(120):
        x0[index + 7] = (x0[index + 4] + x0[index]) % 2
        x1[index + 7] = (x1[index + 1] + x1[index]) % 2
    x0 = 1 - 2 * x0
    x1 = 1 - 2 * x1
    m0 = 15 * (int(N_id1) // 112) + 5 * int(N_id2)
    m1 = int(N_id1) % 112
    indices = np.arange(127)
    return x0[(indices + m0) % 127] * x1[(indices + m1) % 127]
