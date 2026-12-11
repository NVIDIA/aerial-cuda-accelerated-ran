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

"""Complete translation of ``ssb/gen_pss.m``."""

from __future__ import annotations

import numpy as np
import torch


def gen_pss(N_id2, *, device=None):
    """Generate the 127-element NR PSS for ``N_id2``."""
    if device is not None:
        x = torch.zeros(127, dtype=torch.int8, device=device)
        x[:7] = torch.tensor([0, 1, 1, 0, 1, 1, 1], dtype=torch.int8, device=device)
        for index in range(120):
            x[index + 7] = torch.remainder(x[index + 4] + x[index], 2)
        sequence = 1 - 2 * x
        indices = (torch.arange(127, device=device) + 43 * int(N_id2)) % 127
        return sequence.index_select(0, indices)
    x = np.zeros(127, dtype=np.int8)
    x[:7] = [0, 1, 1, 0, 1, 1, 1]
    for index in range(120):
        x[index + 7] = (x[index + 4] + x[index]) % 2
    sequence = 1 - 2 * x
    indices = (np.arange(127) + 43 * int(N_id2)) % 127
    return sequence[indices]
