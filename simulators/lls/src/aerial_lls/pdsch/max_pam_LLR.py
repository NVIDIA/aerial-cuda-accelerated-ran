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

"""Line-by-line translation of ``max_pam_LLR.m``."""

from __future__ import annotations

import numpy as np


def max_pam_LLR(y, N0, d, m):
    y = np.asarray(y, dtype=np.float64)
    y_soft = np.empty((int(m),) + y.shape, dtype=np.float64)
    y_soft[0] = y
    for i in range(int(m) - 1):
        y_soft[i + 1] = d * 2 ** (int(m) - i - 1) - abs(y_soft[i])
    min1 = (d + np.abs(y_soft)) ** 2
    min2 = (abs(y_soft[-1]) - d) ** 2
    return np.where(y_soft >= 0, (min1 - min2) / N0, (min2 - min1) / N0)
