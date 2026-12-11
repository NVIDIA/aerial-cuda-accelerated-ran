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

"""Line-by-line translation of ``derive_pucch_shift.m``."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def derive_pucch_shift(mu):
    frequency = np.arange(12, dtype=float) * (15e3 * 2 ** int(mu))
    delay_spread = 2e-6
    return np.exp(2j * np.pi * frequency * (delay_spread - 1e-6) / 2)


__all__ = ["derive_pucch_shift"]
