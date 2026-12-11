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

"""Line-by-line translation of ``pucch_freq_filter.m``."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def pucch_freq_filter(mu):
    spacing = 15e3 * 2 ** int(mu)
    delay = 2e-6
    noise = 10.0
    frequency = np.arange(12, dtype=float) * spacing
    covariance = np.sinc(delay * (frequency[:, None] - frequency[None, :]))
    total = np.zeros((12, 12), dtype=complex)
    for shift in (0, 2, 4, 6, 8, 10):
        sequence = np.exp(-2j * np.pi * frequency * (shift / spacing / 12))
        total += sequence[:, None] * sequence[None, :].conj() * covariance
    total += noise * np.eye(12)
    return covariance @ np.linalg.pinv(total)


__all__ = ["pucch_freq_filter"]
