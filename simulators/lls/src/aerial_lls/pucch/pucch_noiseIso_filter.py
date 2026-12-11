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

"""Line-by-line translation of ``pucch_noiseIso_filter.m``."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def pucch_noiseIso_filter(mu):
    noise_dim = 8
    spacing = 15e3 * 2 ** int(mu)
    frequency = np.arange(12, dtype=float) * spacing
    kernel = np.sinc((frequency[:, None] - frequency[None, :]) * 2e-6)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    order = np.argsort(eigenvalues)[::-1]
    vectors = eigenvectors[:, order]
    return vectors[:, 12 - noise_dim : 12].conj().T, noise_dim


__all__ = ["pucch_noiseIso_filter"]
