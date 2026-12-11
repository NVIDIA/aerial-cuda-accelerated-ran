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

"""Translation of ``shared/uint8_convert.m``."""

import numpy as np


def uint8_convert(data_bits, b7msb=1):
    bits = np.asarray(data_bits).reshape(-1, order="F")
    return _pack_bits(bits, b7msb)


def _pack_bits(bits: np.ndarray, b7msb: int) -> np.ndarray:
    """Pack an already flattened array without changing its input dtype."""
    bits = np.pad(bits, (0, (-bits.size) % 8))
    groups = bits.reshape((-1, 8))
    weights = 2 ** (np.arange(8) if b7msb else np.arange(7, -1, -1))
    return np.sum(groups * weights, axis=1).astype(np.uint8)
