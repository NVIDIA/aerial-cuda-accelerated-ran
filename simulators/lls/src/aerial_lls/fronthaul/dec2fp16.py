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

"""Translation of ``shared/dec2fp16.m``."""

import numpy as np


def dec2fp16(x):
    """Reproduce the source's actual R2024a uint16 arithmetic.

    ``dec2fp16.m`` keeps its intermediates unsigned and uses OR for the
    normal-number mask.  That is not IEEE half decoding; MAT-011 records the
    source issue.  Fidelity requires preserving the observed behavior here.
    """
    bits = np.asarray(x, dtype=np.uint16)
    sign = ((bits & 0x8000) >> 15).astype(np.uint16)
    exp = np.maximum(((bits & 0x7C00) >> 10).astype(np.int16) - 15, 0)
    mant = bits & 0x03FF
    # uint16 division rounds to the nearest integer in this MATLAB expression.
    rounded_fraction = np.floor(mant.astype(float) / 1024.0 + 0.5)
    y = (1 - sign.astype(float)) * (1 + rounded_fraction) * np.power(2.0, exp)
    y = np.clip(np.rint(y), 0, 65535)
    infinity = (exp == 16) & (mant == 0)
    y = np.where(infinity, np.where(sign, 0, 65535), y)
    y = np.where((exp == 16) & (mant != 0), np.nan, y)
    return y
