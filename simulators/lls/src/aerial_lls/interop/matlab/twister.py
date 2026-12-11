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

"""MATLAB-compatible Twister stream for translated reference generators.

MATLAB's client ``rng('default')`` uses MT19937 with seed 5489 and the
Ziggurat transform for ``randn``.  NumPy exposes the same MT19937 state, but
its normal transform is different, so the transform is implemented here.
"""

from __future__ import annotations

import math

import numpy as np

_R = 3.65415288536101
_V = 0.004928673233974669


def _ziggurat_tables():
    x = np.zeros(257, dtype=np.float64)
    f = np.zeros(256, dtype=np.float64)
    x[255] = _R
    f[255] = math.exp(-0.5 * _R * _R)
    for index in range(254, 0, -1):
        x[index] = math.sqrt(-2.0 * math.log(_V / x[index + 1] + f[index + 1]))
        f[index] = math.exp(-0.5 * x[index] * x[index])
    f[0] = 1.0
    x[256] = _V / f[255]
    return x, f


_X, _F = _ziggurat_tables()


class MatlabTwister:
    """Stateful client-MATLAB Twister stream supporting ``rand`` and ``randn``."""

    def __init__(self, seed: int = 0) -> None:
        # MATLAB maps the public default seed zero to MT19937's original seed.
        self.seed = int(seed)
        self.generator = "twister"
        self._stream = np.random.RandomState(5489 if int(seed) == 0 else int(seed))

    def _raw32(self) -> int:
        return int(self._stream.randint(0, 2**32, dtype=np.uint32))

    def _uniform53(self) -> float:
        high = self._raw32() >> 5
        low = self._raw32() >> 6
        return (high * 67108864.0 + low) * (2.0**-53)

    def rand(self, n_values: int):
        return self._stream.rand(int(n_values))

    def payload_bits(self, n_bits: int):
        return (self.rand(n_bits) >= 0.5).astype(np.uint8)

    def clone(self) -> "MatlabTwister":
        """Copy the exact MATLAB-visible MT19937 state."""

        clone = MatlabTwister(self.seed)
        clone._stream.set_state(self._stream.get_state())
        return clone

    def _sample_ziggurat_normal_tail(self, candidate: float) -> float:
        """Draw the signed Gaussian tail using the existing Ziggurat rejection rule."""
        while True:
            tail = -math.log(self._uniform53()) / _R
            acceptance = -math.log(self._uniform53())
            if tail * tail < 2.0 * acceptance:
                return _R + tail if candidate >= 0.0 else -_R - tail

    def randn(self, n_values: int):
        output = np.empty(int(n_values), dtype=np.float64)
        for output_index in range(output.size):
            while True:
                first = self._raw32()
                second = self._raw32()
                table_index = second >> 24
                uniform = ((first >> 3) * 16777216.0 + (second & 0x00FFFFFF)) * (
                    2.0**-52
                ) - 1.0
                candidate = uniform * _X[table_index + 1]

                if _X[table_index] >= abs(candidate):
                    output[output_index] = candidate
                    break

                if table_index != 255:
                    threshold = (
                        _F[table_index] - _F[table_index + 1]
                    ) * self._uniform53() + _F[table_index + 1]
                    if threshold < math.exp(-0.5 * candidate * candidate):
                        output[output_index] = candidate
                        break
                    continue

                output[output_index] = self._sample_ziggurat_normal_tail(candidate)
                break
        return output


__all__ = ["MatlabTwister"]
