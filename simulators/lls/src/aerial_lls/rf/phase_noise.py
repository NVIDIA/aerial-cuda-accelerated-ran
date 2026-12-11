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

"""Stateful Python phase-noise object replacing ``comm.PhaseNoise``."""

from __future__ import annotations

import numpy as np


class PhaseNoise:
    """Apply a PSD-shaped phase process using the configured mask.

    The object preserves state between calls like MATLAB's System object. Its
    numerical parity is validated separately from configuration translation.
    """

    def __init__(
        self, levels_db, offsets_hz, sample_rate: float, rng_stream=None
    ) -> None:
        self.levels_db = np.asarray(levels_db, dtype=float)
        self.offsets_hz = np.asarray(offsets_hz, dtype=float)
        self.sample_rate = float(sample_rate)
        self.rng_stream = rng_stream
        self.phase_tail = 0.0

    def __call__(self, samples):
        values = np.asarray(samples)
        count = values.shape[0]
        if count == 0:
            return values.copy()
        normal = self._randn(count)
        # Use the integrated mask power as the innovation variance. This keeps
        # the replacement stateful and mask-dependent while the exact oracle
        # comparison remains a separate RF scenario gate.
        order = np.argsort(self.offsets_hz)
        offsets = self.offsets_hz[order]
        density = 10 ** (self.levels_db[order] / 10)
        variance = max(float(2 * np.trapezoid(density, offsets)), 0.0)
        innovations = normal * np.sqrt(variance / self.sample_rate)
        phase = self.phase_tail + np.cumsum(innovations)
        self.phase_tail = float(phase[-1])
        reshape = (count,) + (1,) * (values.ndim - 1)
        return values * np.exp(1j * phase).reshape(reshape)

    def reset(self) -> None:
        self.phase_tail = 0.0

    def _randn(self, count: int):
        if self.rng_stream is None:
            return np.random.randn(count)
        return np.asarray(self.rng_stream.randn(count), dtype=float)
