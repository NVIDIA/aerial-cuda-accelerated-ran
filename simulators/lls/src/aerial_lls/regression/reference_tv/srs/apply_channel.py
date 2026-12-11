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

"""Apply the standalone SRS reference channel."""

import math

import numpy as np

from aerial_lls.interop.matlab.twister import MatlabTwister


def apply_channel(channel, signal, gnb, srs, sim, stream=None):
    n_f = int(gnb.Nf)
    n_gnb = int(gnb.L)
    n_sym = int(srs.nSym)
    rng = stream or MatlabTwister(0)
    received = np.zeros((n_gnb, n_f, n_sym), dtype=np.complex128)
    for resource in range(int(srs.nRes)):
        received += np.einsum(
            "apf,pft->aft",
            np.asarray(channel)[:, :, :, resource],
            np.asarray(signal)[:, :, :, resource],
            optimize=True,
        )
    count = received.size
    noise_real = np.asarray(rng.randn(count)).reshape(received.shape, order="F")
    noise_imag = np.asarray(rng.randn(count)).reshape(received.shape, order="F")
    received += math.sqrt(float(sim.N0) / 2) * (noise_real + 1j * noise_imag)
    return received.transpose(1, 2, 0)


__all__ = ["apply_channel"]
