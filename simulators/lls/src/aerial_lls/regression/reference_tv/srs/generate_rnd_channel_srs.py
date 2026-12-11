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

"""Generate the standalone SRS compatibility channel."""

import math

import numpy as np

from aerial_lls.interop.matlab.twister import MatlabTwister


def _reshape(values, shape):
    return np.asarray(values).reshape(shape, order="F")


def generate_rnd_channel_srs(gnb, srs, sim, stream=None):
    n_f = int(gnb.Nf)
    n_gnb = int(gnb.L)
    spacing = float(gnb.df)
    n_resources = int(srs.nRes)
    rng = stream or MatlabTwister(0)
    frequency = spacing * np.arange(n_f, dtype=np.float64)

    if str(sim.channelModel).lower() == "awgn":
        n_taps = 1
        tau = np.zeros((n_taps, n_resources))
        amplitudes = np.ones((n_taps, n_resources))
        spatial = np.ones((n_gnb, 4, n_resources))
    elif str(sim.channelModel).lower() == "randomdelay":
        n_taps = int(sim.nTaps)
        tau = float(sim.delaySpread) * _reshape(
            rng.rand(n_taps * n_resources), (n_taps, n_resources)
        )
        amplitudes = math.sqrt(0.5) * (
            _reshape(rng.randn(n_taps * n_resources), (n_taps, n_resources))
            + 1j * _reshape(rng.randn(n_taps * n_resources), (n_taps, n_resources))
        )
        spatial = math.sqrt(0.5) * (
            _reshape(rng.randn(n_gnb * 4 * n_resources), (n_gnb, 4, n_resources))
            + 1j * _reshape(rng.randn(n_gnb * 4 * n_resources), (n_gnb, 4, n_resources))
        )
    else:
        raise ValueError(f"Unsupported SRS channel model {sim.channelModel!r}")

    channel = np.zeros((n_gnb, 4, n_f, n_resources), dtype=np.complex128)
    # MATLAB intentionally indexes a(t) linearly, so every resource uses the
    # first amplitude and delay columns while retaining its own spatial draw.
    linear_amplitudes = amplitudes.reshape(-1, order="F")
    linear_delays = tau.reshape(-1, order="F")
    for resource in range(n_resources):
        signature = np.zeros(n_f, dtype=np.complex128)
        for tap in range(n_taps):
            signature += linear_amplitudes[tap] * np.exp(
                -2j * np.pi * linear_delays[tap] * frequency
            )
        response = spatial[:, :, resource, None] * signature[None, None, :]
        response /= math.sqrt(float(np.mean(np.abs(response) ** 2)))
        channel[:, :, :, resource] = response
    return channel


__all__ = ["generate_rnd_channel_srs"]
