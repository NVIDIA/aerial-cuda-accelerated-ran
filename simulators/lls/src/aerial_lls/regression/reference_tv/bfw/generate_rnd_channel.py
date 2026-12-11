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

"""Generate the standalone BFW compatibility channel."""

from __future__ import annotations

import numpy as np

from aerial_lls.interop.matlab.twister import MatlabTwister

_TDL_PROFILES = {
    "a": np.asarray(
        [
            [0.0000, -13.4],
            [0.3819, 0.0],
            [0.4025, -2.2],
            [0.5868, -4.0],
            [0.4610, -6.0],
            [0.5375, -8.2],
            [0.6708, -9.9],
            [0.5750, -10.5],
            [0.7618, -7.5],
            [1.5375, -15.9],
            [1.8978, -6.6],
            [2.2242, -16.7],
            [2.1718, -12.4],
            [2.4942, -15.2],
            [2.5119, -10.8],
            [3.0582, -11.3],
            [4.0810, -12.7],
            [4.4579, -16.2],
            [4.5695, -18.3],
            [4.7966, -18.9],
            [5.0066, -16.6],
            [5.3043, -19.9],
            [9.6586, -29.7],
        ],
        dtype=np.float64,
    ),
    "b": np.asarray(
        [
            [0.0000, 0.0],
            [0.1072, -2.2],
            [0.2155, -4.0],
            [0.2095, -3.2],
            [0.2870, -9.8],
            [0.2986, -1.2],
            [0.3752, -3.4],
            [0.5055, -5.2],
            [0.3681, -7.6],
            [0.3697, -3.0],
            [0.5700, -8.9],
            [0.5283, -9.0],
            [1.1021, -4.8],
            [1.2756, -5.7],
            [1.5474, -7.5],
            [1.7842, -1.9],
            [2.0169, -7.6],
            [2.8294, -12.2],
            [3.0219, -9.8],
            [3.6187, -11.4],
            [4.1067, -14.9],
            [4.2790, -9.2],
            [4.7834, -11.3],
        ],
        dtype=np.float64,
    ),
    "c": np.asarray(
        [
            [0.0000, -4.4],
            [0.2099, -1.2],
            [0.2219, -3.5],
            [0.2329, -5.2],
            [0.2176, -2.5],
            [0.6366, 0.0],
            [0.6448, -2.2],
            [0.6560, -3.9],
            [0.6584, -7.4],
            [0.7935, -7.1],
            [0.8213, -10.7],
            [0.9336, -11.1],
            [1.2285, -5.1],
            [1.3083, -6.8],
            [2.1704, -8.7],
            [2.7105, -13.2],
            [4.2589, -13.9],
            [4.6003, -13.9],
            [5.4902, -15.8],
            [5.6077, -17.1],
            [6.3065, -16.0],
            [6.6374, -15.7],
            [7.0427, -21.6],
            [8.6523, -22.8],
        ],
        dtype=np.float64,
    ),
    "d": np.asarray(
        [
            [0.0000, -0.2],
            [0.0350, -18.8],
            [0.6120, -21.0],
            [1.3630, -22.8],
            [1.4050, -17.9],
            [1.8040, -20.1],
            [2.5960, -21.9],
            [1.7750, -22.9],
            [4.0420, -27.8],
            [7.9370, -23.6],
            [9.4240, -24.8],
            [9.7080, -30.0],
            [12.5250, -27.7],
        ],
        dtype=np.float64,
    ),
    "e": np.asarray(
        [
            [0.0000, -0.03],
            [0.5133, -15.8],
            [0.5440, -18.1],
            [0.5630, -19.8],
            [0.5440, -22.9],
            [0.7112, -22.4],
            [1.9092, -18.6],
            [1.9293, -20.8],
            [1.9589, -22.6],
            [2.6426, -22.3],
            [3.7136, -25.6],
            [5.4524, -20.2],
            [12.0034, -29.8],
            [20.6519, -29.2],
        ],
        dtype=np.float64,
    ),
}


def generate_rnd_channel(bfc, sim, stream: MatlabTwister | None = None):
    n_layers = int(bfc.nLayers)
    n_gnb = int(bfc.L_gNB)
    n_weights = int(bfc.nWeights)
    frequency = float(sim.df_est) * np.arange(n_weights, dtype=np.float64)

    if sim.channelModel == "randomDelay":
        n_taps = int(sim.nTaps)
        rng = stream or MatlabTwister(0)
        tau = float(sim.delaySpread) * np.asarray(rng.rand(n_taps))
        energy = np.asarray(rng.randn(n_taps)) ** 2
    elif sim.channelModel == "tdl":
        mode = str(sim.mode).lower()
        if mode not in _TDL_PROFILES:
            raise ValueError(f"Unsupported BFC TDL profile {sim.mode!r}")
        profile = _TDL_PROFILES[mode]
        tau = profile[:, 0] * float(sim.ds) * 1e-9
        energy = 10.0 ** (profile[:, 1] / 10.0)
        n_taps = energy.size
        rng = stream or MatlabTwister(0)
    else:
        raise ValueError(f"Unsupported BFC channel model {sim.channelModel!r}")

    channel = np.zeros((n_weights, n_layers, n_gnb), dtype=np.complex128)
    count = n_layers * n_gnb
    for tap in range(n_taps):
        spatial = np.sqrt(0.5) * (
            np.asarray(rng.randn(count)) + 1j * np.asarray(rng.randn(count))
        )
        response = np.exp(-2j * np.pi * frequency * tau[tap])
        response = (
            np.outer(spatial, response)
            .reshape((n_gnb, n_layers, n_weights), order="F")
            .transpose(2, 1, 0)
        )
        channel += np.sqrt(energy[tap]) * response

    channel /= np.sqrt(np.mean(np.abs(channel) ** 2))
    return channel


__all__ = ["generate_rnd_channel"]
