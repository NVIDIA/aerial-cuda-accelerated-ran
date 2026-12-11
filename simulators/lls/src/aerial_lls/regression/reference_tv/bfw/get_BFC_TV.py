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

"""Author a standalone BFW compatibility TV."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.twister import MatlabTwister

from .compute_rZF_BFW import compute_rZF_BFW
from .genBfcCoefTv import genBfcCoefTv
from .generate_rnd_channel import generate_rnd_channel


def get_BFC_TV(nLayers, L_gNB, nWeights, tvName, *, stream=None):
    # MATLAB ``rng('default')`` resets the standalone generator to Twister/0.
    stream = stream or MatlabTwister(0)
    bfc = struct(nLayers=int(nLayers), L_gNB=int(L_gNB), nWeights=int(nWeights))
    bfc["lambda"] = 10.0**-2
    sim = struct(
        channelModel="tdl", df_est=24 * 30 * 10**3, N0=10.0**-2, mode="c", ds=100
    )
    channel = generate_rnd_channel(bfc, sim, stream)
    _, weights_gpu, _ = compute_rZF_BFW(channel, bfc)
    return genBfcCoefTv(
        bfc=bfc, channel=channel, coefficients=weights_gpu, tv_name=tvName
    )


__all__ = ["get_BFC_TV"]
