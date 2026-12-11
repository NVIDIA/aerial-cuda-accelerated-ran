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

"""Complete translation of ``config/initBfChan.m``."""

from __future__ import annotations

import math

import numpy as np


def initBfChan(srsChEstBuffPrms, rng_stream=None):
    n_ue_ant = int(srsChEstBuffPrms.nUeAnt)
    n_gnb_ant = int(srsChEstBuffPrms.nGnbAnt)
    prb_group_size = int(srsChEstBuffPrms.prbGrpSize)
    shape = (math.ceil(273 / prb_group_size), n_gnb_ant, n_ue_ant)
    if rng_stream is None:
        real = np.random.randn(*shape)
        imag = np.random.randn(*shape)
    else:
        count = math.prod(shape)
        real = np.asarray(rng_stream.randn(count)).reshape(shape, order="F")
        imag = np.asarray(rng_stream.randn(count)).reshape(shape, order="F")
    channel = (
        math.sqrt(10 ** (srsChEstBuffPrms.gainDB / 10))
        * math.sqrt(0.5)
        * (real + 1j * imag)
    )
    # MATLAB: last partial PRG duplicates the preceding complete PRG.
    channel[-1, :, :] = channel[math.floor(273 / prb_group_size) - 1, :, :]
    return channel
