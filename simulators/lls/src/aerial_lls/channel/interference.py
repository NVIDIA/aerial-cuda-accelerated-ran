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

"""Complete translation of ``channel/addInterference.m``."""

from __future__ import annotations

import math

import numpy as np
import torch

from aerial_lls.channel.propagation import Channel


def addInterference(rxSamp, SIR, Chan_UL_interference, carrier, SimCtrl):
    tensor_input = isinstance(rxSamp, torch.Tensor)
    if not tensor_input:
        rxSamp = np.asarray(rxSamp)
    count_interferers = len(Chan_UL_interference)
    for index, channel in enumerate(Chan_UL_interference):
        shape = list(rxSamp.shape)
        shape[-1] = int(channel.Nin)
        normal_count = math.prod(shape)
        rng_stream = getattr(SimCtrl, "matlabRngStream", None)
        if rng_stream is None:
            real = np.random.randn(*shape)
            imag = np.random.randn(*shape)
        else:
            real = np.asarray(rng_stream.randn(normal_count)).reshape(shape, order="F")
            imag = np.asarray(rng_stream.randn(normal_count)).reshape(shape, order="F")
        scale = math.sqrt(10 ** (-SIR / 10 / count_interferers)) * math.sqrt(0.5)
        white_signal = scale * (real + 1j * imag)
        if tensor_input:
            white_signal = torch.as_tensor(
                white_signal,
                dtype=rxSamp.dtype,
                device=rxSamp.device,
            )
        interference, Chan_UL_interference[index] = Channel(
            txSamp=white_signal, Chan=channel, SimCtrl=SimCtrl, carrier=carrier
        )
        rxSamp = rxSamp + interference
        if "chanMatrix_FD_oneSlot" in channel:
            channel.interfChanMatrix_FD_oneSlot = channel.chanMatrix_FD_oneSlot
    return rxSamp, Chan_UL_interference
