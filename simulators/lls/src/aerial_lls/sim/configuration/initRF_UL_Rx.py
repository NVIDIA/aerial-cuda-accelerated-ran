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

"""Complete translation of ``config/initRF_UL_Rx.m`` active code."""

from __future__ import annotations

import math

import numpy as np

from aerial_lls.rf.phase_noise import PhaseNoise


def initRF_UL_Rx(SysPar):
    RF = SysPar.RF
    RF.UL_Rx_a1 = 10 ** (RF.UL_Rx_gain_dB / 20)
    RF.UL_Rx_a3 = (
        -500 * RF.UL_Rx_a1 / RF.ref_impedance_ohm / 10 ** (RF.UL_Rx_IIP3_dBm / 10)
    )
    RF.UL_Rx_Th = math.sqrt(-RF.UL_Rx_a1 / 3 / RF.UL_Rx_a3)
    gain_error = 10 ** (RF.UL_Rx_IQ_imblance_gain_dB / 20)
    epsilon = (1 - gain_error) / (1 + gain_error)
    theta = RF.UL_Rx_IQ_imblance_phase_degree * math.pi / 180
    RF.UL_Rx_Gain1 = math.cos(theta / 2) + 1j * epsilon * math.sin(theta / 2)
    RF.UL_Rx_Gain2 = epsilon * math.cos(theta / 2) - 1j * math.sin(theta / 2)
    levels = (
        np.asarray(RF.UL_Rx_PN_spectral_mask_power_dBcPerHz)
        + RF.UL_Rx_PN_level_offset_dB
    )
    RF.UL_Rx_obj_phase_noise = PhaseNoise(
        levels_db=levels,
        offsets_hz=RF.UL_Rx_PN_spectral_mask_freqOffset_Hz,
        sample_rate=SysPar.carrier.f_samp,
        rng_stream=getattr(SysPar.SimCtrl, "matlabRngStream", None),
    )
    return RF
