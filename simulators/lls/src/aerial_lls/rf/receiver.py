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

"""Complete translation of ``rf/addRfImpairments_UL_Rx.m`` active code."""

from __future__ import annotations

import numpy as np

from aerial_lls.rf.transmitter import _complex_normals, _limited_cubic


def addRfImpairments_UL_Rx(SysPar, Chan, chSamp):
    RF = SysPar.RF
    samples = np.asarray(chSamp)
    sample_rate_db = 10 * np.log10(SysPar.carrier.f_samp)
    scale = np.sqrt(
        10 ** ((RF.noise_floor_dBmPerHz - 30 + sample_rate_db + Chan.SNR) / 10)
        * 2
        * RF.ref_impedance_ohm
    )
    scaled = scale * samples
    noise_std = np.sqrt(
        10
        ** ((RF.noise_floor_dBmPerHz - 30 + sample_rate_db + RF.UL_Rx_tot_NF_dB) / 10)
        * 2
        * RF.ref_impedance_ohm
    )
    real, imag = _complex_normals(samples.shape, SysPar.SimCtrl)
    noisy = scaled + noise_std * np.sqrt(0.5) * (real + 1j * imag)
    nonlinear = _limited_cubic(
        samples=noisy,
        threshold=RF.UL_Rx_Th,
        linear_gain=RF.UL_Rx_a1,
        cubic_gain=RF.UL_Rx_a3,
    )
    phase_noisy = RF.UL_Rx_obj_phase_noise(nonlinear)
    imbalanced = RF.UL_Rx_Gain1 * phase_noisy + RF.UL_Rx_Gain2 * np.conj(phase_noisy)
    dc_offset = (
        imbalanced + RF.UL_Rx_DC_offset_real_volt + 1j * RF.UL_Rx_DC_offset_imag_volt
    )
    return dc_offset * 10 ** (RF.UL_Rx_baseband_gain_dB / 20)
