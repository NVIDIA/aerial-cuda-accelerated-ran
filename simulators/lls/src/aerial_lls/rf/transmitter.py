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

"""Complete translation of ``rf/addRfImpairments_DL_Tx.m`` active code."""

from __future__ import annotations

import numpy as np


def addRfImpairments_DL_Tx(SysPar, txSamp):
    RF = SysPar.RF
    samples = np.asarray(txSamp)
    noise_std = np.sqrt(10 ** (RF.DL_Tx_signal_distortion_var_dB / 10))
    real, imag = _complex_normals(samples.shape, SysPar.SimCtrl)
    distorted = samples + noise_std * np.sqrt(0.5) * (real + 1j * imag)
    power_db = RF.DL_Tx_IIP3_dBm - 20 - 30
    scale = np.sqrt(10 ** (power_db / 10) * 2 * RF.ref_impedance_ohm)
    scaled = scale * distorted
    imbalanced = RF.DL_Tx_Gain1 * scaled + RF.DL_Tx_Gain2 * np.conj(scaled)
    phase_noisy = RF.DL_Tx_obj_phase_noise(imbalanced)
    nonlinear = _limited_cubic(
        samples=phase_noisy,
        threshold=RF.DL_Tx_Th,
        linear_gain=RF.DL_Tx_a1,
        cubic_gain=RF.DL_Tx_a3,
    )
    return nonlinear / scale / RF.DL_Tx_a1


def _limited_cubic(samples, threshold, linear_gain, cubic_gain):
    output = np.zeros_like(samples, dtype=complex)
    saturated = np.abs(samples) >= threshold
    output[saturated] = threshold / np.abs(samples[saturated]) * samples[saturated]
    active = ~saturated
    values = samples[active]
    output[active] = linear_gain * values + cubic_gain * values * np.abs(values) ** 2
    return output


def _complex_normals(shape, SimCtrl):
    count = int(np.prod(shape))
    stream = getattr(SimCtrl, "matlabRngStream", None)
    if stream is None:
        return np.random.randn(*shape), np.random.randn(*shape)
    real = np.asarray(stream.randn(count)).reshape(shape, order="F")
    imag = np.asarray(stream.randn(count)).reshape(shape, order="F")
    return real, imag
