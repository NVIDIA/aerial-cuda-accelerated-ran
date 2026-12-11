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

"""Complete translation of ``srs/build_SRS_filter.m``."""

import numpy as np

from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.runtime import configuration_context as set_sim_ctrl_module


def build_SRS_filter(
    combSize, nCyclicShifts, delayWidth, shift, *, return_debias=False
):
    n_prbs = 4
    df = 30e3
    n_srs_sc = int(n_prbs * 12 / combSize)
    f = (np.arange(n_srs_sc, dtype=float) * combSize * df)[:, None]
    n0 = 10**-2.0

    tau = delayWidth * shift
    centering = np.exp(2 * np.pi * 1j * tau * f[:, 0])

    cs_spacing = int(n_srs_sc / nCyclicShifts)
    cyclic_shifts = np.zeros((n_srs_sc, int(nCyclicShifts)), dtype=complex)
    for cs_idx in range(int(nCyclicShifts)):
        cyclic_shifts[cs_idx * cs_spacing, cs_idx] = 1
    cyclic_shifts = np.fft.fft(cyclic_shifts, n=n_srs_sc, axis=0)

    kernel = (
        np.diag(np.conj(centering))
        @ _sinc_tbf((f - f.T) * delayWidth)
        @ np.diag(centering)
    )
    r_yy = np.zeros((n_srs_sc, n_srs_sc), dtype=complex)
    for cs_idx in range(int(nCyclicShifts)):
        sequence = cyclic_shifts[:, cs_idx]
        r_yy += np.outer(sequence, np.conj(sequence)) * kernel
    r_yy += n0 * np.eye(n_srs_sc)

    control = set_sim_ctrl_module.SimCtrl
    fp16_algorithm = int(control.fp16AlgoSel) if control is not None else 2
    weights = kernel @ np.linalg.pinv(r_yy)
    weights = fp16nv(weights.real, fp16_algorithm) + 1j * fp16nv(
        weights.imag, fp16_algorithm
    )
    weights = weights.reshape((n_srs_sc, n_srs_sc), order="F")

    r_tot = -np.eye(n_srs_sc, dtype=complex)
    for cs_idx in range(int(nCyclicShifts)):
        sequence = cyclic_shifts[:, cs_idx]
        r_tot += np.diag(sequence) @ weights @ np.diag(np.conj(sequence))
    noise_matrix = r_tot @ np.conj(r_tot.T)
    noise_est_debias = 1 / np.mean(np.diag(noise_matrix))
    return (weights, noise_est_debias) if return_debias else weights


def _sinc_tbf(values):
    values = np.asarray(values, dtype=float)
    output = np.ones_like(values)
    nonzero = values != 0
    output[nonzero] = np.sin(np.pi * values[nonzero]) / (np.pi * values[nonzero])
    return output
