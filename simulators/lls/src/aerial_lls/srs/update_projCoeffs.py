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

"""Translation of ``srs/update_projCoeffs.m``."""

import numpy as np


def update_projCoeffs(
    projCoeffs,
    eq_coeff,
    old_eqCoeff,
    boxIdxs_freq,
    boxIdxs_ver,
    boxIdxs_hor,
    eqBoxIdx_freq,
    eqBoxIdx_ver,
    eqBoxIdx_hor,
    corr_freq,
    corr_gnbVertAnt,
    corr_gnbHorAnt,
    nKeptBoxes,
    freqNumEigs,
    verNumEigs,
    horNumEigs,
):
    correlations = []
    for values, target, source in (
        (boxIdxs_freq, eqBoxIdx_freq, corr_freq),
        (boxIdxs_ver, eqBoxIdx_ver, corr_gnbVertAnt),
        (boxIdxs_hor, eqBoxIdx_hor, corr_gnbHorAnt),
    ):
        matrices = []
        for box in range(nKeptBoxes):
            distance = int(values[box] - target)
            matrix = np.asarray(source)[:, :, abs(distance)]
            matrices.append(np.conj(matrix) if distance < 0 else matrix)
        correlations.append(np.stack(matrices, axis=2))
    delta = np.repeat(
        (np.asarray(eq_coeff) - np.asarray(old_eqCoeff))[..., np.newaxis],
        nKeptBoxes,
        axis=3,
    )
    output = np.zeros_like(delta)
    for box in range(nKeptBoxes):
        value = delta[:, :, :, box]
        value = np.einsum("ij,jkl->ikl", correlations[0][:, :, box], value)
        value = np.einsum("ij,kjl->kil", correlations[1][:, :, box], value)
        value = np.einsum("ij,klj->kli", correlations[2][:, :, box], value)
        output[:, :, :, box] = value
    return np.asarray(projCoeffs) - output
