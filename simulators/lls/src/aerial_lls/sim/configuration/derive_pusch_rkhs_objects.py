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

"""Complete translation of ``config/derive_pusch_rkhs_objects.m``."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.configuration.derive_srs_rkhs_objects import (
    _bit_reverse_order,
    _largest_eigenpairs,
    _sinc_tbf,
)


@lru_cache(maxsize=1)
def derive_pusch_rkhs_objects():
    padded_dmrs_sizes = [32, 64, 128, 256, 512, 1024]
    padded_eigen_count = 6
    interpolation_eigen_count = 6
    prb_size_count = 64
    eigen_count = 3
    padded_eigenvectors = []
    interpolation_vectors = []
    fft_parameters = []

    for padded_dmrs_size in padded_dmrs_sizes:
        dmrs = np.arange(padded_dmrs_size, dtype=float).reshape(-1, 1)
        kernel = _sinc_tbf((dmrs - dmrs.T) / padded_dmrs_size)
        vectors, _ = _largest_eigenpairs(kernel, padded_eigen_count)
        padded_eigenvectors.append(vectors.T)

        interpolation = (np.arange(-1, 2 * padded_dmrs_size, dtype=float) / 2).reshape(
            -1, 1
        )
        kernel = _sinc_tbf((interpolation - interpolation.T) / padded_dmrs_size)
        vectors, values = _largest_eigenpairs(kernel, interpolation_eigen_count)
        interpolation_vectors.append(vectors @ np.diag(np.sqrt(values)))

        second_size = math.floor(padded_dmrs_size / 32)
        time = np.arange(32).reshape(-1, 1)
        frequency = np.arange(second_size).reshape(1, -1)
        fft_parameters.append(
            struct(
                secondStageFourierSize=second_size,
                secondStageTwiddleFactors=np.exp(
                    -2j * np.pi * time * frequency / padded_dmrs_size
                ),
                secondStageFourierPerm=_bit_reverse_order(second_size),
                nZpDmrsSc=padded_dmrs_size,
            )
        )

    correlations = []
    basis_changes = []
    eigenvalues_table = []
    interpolation_basis = []
    prb_parameters = []
    for prb_count in range(1, prb_size_count + 1):
        dmrs_count = prb_count * 6
        exponent_extra = 2 if prb_count <= 4 else 1
        padded_dmrs_size = min(
            2 ** (math.ceil(math.log2(dmrs_count)) + exponent_extra), 2048
        )
        dmrs = np.arange(dmrs_count, dtype=float).reshape(-1, 1)
        kernel = _sinc_tbf((dmrs - dmrs.T) / padded_dmrs_size)
        vectors, values = _largest_eigenpairs(kernel, eigen_count)
        eigenvalues_table.append(values)

        padded_index = int(math.log2(padded_dmrs_size) - 5)
        padded_vectors = padded_eigenvectors[padded_index].T
        change, *_ = np.linalg.lstsq(
            padded_vectors[:dmrs_count, :], vectors, rcond=None
        )
        basis_changes.append(change.T)

        cp_count = math.floor(padded_dmrs_size * 0.1386)
        correlation = np.empty(
            (padded_dmrs_size, eigen_count, eigen_count), dtype=complex
        )
        for row in range(eigen_count):
            for column in range(eigen_count):
                correlation[:, row, column] = (
                    np.fft.ifft(
                        np.conj(vectors[:, row]) * vectors[:, column],
                        n=padded_dmrs_size,
                    )
                    * padded_dmrs_size
                )
        half_correlation = np.squeeze(correlation[padded_dmrs_size // 2, :, :])
        correlations.append(np.transpose(correlation, (1, 2, 0))[:, :, :cp_count])

        interpolation_vector = interpolation_vectors[padded_index]
        dmrs_indices = 2 * np.arange(dmrs_count) + 1
        embedded = np.zeros((2 * padded_dmrs_size + 1, eigen_count), dtype=complex)
        embedded[dmrs_indices, :] = vectors
        interpolation_basis.append(
            interpolation_vector.conj().T @ embedded @ np.diag(values**-1)
        )
        prb_parameters.append(
            struct(
                nZpDmrsSc=padded_dmrs_size,
                zpIdx=padded_index,
                nCpInt=cp_count,
                sumEigValues=float(np.sum(values)),
                corr_half_nZpDmrsSc=half_correlation,
            )
        )

    parameters = struct(
        nEigs=eigen_count,
        nZpDmrsScEigs=padded_eigen_count,
        nIterpEigs=interpolation_eigen_count,
        nPrbSizes=prb_size_count,
        nZpSizes=len(padded_dmrs_sizes),
        hammingFlag=1,
    )
    return struct(
        eigVecCobTable=basis_changes,
        corrTable=correlations,
        zpDmrsScEigenVecTable=padded_eigenvectors,
        rkhsPrms=parameters,
        eigValTable=eigenvalues_table,
        interpCobTable=interpolation_basis,
        zpInterpVecTable=interpolation_vectors,
        prbPrms=prb_parameters,
        zpFftPrms=fft_parameters,
    )
