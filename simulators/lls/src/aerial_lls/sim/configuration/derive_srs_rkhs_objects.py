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

"""Complete translation of ``config/derive_srs_rkhs_objects.m``."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.srs.receiver_tables import _load_rkhs_tables


@lru_cache(maxsize=1)
def derive_srs_rkhs_objects():
    """Load the deterministic R2024a ``eigs`` result used by cuPHY TVs.

    Recomputing the symmetric eigenspaces with NumPy is mathematically
    equivalent but does not preserve MATLAB's basis signs/order, which are
    observable in the serialized SRS coefficient tables.
    """
    grid_sizes = [4, 8, 816]
    eigen_counts = [3, 3, 3]
    zero_padded_sizes = [2 ** math.ceil(math.log2(size)) for size in grid_sizes]
    source = _load_rkhs_tables()
    eigenvectors = list(source.eigenVecTable)
    eigenvalues = list(source.eigValTable)
    correlations = list(source.corrTable)
    twiddle_tables = list(source.secondStageTwiddleFactorsTable)
    permutation_tables = list(source.secondStageFourierPermTable)
    correlations_fp16 = list(source.corrTableFp16)
    twiddle_tables_fp16 = list(source.secondStageTwiddleFactorsTableFp16)

    parameters = struct(
        nEigs=eigen_counts[-1],
        nGridSizes=len(grid_sizes),
        gridSizes=grid_sizes,
        nEigsPerGridSize=eigen_counts,
    )
    grid_parameters = [
        struct(nEig=count, gridSize=size, zpGridSize=padded)
        for size, count, padded in zip(
            grid_sizes, eigen_counts, zero_padded_sizes, strict=True
        )
    ]
    return struct(
        rkhsPrms=parameters,
        eigenVecTable=eigenvectors,
        eigValTable=eigenvalues,
        corrTable=correlations,
        gridPrms=grid_parameters,
        secondStageTwiddleFactorsTable=twiddle_tables,
        secondStageFourierPermTable=permutation_tables,
        corrTableFp16=correlations_fp16,
        secondStageTwiddleFactorsTableFp16=twiddle_tables_fp16,
    )


def _largest_eigenpairs(matrix: np.ndarray, count: int):
    values, vectors = np.linalg.eigh(matrix)
    indices = np.argsort(values)[-count:][::-1]
    return vectors[:, indices], values[indices]


def _sinc_tbf(values):
    values = np.asarray(values, dtype=float)
    output = np.ones_like(values)
    nonzero = values != 0
    output[nonzero] = np.sin(np.pi * values[nonzero]) / (np.pi * values[nonzero])
    return output


def _bit_reverse_order(size: int):
    if size <= 1:
        return np.arange(size, dtype=int)
    width = math.ceil(math.log2(size))
    return np.asarray(
        [int(f"{value:0{width}b}"[::-1], 2) for value in range(size)],
        dtype=int,
    )
