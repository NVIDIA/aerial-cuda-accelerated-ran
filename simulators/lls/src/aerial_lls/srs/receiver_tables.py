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

"""Deterministic LLS/cuPHY SRS receiver and artifact tables."""

from __future__ import annotations

import base64
import json
import math
from functools import lru_cache
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from aerial_lls.common.antenna_arrays import canonical_bs_panel
from aerial_lls.fronthaul.compression import fp16nv
from aerial_lls.fronthaul.fp16 import fp16nv as matlab_fp16nv
from aerial_lls.package_data import resource_path
from aerial_lls.srs.tables import SRS_BANDWIDTH_TABLE


def _sinc(values: NDArray[np.generic]) -> NDArray[np.float64]:
    source = np.asarray(values, dtype=np.float64)
    output = np.ones_like(source)
    nonzero = source != 0
    output[nonzero] = np.sin(np.pi * source[nonzero]) / (np.pi * source[nonzero])
    return output


def _build_srs_filter(
    comb_size: int,
    cyclic_shift_count: int,
    delay_width: float,
    shift: float,
) -> tuple[NDArray[np.generic], float]:
    """Build SRS filters with the required FP16 conversion boundary."""

    subcarrier_count = 4 * 12 // comb_size
    frequency = (np.arange(subcarrier_count, dtype=np.float64) * comb_size * 30e3)[
        :, None
    ]
    center = np.exp(2j * np.pi * delay_width * shift * frequency[:, 0])
    spacing = subcarrier_count // cyclic_shift_count
    shifts = np.zeros((subcarrier_count, cyclic_shift_count), dtype=np.complex128)
    for index in range(cyclic_shift_count):
        shifts[index * spacing, index] = 1
    shifts = np.fft.fft(shifts, n=subcarrier_count, axis=0)
    kernel = (
        np.diag(np.conj(center))
        @ _sinc((frequency - frequency.T) * delay_width)
        @ np.diag(center)
    )
    covariance = np.zeros_like(kernel)
    for index in range(cyclic_shift_count):
        sequence = shifts[:, index]
        covariance += np.outer(sequence, np.conj(sequence)) * kernel
    covariance += 1e-2 * np.eye(subcarrier_count)
    weights = kernel @ np.linalg.pinv(covariance)
    weights = fp16nv(weights.real) + 1j * fp16nv(weights.imag)
    residual = -np.eye(subcarrier_count, dtype=np.complex128)
    for index in range(cyclic_shift_count):
        sequence = shifts[:, index]
        residual += np.diag(sequence) @ weights @ np.diag(np.conj(sequence))
    noise = residual @ np.conj(residual.T)
    return weights.reshape((subcarrier_count, subcarrier_count), order="F"), float(
        1 / np.mean(np.diag(noise)).real
    )


def _load_rkhs_tables() -> SimpleNamespace:
    encoded = resource_path("srs_rkhs_r2024a.b64").read_text(encoding="ascii")
    with np.load(BytesIO(base64.b64decode(encoded))) as data:
        eigenvectors = tuple(np.asarray(data[f"eigenVec_{i}"]) for i in range(3))
        eigenvalues = tuple(np.asarray(data[f"eigVal_{i}"]) for i in range(3))
        correlations = tuple(np.asarray(data[f"corr_{i}"]) for i in range(3))
        twiddles = tuple(np.asarray(data[f"twiddle_{i}"]) for i in range(3))
        permutations = tuple(np.asarray(data[f"perm_{i}"]) for i in range(3))
        correlations_fp16 = tuple(np.asarray(data[f"corr_fp16_{i}"]) for i in range(3))
        twiddles_fp16 = tuple(np.asarray(data[f"twiddle_fp16_{i}"]) for i in range(3))
    sizes = (4, 8, 816)
    return SimpleNamespace(
        rkhsPrms=SimpleNamespace(nEigs=3, nGridSizes=3),
        gridPrms=tuple(
            SimpleNamespace(
                nEig=3,
                gridSize=size,
                zpGridSize=2 ** math.ceil(math.log2(size)),
            )
            for size in sizes
        ),
        eigenVecTable=eigenvectors,
        eigValTable=eigenvalues,
        corrTable=correlations,
        secondStageTwiddleFactorsTable=twiddles,
        secondStageFourierPermTable=permutations,
        corrTableFp16=correlations_fp16,
        secondStageTwiddleFactorsTableFp16=twiddles_fp16,
    )


@lru_cache(maxsize=7)
def derive_srs_rkhs_array_tables(receive_antennas: int) -> SimpleNamespace:
    """Return spatial bases for the physical dual-polarized receive array.

    Four ports use one vertical and two horizontal elements per polarization.
    Each basis diagonalizes the same sinc kernel as the authored MATLAB
    tables, retaining up to three eigenvectors. The 64-port tables retain
    their frozen MATLAB basis, and both geometries share its frequency basis.
    """
    authored = _load_rkhs_tables()
    if receive_antennas == 64:
        return authored
    dimensions = canonical_bs_panel(receive_antennas)
    vectors, values, correlations = [], [], []
    for size in dimensions:
        grid = np.arange(size, dtype=np.float64)
        kernel = _sinc((grid[:, None] - grid[None, :]) / size)
        eigenvalues, eigenvectors = np.linalg.eigh(kernel)
        order = np.argsort(eigenvalues)[::-1][:3]
        basis = eigenvectors[:, order]
        # Symmetric kernels have tied magnitudes at mirrored coordinates. Use
        # the first significant entry so roundoff cannot choose the other end.
        significant = np.abs(basis) > 1e-9 * np.abs(basis).max(axis=0, keepdims=True)
        pivots = np.argmax(significant, axis=0)
        basis *= np.sign(basis[pivots, np.arange(basis.shape[1])])[None, :]
        products = basis.conj()[:, :, None] * basis[:, None, :]
        correlation = np.fft.ifft(products, axis=0) * size
        vectors.append(basis)
        values.append(eigenvalues[order])
        correlations.append(correlation.transpose(1, 2, 0))
    return SimpleNamespace(
        eigenVecTable=(*vectors, authored.eigenVecTable[2]),
        eigValTable=(*values, authored.eigValTable[2]),
        corrTable=(*correlations, authored.corrTable[2]),
    )


def project_srs_corr_for_artifact(
    tables: SimpleNamespace, index: int, algorithm: int = 2
) -> NDArray[np.generic]:
    """Project the live RKHS correlation table as MATLAB does when writing TVs."""
    return np.asarray(
        matlab_fp16nv(
            np.asarray(tables.corrTable[index], dtype=np.complex128), algorithm
        ),
        dtype=np.complex64,
    )


@lru_cache(maxsize=1)
def derive_srs_receiver_tables() -> SimpleNamespace:
    """Build the immutable table object consumed by exact SRS RX/TV code."""

    raw = json.loads(
        resource_path("srs_receiver_tables.json").read_text(encoding="utf-8")
    )
    table = SimpleNamespace(
        srs_BW_table=np.asarray(SRS_BANDWIDTH_TABLE, dtype=np.int64),
        srsLowPaprTable0=np.asarray(raw["srsLowPaprTable0"]),
        srsLowPaprTable1=np.asarray(raw["srsLowPaprTable1"]),
        srsPrimes=np.asarray(raw["srsPrimes"]),
        srsFocc=(np.asarray(raw["srsFocc_re"]) + 1j * np.asarray(raw["srsFocc_im"])),
        srsFocc_comb2=np.conj(np.fft.fft(np.eye(8), axis=0)),
        srsFocc_comb4=np.conj(np.fft.fft(np.eye(12), axis=0)),
        srs_rkhs_tables=_load_rkhs_tables(),
    )
    wide = (
        (2, 1, 2e-6),
        (2, 2, 2e-6),
        (2, 4, 2e-6),
        (2, 8, 1.5e-6),
        (4, 1, 2e-6),
        (4, 2, 2e-6),
        (4, 4, 1.5e-6),
        (4, 6, 0.2e-6),
        (4, 12, 0.01e-6),
    )
    for comb, ports, spread in wide:
        weights, _ = _build_srs_filter(
            comb_size=comb, cyclic_shift_count=ports, delay_width=spread, shift=0.4
        )
        setattr(table, f"W_comb{comb}_nPorts{ports}_wide", weights)
    narrow = (
        (2, 1, 1e-6),
        (2, 2, 1e-6),
        (2, 4, 1e-6),
        (2, 8, 0.25e-6),
        (4, 1, 1e-6),
        (4, 2, 1e-6),
        (4, 4, 0.25e-6),
        (4, 6, 0.01e-6),
        (4, 12, 0.01e-6),
    )
    for comb, ports, spread in narrow:
        weights, debias = _build_srs_filter(
            comb_size=comb, cyclic_shift_count=ports, delay_width=spread, shift=0
        )
        suffix = f"comb{comb}_nPorts{ports}"
        setattr(table, f"W_{suffix}_narrow", weights)
        setattr(table, f"noisEstDebias_{suffix}", debias)
    return table


__all__ = ["derive_srs_receiver_tables"]
