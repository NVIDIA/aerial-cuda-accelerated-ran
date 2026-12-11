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

"""Line-by-line translation seed for ``nr_matlab/pxsch/apply_interpolation.m``."""

from __future__ import annotations

from typing import Any


def _derive_pusch_time_interpolation_weights(
    numpy: Any, dmrs_symbols: list[int]
) -> tuple[Any, Any, Any, Any]:
    """Derive one-based DMRS neighbors and linear weights for all slot symbols."""
    dmrs_count = len(dmrs_symbols)
    lower_weights = numpy.zeros(14, dtype=numpy.float64)
    upper_weights = numpy.zeros(14, dtype=numpy.float64)
    lower_dmrs_indices = numpy.zeros(14, dtype=numpy.int64)
    upper_dmrs_indices = numpy.zeros(14, dtype=numpy.int64)
    for symbol in range(1, 15):
        if symbol <= dmrs_symbols[0]:
            lower_dmrs = 1
            upper_dmrs = 2
        elif symbol >= dmrs_symbols[dmrs_count - 1]:
            lower_dmrs = dmrs_count - 1
            upper_dmrs = dmrs_count
        else:
            next_dmrs = next(
                (
                    position + 1
                    for (position, dmrs_symbol) in enumerate(dmrs_symbols)
                    if dmrs_symbol > symbol
                )
            )
            lower_dmrs = next_dmrs - 1
            upper_dmrs = next_dmrs
        symbol_spacing = dmrs_symbols[upper_dmrs - 1] - dmrs_symbols[lower_dmrs - 1]
        lower_weights[symbol - 1] = (
            dmrs_symbols[upper_dmrs - 1] - symbol
        ) / symbol_spacing
        upper_weights[symbol - 1] = (
            symbol - dmrs_symbols[lower_dmrs - 1]
        ) / symbol_spacing
        lower_dmrs_indices[symbol - 1] = lower_dmrs
        upper_dmrs_indices[symbol - 1] = upper_dmrs
    return (lower_weights, upper_weights, lower_dmrs_indices, upper_dmrs_indices)


def _interpolate_pusch_symbol_matrices(
    numpy: Any,
    dmrs_matrices: list[Any],
    data_symbols: list[int],
    dmrs_symbols: list[int],
    lower_weights: Any,
    upper_weights: Any,
    lower_dmrs_indices: Any,
    upper_dmrs_indices: Any,
    algorithm: str,
) -> list[Any]:
    """Interpolate PUSCH channel or equalizer matrices at data symbols."""
    interpolated_matrices = []
    if algorithm == "linInterp":
        for symbol in data_symbols:
            interpolated_matrix = (
                lower_weights[symbol - 1]
                * dmrs_matrices[lower_dmrs_indices[symbol - 1] - 1]
                + upper_weights[symbol - 1]
                * dmrs_matrices[upper_dmrs_indices[symbol - 1] - 1]
            )
            interpolated_matrices.append(interpolated_matrix)
    elif algorithm == "avg":
        average_matrix = numpy.mean(numpy.stack(dmrs_matrices, axis=-1), axis=-1)
        for _symbol_position in range(len(data_symbols)):
            interpolated_matrices.append(average_matrix)
    elif algorithm == "nearest":
        for symbol in data_symbols:
            nearest_dmrs = int(
                numpy.argmin(numpy.abs(numpy.asarray(dmrs_symbols) - symbol))
            )
            interpolated_matrices.append(dmrs_matrices[nearest_dmrs])
    elif algorithm == "avg_linInterp_avg":
        average_matrix = numpy.mean(numpy.stack(dmrs_matrices, axis=-1), axis=-1)
        for symbol in data_symbols:
            if symbol <= dmrs_symbols[0] or symbol >= dmrs_symbols[-1]:
                interpolated_matrices.append(average_matrix)
            else:
                interpolated_matrices.append(
                    lower_weights[symbol - 1]
                    * dmrs_matrices[lower_dmrs_indices[symbol - 1] - 1]
                    + upper_weights[symbol - 1]
                    * dmrs_matrices[upper_dmrs_indices[symbol - 1] - 1]
                )
    else:
        raise ValueError("Undefined TDI alg!")
    return interpolated_matrices


def apply_interpolation(
    H_est: Any,
    symIdx_data: Any,
    symIdx_dmrs: Any,
    numDmrsCdmGrpsNoData: int,
    SimCtrl: Any,
):
    np = _import_numpy()

    symIdx_data = [int(v) for v in np.asarray(symIdx_data).reshape(-1)]
    symIdx_dmrs = [int(v) for v in np.asarray(symIdx_dmrs).reshape(-1)]
    H_est = [np.asarray(h, dtype=np.complex128) for h in H_est]

    if len(symIdx_dmrs) > 1 and symIdx_dmrs[1] - symIdx_dmrs[0] == 1:
        symIdx_dmrs = symIdx_dmrs[::2]

    alpha1, alpha2, dmrsIdx1, dmrsIdx2 = _derive_pusch_time_interpolation_weights(
        np, symIdx_dmrs
    )

    if int(numDmrsCdmGrpsNoData) == 1:
        symIdx_data = list(
            range(
                min(symIdx_data[0], symIdx_dmrs[0]),
                max(symIdx_data[-1], symIdx_dmrs[-1]) + 1,
            )
        )

    tdi1_alg = getattr(getattr(SimCtrl, "alg", None), "tdi1_alg", "linInterp")
    return _interpolate_pusch_symbol_matrices(
        numpy=np,
        dmrs_matrices=H_est,
        data_symbols=symIdx_data,
        dmrs_symbols=symIdx_dmrs,
        lower_weights=alpha1,
        upper_weights=alpha2,
        lower_dmrs_indices=dmrsIdx1,
        upper_dmrs_indices=dmrsIdx2,
        algorithm=tdi1_alg,
    )


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run PUSCH interpolation") from exc
    return np
