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

"""Shared exact cuPHY-style fixed-point PxSCH soft demapping."""

from __future__ import annotations

import numpy as np

from aerial_lls.common.varray.Varray import Varray


def cuPhySimplifiedSoftDemapper_Varray(
    in_values,
    QAM_bits,
    QAM_noise_var,
    fp_flag,
    fp_flag_out_llr,
):
    fp_flag = int(fp_flag)
    fp_flag_out_llr = int(fp_flag_out_llr)
    in_values = np.asarray(in_values, dtype=np.complex128).reshape(-1)
    QAM_noise_var = np.asarray(QAM_noise_var, dtype=np.float64).reshape(-1)
    PAM_noise_var = Varray(QAM_noise_var, fp_flag) / Varray(2, fp_flag)
    num_symbols = in_values.size

    in_phase = Varray(np.real(in_values).reshape(1, num_symbols), fp_flag)
    quadrature = Varray(np.imag(in_values).reshape(1, num_symbols), fp_flag)
    LLR_mat = Varray(np.zeros((int(QAM_bits), num_symbols)), fp_flag)

    if QAM_bits == 8:
        A = Varray(1 / np.sqrt(170), fp_flag)
        LLR_mat[0, :] = in_phase
        LLR_mat[2, :] = -abs(in_phase) + Varray(8, fp_flag) * A
        LLR_mat[4, :] = (
            -abs(abs(in_phase) - Varray(8, fp_flag) * A) + Varray(4, fp_flag) * A
        )
        LLR_mat[6, :] = (
            -abs(abs(abs(in_phase) - Varray(8, fp_flag) * A) - Varray(4, fp_flag) * A)
            + Varray(2, fp_flag) * A
        )
        LLR_mat[1, :] = quadrature
        LLR_mat[3, :] = -abs(quadrature) + Varray(8, fp_flag) * A
        LLR_mat[5, :] = (
            -abs(abs(quadrature) - Varray(8, fp_flag) * A) + Varray(4, fp_flag) * A
        )
        LLR_mat[7, :] = (
            -abs(abs(abs(quadrature) - Varray(8, fp_flag) * A) - Varray(4, fp_flag) * A)
            + Varray(2, fp_flag) * A
        )
        LLR_mat = LLR_mat * Varray(2, fp_flag) * A
    elif QAM_bits == 6:
        A = Varray(1 / np.sqrt(42), fp_flag)
        LLR_mat[0, :] = in_phase
        LLR_mat[2, :] = -abs(in_phase) + Varray(4, fp_flag) * A
        LLR_mat[4, :] = (
            -abs(abs(in_phase) - Varray(4, fp_flag) * A) + Varray(2, fp_flag) * A
        )
        LLR_mat[1, :] = quadrature
        LLR_mat[3, :] = -abs(quadrature) + Varray(4, fp_flag) * A
        LLR_mat[5, :] = (
            -abs(abs(quadrature) - Varray(4, fp_flag) * A) + Varray(2, fp_flag) * A
        )
        LLR_mat = LLR_mat * Varray(2, fp_flag) * A
    elif QAM_bits == 4:
        A = Varray(1 / np.sqrt(10), fp_flag)
        LLR_mat[0, :] = in_phase
        LLR_mat[2, :] = -abs(in_phase) + Varray(2, fp_flag) * A
        LLR_mat[1, :] = quadrature
        LLR_mat[3, :] = -abs(quadrature) + Varray(2, fp_flag) * A
        LLR_mat = LLR_mat * Varray(2, fp_flag) * A
    elif QAM_bits == 2:
        A = Varray(1 / np.sqrt(2), fp_flag)
        LLR_mat[0, :] = in_phase
        LLR_mat[1, :] = quadrature
        LLR_mat = LLR_mat * Varray(2, fp_flag) * A
    elif QAM_bits == 1:
        A = Varray(1, fp_flag)
        LLR_mat[0, :] = in_phase
        LLR_mat = LLR_mat * Varray(2, fp_flag) * A
    else:
        raise ValueError("Unknown QAM type")

    noise_var_inv = Varray(
        np.tile(
            (Varray(1, fp_flag) / PAM_noise_var).getValue().reshape(1, -1),
            (int(QAM_bits), 1),
        ),
        fp_flag,
    )
    out = Varray(
        noise_var_inv.getValue().reshape(-1, 1, order="F"),
        fp_flag,
    ) * Varray(
        LLR_mat.getValue().reshape(-1, 1, order="F"),
        fp_flag,
    )
    return Varray(out.getValue(), fp_flag_out_llr).getValue()


__all__ = ["cuPhySimplifiedSoftDemapper_Varray"]
