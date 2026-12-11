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

"""Line-by-line translation seed for ``nr_matlab/pxsch/derive_equalizer_mmse_irc.m``."""

from __future__ import annotations

from typing import Any


def derive_equalizer_mmse_irc(
    H_est: Any,
    nCov: Any,
    nl: int,
    Nf: int,
    posDmrs: int,
    startPrb: int,
    nPrb: int,
    subslot_processing_option: int,
):
    """Build MMSE-IRC equalization filters and error variance."""

    np = _import_numpy()
    from aerial_lls.runtime.configuration_context import SimCtrl

    fp_flag = (
        int(getattr(SimCtrl, "fp_flag_pusch_equalizer", 0))
        if SimCtrl is not None
        else 0
    )
    if subslot_processing_option not in (0, 1, 2):
        raise ValueError("Undefined subslot processing option")

    biasCorrection = 1
    applyReeLimit = 1
    L_UE = nl
    H_est = np.asarray(H_est, dtype=np.complex128)
    nCov = np.asarray(nCov, dtype=np.complex128)
    L_BS = H_est.shape[0]

    W = np.zeros((L_UE, L_BS, Nf), dtype=np.complex128)
    Ree = np.zeros((L_UE, Nf), dtype=np.complex128)
    Rxx = np.eye(L_UE, dtype=np.complex128)

    if applyReeLimit == 1:
        maxReeInvVal = 10000
        minReeVal = 1 / maxReeInvVal
        minRee = minReeVal * np.ones((L_UE,), dtype=np.float64)

    # MATLAB hard-codes ``imp_sel_flag = 1`` and therefore always takes the
    # Varray branch, including when Varray is configured for FP64.
    W, Ree = irc_Varray(
        H=H_est,
        nCov=nCov,
        Rxx=Rxx,
        posDmrs=posDmrs,
        startPrb=startPrb,
        nPrb=nPrb,
        subslot_processing_option=subslot_processing_option,
        fp_flag=fp_flag,
    )

    if biasCorrection == 1:
        one = _quantize(1.0, fp_flag)
        denominator = _quantize(one - Ree, fp_flag)
        with np.errstate(divide="ignore", invalid="ignore"):
            lambda_values = np.divide(one, denominator)
        lambda_values = np.where(
            np.abs(denominator) == 0,
            np.inf + 0.0j,
            lambda_values,
        )
        lambda_corr = _quantize(lambda_values, fp_flag)
        algorithm = getattr(SimCtrl, "alg", None) if SimCtrl is not None else None
        bias_limit = float(getattr(algorithm, "pusch_equalizer_bias_corr_limit", 10.0))
        quantized_limit = _quantize(bias_limit, fp_flag)
        lambda_corr = _quantize(
            np.where(
                np.abs(lambda_corr) <= quantized_limit, lambda_corr, quantized_limit
            ),
            fp_flag,
        )
        W = _quantize(lambda_corr[:, None, :] * W, fp_flag)
        Ree = _quantize(lambda_corr * Ree, fp_flag)

    if applyReeLimit == 1:
        quantized_floor = _quantize(minRee.reshape(-1, 1), fp_flag)
        Ree = _quantize(
            np.where(np.abs(Ree) >= quantized_floor, Ree, quantized_floor),
            fp_flag,
        )

    return W, Ree


def irc_v1(H_est, nCov, Rxx):
    """Translate the retained MATLAB reference IRC formulation."""

    np = _import_numpy()
    covariance_inverse = np.linalg.pinv(np.asarray(nCov))
    gram = H_est.conj().T @ covariance_inverse @ H_est + np.linalg.inv(Rxx)
    ree_matrix = np.linalg.pinv(gram)
    weights = ree_matrix @ H_est.conj().T @ covariance_inverse
    return weights, np.diag(ree_matrix)


def irc_v2(H, nCov, Rxx, posDmrs, subslot_processing_option):
    """Translate the live scalar FP64 MATLAB IRC implementation."""

    np = _import_numpy()
    covariance = np.asarray(nCov, dtype=np.complex128)
    if subslot_processing_option in (0, 1):
        selected = _real_covariance_diagonal(covariance[:, :, 0, posDmrs - 1])
        whitening = np.linalg.inv(np.linalg.cholesky(selected))
    elif subslot_processing_option == 2:
        whitening = np.zeros(covariance.shape[:2], dtype=np.complex128)
        for dmrs_position in range(posDmrs):
            selected = _real_covariance_diagonal(covariance[:, :, 0, dmrs_position])
            whitening += np.linalg.inv(np.linalg.cholesky(selected))
        whitening /= posDmrs
    elif subslot_processing_option == 3:
        selected = np.mean(covariance[:, :, 0, :posDmrs], axis=2)
        selected = _real_covariance_diagonal(selected)
        whitening = np.linalg.inv(np.linalg.cholesky(selected))
    else:
        raise ValueError("Undefined subslot processing option")

    whitened_channel = whitening @ H
    gram = whitened_channel.conj().T @ whitened_channel + np.linalg.inv(Rxx)
    ree_matrix = np.linalg.pinv(gram)
    weights = ree_matrix @ whitened_channel.conj().T @ whitening
    return weights, np.diag(ree_matrix)


def irc_v3(H, nCov, Rxx):
    """Translate the retained MATLAB covariance-domain IRC formulation."""

    np = _import_numpy()
    gram = H @ Rxx @ H.conj().T + nCov
    weights = H.conj().T @ np.linalg.inv(gram)
    ree_matrix = np.eye(weights.shape[0]) - weights @ H
    return weights, np.diag(ree_matrix)


def irc_Varray(
    H, nCov, Rxx, posDmrs, startPrb, nPrb, subslot_processing_option, fp_flag
):
    """Translate MATLAB's quantized, vectorized IRC branch."""

    np = _import_numpy()
    channel = _quantize(H, fp_flag)
    covariance = _quantize(nCov, fp_flag)
    rxx = _quantize(Rxx, fp_flag)
    prb_indices = np.arange(startPrb - 1, startPrb + nPrb - 1)
    covariance_prbs = np.arange(nPrb) if covariance.shape[2] == nPrb else prb_indices
    re_indices = np.arange((startPrb - 1) * 12, (startPrb + nPrb - 1) * 12)

    first_position = posDmrs - 1 if subslot_processing_option in (0, 1) else 0
    covariance_for_scale = covariance[:, :, covariance_prbs, first_position]
    diagonal = np.stack(
        [np.real(np.diag(covariance_for_scale[:, :, page])) for page in range(nPrb)],
        axis=1,
    )
    scale = _normalization_scale(diagonal)
    scale_inverse = _quantize(1.0 / scale, fp_flag)

    whitening_prbs = np.zeros(
        (covariance.shape[0], covariance.shape[1], nPrb), dtype=np.complex128
    )
    if subslot_processing_option in (0, 1):
        for local_prb, covariance_prb in enumerate(covariance_prbs):
            selected = _quantize(
                covariance[:, :, covariance_prb, posDmrs - 1] * scale,
                fp_flag,
            )
            whitening_prbs[:, :, local_prb] = _quantized_cholesky_inverse(
                selected,
                fp_flag,
            )
    elif subslot_processing_option == 2:
        for local_prb, covariance_prb in enumerate(covariance_prbs):
            accumulated = np.zeros(covariance.shape[:2], dtype=np.complex128)
            for dmrs_position in range(posDmrs):
                selected = _quantize(
                    covariance[:, :, covariance_prb, dmrs_position] * scale,
                    fp_flag,
                )
                accumulated = _quantize(
                    accumulated + _quantized_cholesky_inverse(selected, fp_flag),
                    fp_flag,
                )
            whitening_prbs[:, :, local_prb] = _quantize(
                accumulated / _quantize(posDmrs, fp_flag),
                fp_flag,
            )
    else:
        raise ValueError("Undefined subslot processing option for irc_Varray")

    weights = np.zeros((Rxx.shape[0], H.shape[0], H.shape[2]), dtype=np.complex128)
    ree = np.zeros((Rxx.shape[0], H.shape[2]), dtype=np.complex128)
    rxx_inverse = np.linalg.inv(rxx)
    if int(fp_flag) == 0 and Rxx.shape[0] == 1:
        # For one layer, MATLAB's page-wise 1x1 LDL solve reduces to a real
        # pivot and reciprocal multiply.  Batch all RE pages while retaining
        # the same FP64 quantization boundaries and solve operation ordering.
        whitening = np.repeat(
            np.moveaxis(whitening_prbs, 2, 0),
            12,
            axis=0,
        )
        channel_pages = channel[:, 0, re_indices].T
        whitened_channel = _quantize(
            np.matmul(whitening, channel_pages[..., None])[..., 0],
            fp_flag,
        )
        gram_channel = _quantize(
            np.sum(
                np.conj(whitened_channel) * whitened_channel,
                axis=1,
            ),
            fp_flag,
        )
        gram_prior = _quantize(
            _quantize(rxx_inverse[0, 0], fp_flag) * scale_inverse,
            fp_flag,
        )
        gram = _quantize(gram_channel + gram_prior, fp_flag)
        measurement = _quantize(
            np.matmul(
                np.conj(whitened_channel)[:, None, :],
                whitening,
            )[:, 0, :],
            fp_flag,
        )
        pivot = _quantize(np.real(gram), fp_flag)
        pivot_inverse = _quantize(
            _quantize(1.0, fp_flag) / pivot,
            fp_flag,
        )
        weights[0, :, re_indices] = _quantize(
            measurement * pivot_inverse[:, None],
            fp_flag,
        )
        ree_solution = _quantize(
            _quantize(np.ones_like(pivot), fp_flag) * pivot_inverse,
            fp_flag,
        )
        ree[0, re_indices] = _quantize(
            ree_solution * scale_inverse,
            fp_flag,
        )
        return weights, ree

    for local_re, frequency_index in enumerate(re_indices):
        whitening = whitening_prbs[:, :, local_re // 12]
        whitened_channel = _quantize(
            whitening @ channel[:, :, frequency_index],
            fp_flag,
        )
        gram_channel = _quantize(
            whitened_channel.conj().T @ whitened_channel,
            fp_flag,
        )
        gram_prior = _quantize(
            _quantize(rxx_inverse, fp_flag) * scale_inverse,
            fp_flag,
        )
        gram = _quantize(gram_channel + gram_prior, fp_flag)
        measurement = _quantize(
            whitened_channel.conj().T @ whitening,
            fp_flag,
        )
        right_hand_side = _quantize(
            np.hstack((np.eye(Rxx.shape[0]), measurement)),
            fp_flag,
        )
        solution = _quantized_ldl_solve(gram, right_hand_side, fp_flag)
        ree_matrix = solution[:, : Rxx.shape[0]]
        weights[:, :, frequency_index] = solution[:, Rxx.shape[0] :]
        ree[:, frequency_index] = _quantize(
            np.diag(ree_matrix) * scale_inverse,
            fp_flag,
        )
    return weights, ree


def _quantized_cholesky_inverse(covariance, fp_flag):
    np = _import_numpy()
    matrix = _quantize(covariance, fp_flag)
    size = matrix.shape[0]
    lower = np.zeros_like(matrix, dtype=np.complex128)
    for column in range(size):
        left = lower[column, :column]
        diagonal_sum = _quantize(left @ left.conj().T, fp_flag) if column else 0.0
        diagonal = _quantize(
            np.sqrt(_quantize(matrix[column, column] - diagonal_sum, fp_flag)),
            fp_flag,
        )
        lower[column, column] = diagonal
        reciprocal = _quantize(_quantize(1.0, fp_flag) / diagonal, fp_flag)
        for row in range(column + 1, size):
            product = (
                _quantize(lower[row, :column] @ left.conj().T, fp_flag)
                if column
                else 0.0
            )
            lower[row, column] = _quantize(
                reciprocal * _quantize(matrix[row, column] - product, fp_flag),
                fp_flag,
            )

    inverse = np.zeros_like(lower, dtype=np.complex128)
    identity = np.eye(size, dtype=np.complex128)
    for row in range(size):
        product = (
            _quantize(lower[row, :row] @ inverse[:row, :], fp_flag) if row else 0.0
        )
        inverse[row, :] = _quantize(
            _quantize(identity[row, :] - product, fp_flag)
            * _quantize(_quantize(1.0, fp_flag) / lower[row, row], fp_flag),
            fp_flag,
        )
    return inverse


def _quantized_ldl_solve(gram, right_hand_side, fp_flag):
    """Translate Varray LDL plus forward/backward substitution for one page."""

    np = _import_numpy()
    matrix = _quantize(gram, fp_flag)
    size = matrix.shape[0]
    upper_work = matrix.copy()
    upper = _quantize(np.eye(size, dtype=np.complex128), fp_flag)
    diagonal = _quantize(np.zeros_like(matrix, dtype=np.complex128), fp_flag)

    for index in range(size):
        previous_column = upper_work[:index, index]
        previous_diagonal = np.real(np.diag(upper_work[:index, :index]))
        magnitude = _quantize(
            np.conj(previous_column) * previous_column,
            fp_flag,
        )
        diagonal_products = _quantize(previous_diagonal * np.real(magnitude), fp_flag)
        diagonal_sum = _quantize(np.sum(diagonal_products), fp_flag)
        pivot = _quantize(np.real(matrix[index, index]) - diagonal_sum, fp_flag)
        upper_work[index, index] = pivot
        diagonal[index, index] = pivot
        pivot_inverse = _quantize(_quantize(1.0, fp_flag) / pivot, fp_flag)

        if index + 1 < size:
            scaled_column = _quantize(previous_diagonal * previous_column, fp_flag)
            product = (
                _quantize(
                    np.conj(scaled_column) @ upper_work[:index, index + 1 :],
                    fp_flag,
                )
                if index
                else _quantize(
                    np.zeros(size - index - 1, dtype=np.complex128),
                    fp_flag,
                )
            )
            row = _quantize(
                _quantize(matrix[index, index + 1 :] - product, fp_flag)
                * pivot_inverse,
                fp_flag,
            )
            upper_work[index, index + 1 :] = row
            upper[index, index + 1 :] = row

    lower = _quantize(upper.conj().T, fp_flag)
    diagonal_upper = _quantize(diagonal @ upper, fp_flag)
    intermediate = _quantized_forward_substitution(
        lower,
        right_hand_side,
        fp_flag,
    )
    return _quantized_backward_substitution(
        diagonal_upper,
        intermediate,
        fp_flag,
    )


def _quantized_forward_substitution(lower, right_hand_side, fp_flag):
    np = _import_numpy()
    output = _quantize(np.zeros_like(right_hand_side, dtype=np.complex128), fp_flag)
    for row in range(lower.shape[0]):
        product = (
            _quantize(
                lower[row, :row] @ output[:row, :],
                fp_flag,
            )
            if row
            else _quantize(np.zeros(right_hand_side.shape[1]), fp_flag)
        )
        reciprocal = _quantize(
            _quantize(1.0, fp_flag) / lower[row, row],
            fp_flag,
        )
        output[row, :] = _quantize(
            _quantize(right_hand_side[row, :] - product, fp_flag) * reciprocal,
            fp_flag,
        )
    return output


def _quantized_backward_substitution(upper, right_hand_side, fp_flag):
    np = _import_numpy()
    output = _quantize(np.zeros_like(right_hand_side, dtype=np.complex128), fp_flag)
    for row in range(upper.shape[0] - 1, -1, -1):
        product = (
            _quantize(
                upper[row, row + 1 :] @ output[row + 1 :, :],
                fp_flag,
            )
            if row + 1 < upper.shape[0]
            else _quantize(
                np.zeros(right_hand_side.shape[1]),
                fp_flag,
            )
        )
        reciprocal = _quantize(
            _quantize(1.0, fp_flag) / upper[row, row],
            fp_flag,
        )
        output[row, :] = _quantize(
            _quantize(right_hand_side[row, :] - product, fp_flag) * reciprocal,
            fp_flag,
        )
    return output


def _quantize(values, fp_flag):
    # Varray's FP64 path is only an ndarray dtype normalization.  The IRC
    # equalizer calls this helper millions of times in large performance cases;
    # avoid constructing a Python Varray object for an identity operation.
    if int(fp_flag) == 0:
        np = _import_numpy()
        return np.asarray(
            values,
            dtype=np.complex128 if np.iscomplexobj(values) else np.float64,
        )
    from aerial_lls.common.varray.Varray import Varray

    return Varray(values, int(fp_flag)).getValue()


def _real_covariance_diagonal(covariance):
    """Force the Cholesky covariance diagonal real, matching MATLAB."""

    np = _import_numpy()
    covariance = np.asarray(covariance, dtype=np.complex128)
    diagonal = np.diag(covariance)
    return covariance - np.diag(diagonal) + np.diag(np.real(diagonal))


def _apply_ree_floor(Ree, minRee):
    """Apply MATLAB's positive Ree floor without dropping complex residuals."""

    np = _import_numpy()
    ree = np.asarray(Ree)
    floor = np.asarray(minRee, dtype=np.float64).reshape(-1, 1)
    limited = np.where(np.real(ree) >= floor, ree, floor)
    return np.real(limited) if not np.any(np.imag(limited)) else limited


def _bias_correction_lambda(Ree, limit):
    """Apply MATLAB's finite bias cap when ``Ree`` is exactly one."""

    np = _import_numpy()
    ree = np.asarray(Ree)
    denominator = 1.0 - ree
    correction = np.empty_like(denominator)
    np.divide(1.0, denominator, out=correction, where=denominator != 0)
    correction[denominator == 0] = limit
    return np.minimum(correction, limit)


def _normalization_scale(values):
    np = _import_numpy()
    vals = np.asarray(values).reshape(-1)
    vals = vals[vals != 0]
    if vals.size == 0:
        return 1.0
    exponent_val = np.ceil(np.log2(np.abs(vals)))
    mean_exponent_val = np.mean(exponent_val)
    return float(2 ** (-round(float(mean_exponent_val))))


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PUSCH MMSE-IRC equalization"
        ) from exc
    return np
