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

"""Line-by-line translation seed for ``nr_matlab/pxsch/derive_equalizer.m``."""

from __future__ import annotations

from typing import Any

from aerial_lls.pusch.derive_equalizer_mmse_irc import (
    _apply_ree_floor,
    _bias_correction_lambda,
)


def derive_equalizer(
    H_est: Any,
    N0_ref: Any,
    nl: int,
    Nf: int,
    posDmrs: int,
    subslot_processing_option: int,
):
    """Build non-IRC MMSE equalization filters and error variance."""

    np = _import_numpy()
    del subslot_processing_option

    biasCorrection = 1
    applyReeLimit = 1
    L_UE = nl
    H_est = np.asarray(H_est, dtype=np.complex128)
    N0_ref = np.asarray(N0_ref, dtype=np.float64)
    L_BS = H_est.shape[0]

    N0_ref_tmp = N0_ref[posDmrs - 1, 0]
    N0 = N0_ref_tmp * np.ones((Nf,), dtype=np.float64)
    W = np.zeros((L_UE, L_BS, Nf), dtype=np.complex128)
    Ree = np.zeros((L_UE, Nf), dtype=np.complex128)

    if applyReeLimit == 1:
        maxReeInvVal = 10000
        minReeVal = 1 / maxReeInvVal
        minRee = minReeVal * np.ones((L_UE,), dtype=np.float64)

    for f in range(Nf):
        G_f = H_est[:, :, f].conj().T @ H_est[:, :, f] / N0[f] + np.eye(L_UE)
        Ree_f = np.linalg.pinv(G_f)
        W[:, :, f] = Ree_f @ H_est[:, :, f].conj().T / N0[f]
        Ree[:, f] = np.diag(Ree_f)

        if biasCorrection == 1:
            lambda_corr = _bias_correction_lambda(Ree[:, f], 10.0)
            W[:, :, f] = np.diag(lambda_corr) @ W[:, :, f]
            Ree[:, f] = lambda_corr * Ree[:, f]

        if applyReeLimit == 1:
            Ree[:, f : f + 1] = _apply_ree_floor(Ree[:, f : f + 1], minRee)

    if not np.any(np.imag(Ree)):
        Ree = np.real(Ree)

    return W, Ree


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PUSCH MMSE equalization"
        ) from exc
    return np
