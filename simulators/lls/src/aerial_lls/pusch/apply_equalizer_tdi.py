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

"""Line-by-line translation seed for ``nr_matlab/pxsch/apply_equalizer_tdi.m``."""

from __future__ import annotations

from typing import Any


def apply_equalizer_tdi(
    Y: Any,
    W: Any,
    symIdx_data: Any,
    symIdx_dmrs: Any,
    nl: int,
    Nf: int,
    cfo_est_symbols_layers: Any,
    to_est: Any,
    enableCfoCorrection: int,
    enableToCorrection: int,
    TdiMode: int,
    numDmrsCdmGrpsNoData: int,
):
    """Apply equalizer filters to received PUSCH symbols."""

    np = _import_numpy()
    L_UE = nl
    Y = np.asarray(Y, dtype=np.complex128)
    symIdx_data = list(symIdx_data)
    symIdx_dmrs = list(symIdx_dmrs)
    cfo_est_symbols_layers = np.asarray(cfo_est_symbols_layers, dtype=np.float64)
    to_est = np.asarray(to_est, dtype=np.float64)

    if numDmrsCdmGrpsNoData == 1:
        first = min(symIdx_data[0], symIdx_dmrs[0])
        last = max(symIdx_data[-1], symIdx_dmrs[-1])
        symIdx_data = list(range(first, last + 1))
    nSym_data = len(symIdx_data)

    Y = np.transpose(Y, (2, 1, 0))
    X_est = np.zeros((L_UE, nSym_data, Nf), dtype=np.complex128)
    for t in range(nSym_data):
        idxSym = symIdx_data[t] - 1
        if TdiMode > 0:
            W_t = np.asarray(W[t], dtype=np.complex128)
        else:
            W_t = np.asarray(W, dtype=np.complex128)
        for f in range(Nf):
            X_est[:, t, f] = W_t[:, :, f] @ Y[:, idxSym, f]

        if enableCfoCorrection:
            cfo_est_rot_this_sym = np.exp(
                -1j
                * 2
                * np.pi
                * cfo_est_symbols_layers[idxSym, :]
                * (idxSym + 1 - symIdx_dmrs[0])
            )
            X_est[:, t, :] = X_est[:, t, :] * cfo_est_rot_this_sym.reshape(-1, 1)

        if enableToCorrection:
            tmp_to_est_rot = np.exp(
                -1j
                * 2
                * np.pi
                * to_est[0, :].reshape(-1, 1)
                * np.arange(-Nf / 2 + 1, Nf / 2 + 1, dtype=np.float64).reshape(1, -1)
            )
            X_est[:, t, :] = X_est[:, t, :] * tmp_to_est_rot
    return np.transpose(X_est, (2, 1, 0))


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PUSCH equalizer application"
        ) from exc
    return np
