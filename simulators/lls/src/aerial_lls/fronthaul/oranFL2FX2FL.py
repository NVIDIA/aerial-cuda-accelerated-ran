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

"""Line-by-line translation seed for ``nr_matlab/fhComp/oranFL2FX2FL.m``."""

from __future__ import annotations

from typing import Any

from aerial_lls.fronthaul.oranFL2FX import oranFL2FX


def oranFL2FX2FL(X_tf: Any, iqWidth: int, beta: float):
    np = _import_numpy()
    X_tf_arr = np.asarray(X_tf, dtype=np.complex128)
    X_tf_fx = oranFL2FX(X_tf_arr, iqWidth, beta)
    return oranFX2FL(
        X_tf_fx=X_tf_fx, iqWidth=iqWidth, beta=beta, X_tf_size=X_tf_arr.shape
    )


def oranFX2FL(X_tf_fx: Any, iqWidth: int, beta: float, X_tf_size: tuple[int, ...]):
    np = _import_numpy()
    X_tf_length = int(np.prod(X_tf_size))
    Xtf6 = np.asarray(X_tf_fx, dtype=np.uint8).reshape(-1, order="F")
    Xtf7 = np.unpackbits(Xtf6, bitorder="big")
    Xtf9 = Xtf7.reshape(2 * X_tf_length, iqWidth)
    Xtf_real = _bits_to_values(Xtf9[0::2, :])
    Xtf_imag = _bits_to_values(Xtf9[1::2, :])

    limit = 2 ** (iqWidth - 1)
    Xtf_real = Xtf_real - 2**iqWidth * (Xtf_real > limit - 1)
    Xtf_imag = Xtf_imag - 2**iqWidth * (Xtf_imag > limit - 1)
    Xtf_real = Xtf_real / beta
    Xtf_imag = Xtf_imag / beta

    X_tf_fl = Xtf_real + 1j * Xtf_imag
    return X_tf_fl.reshape(X_tf_size, order="F")


def _bits_to_values(bits: Any):
    np = _import_numpy()
    bit_arr = np.asarray(bits, dtype=np.uint8)
    weights = (2 ** np.arange(bit_arr.shape[1] - 1, -1, -1)).astype(np.float64)
    return bit_arr @ weights


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native ORAN fixed-point round trip"
        ) from exc
    return np
