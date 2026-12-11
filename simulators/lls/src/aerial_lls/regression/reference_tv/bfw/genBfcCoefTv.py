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

"""Write the standalone BFW compatibility TV."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def _complex32(values):
    values = np.asarray(values, dtype=np.complex64)
    packed = np.empty(values.shape, dtype=np.dtype([("re", "<f4"), ("im", "<f4")]))
    packed["re"] = values.real
    packed["im"] = values.imag
    return packed


def genBfcCoefTv(bfc, channel, coefficients, tv_name):
    path = Path("GPU_test_input") / str(tv_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dtype = np.dtype(
        [("nTxLayers", "<u4"), ("nTxBBPorts", "<u4"), ("nCoefs", "<u4")]
    )
    cfg = np.zeros(1, dtype=cfg_dtype)
    cfg[0] = (int(bfc.nLayers), int(bfc.L_gNB), int(bfc.nWeights))
    with h5py.File(path, "w") as handle:
        handle.create_dataset("bfcCfg", data=cfg)
        handle.create_dataset(
            "Lambda",
            data=np.full(
                (int(bfc.nWeights), int(bfc.nLayers)),
                float(bfc["lambda"]),
                dtype=np.float32,
            ),
        )
        handle.create_dataset("H", data=_complex32(channel.transpose(1, 2, 0)))
        handle.create_dataset("Coef", data=_complex32(coefficients.transpose(2, 1, 0)))
    return path


__all__ = ["genBfcCoefTv"]
