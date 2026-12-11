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

"""Reference BFW calculation for standalone compatibility TVs."""

from __future__ import annotations

import numpy as np

from .lu_solve2 import lu_solve2


def compute_rZF_BFW(channel, bfc):
    n_weights, n_layers, n_gnb = channel.shape
    weights = np.zeros((n_gnb, n_layers, n_weights), dtype=np.complex128)
    weights_gpu = np.zeros_like(weights)
    probes = {
        "A0": np.zeros(
            (n_layers, 2 * n_layers + n_gnb, n_weights), dtype=np.complex128
        ),
        "A1": np.zeros(
            (n_layers, 2 * n_layers + n_gnb, n_weights), dtype=np.complex128
        ),
        "Dinv": np.zeros((n_layers, n_weights), dtype=np.complex128),
        "Linv": np.zeros((n_layers, n_layers, n_weights), dtype=np.complex128),
        "frobNorm": np.zeros(n_weights, dtype=np.float64),
    }
    for index in range(n_weights):
        hf = channel[index, :, :].reshape((n_layers, n_gnb), order="F")
        gram = hf @ hf.conj().T + float(bfc["lambda"]) * np.eye(n_layers)
        wf = hf.conj().T @ np.linalg.inv(gram)
        weights[:, :, index] = wf / np.linalg.norm(wf, "fro")

        _, diagonal, linv, a0, a1 = lu_solve2(gram, hf)
        mf = a1[:, 2 * n_layers :]
        wf_gpu = mf.conj().T @ np.linalg.inv(diagonal) @ linv
        norm = np.linalg.norm(wf_gpu, "fro")
        weights_gpu[:, :, index] = wf_gpu / norm
        probes["A0"][:, :, index] = a0
        probes["A1"][:, :, index] = a1
        probes["Dinv"][:, index] = np.diag(np.linalg.inv(diagonal))
        probes["Linv"][:, :, index] = linv
        probes["frobNorm"][index] = norm
    return weights, weights_gpu, probes


__all__ = ["compute_rZF_BFW"]
