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

"""Build the standalone SRS channel-estimation filter."""

import numpy as np

from .sinc_tbf import sinc_tbf


def compute_srs_ChEst_filter(combOffset, srsChEst):
    n_prb = int(srsChEst.nPrbPerThreadBlock)
    delay = float(srsChEst.delaySpread)
    noise = float(srsChEst.N0)
    spacing = float(srsChEst.df)
    f_in = spacing * np.arange(0, 12 * n_prb, 4, dtype=np.float64)
    f_out = spacing * (
        np.arange(12, 12 * n_prb, 24, dtype=np.float64) - int(combOffset)
    )
    cs = np.arange(4, dtype=np.float64) * 12 / 4
    alpha = 2 * np.pi * cs / 12
    indices = np.arange(f_in.size, dtype=np.float64)
    cs_sequence = np.exp(1j * indices[:, None] * alpha[None, :])
    f1, f2 = np.meshgrid(f_in, f_in)
    ryy = sinc_tbf(delay * (f1 - f2))
    ryy = (cs_sequence @ cs_sequence.conj().T) * ryy + noise * np.eye(f_in.size)
    f1, f2 = np.meshgrid(f_in, f_out)
    rxy = sinc_tbf(delay * (f1 - f2))
    return rxy @ np.linalg.pinv(ryy)


__all__ = ["compute_srs_ChEst_filter"]
