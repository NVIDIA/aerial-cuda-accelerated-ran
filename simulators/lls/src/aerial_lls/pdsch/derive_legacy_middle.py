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

"""Translation of ``pxsch/derive_legacy_middle.m``."""

from __future__ import annotations

import numpy as np


def derive_legacy_middle(N0, df, win_size=None, *, return_error=False):
    delay_spread = _delay_spread(win_size)
    channel_energy = 1.0
    dmrs_energy = 2.0
    nfc = 48
    nfc_dmrs = 48

    frequency = float(df) * np.arange(24, 24 + nfc + 1, dtype=np.float64)
    dmrs_frequency = float(df) * (2 * np.arange(nfc_dmrs, dtype=np.float64) + 1)
    f_occ = np.ones(nfc_dmrs, dtype=np.float64)
    f_occ[1::2] = -1

    f1, f2 = np.meshgrid(dmrs_frequency, dmrs_frequency)
    ryy = _sinc_tbf(delay_spread * (f1 - f2))
    ryy = (np.outer(f_occ, f_occ) + np.ones((nfc_dmrs, nfc_dmrs))) * ryy
    ryy = dmrs_energy * channel_energy * ryy
    ryy = ryy + float(N0) * np.eye(nfc_dmrs)

    f1, f2 = np.meshgrid(dmrs_frequency, frequency)
    rxy = _sinc_tbf(delay_spread * (f1 - f2))
    rxy = np.sqrt(dmrs_energy) * channel_energy * rxy

    weights = rxy @ np.linalg.pinv(ryy)
    ree = np.eye(nfc + 1) - weights @ rxy.T
    error = np.abs(np.diag(ree))
    return (weights, error) if return_error else weights


def _delay_spread(win_size):
    if win_size is not None:
        return float(win_size)
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return float(SimCtrl.delaySpread) if SimCtrl.delaySpread > 0 else 2e-6


def _sinc_tbf(values):
    values = np.asarray(values, dtype=np.float64)
    output = np.ones(values.shape, dtype=np.float64)
    nonzero = values != 0
    output[nonzero] = np.sin(np.pi * values[nonzero]) / (np.pi * values[nonzero])
    return output
