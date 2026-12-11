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

"""Complete translation of ``pxsch/derive_legacy_lower.m``."""

from __future__ import annotations

import importlib

import numpy as np


def derive_legacy_lower(N0, df, win_size=None, *, return_error=False):
    """Derive the legacy lower channel-estimation interpolation filter.

    MATLAB callers in this model request only ``W_lower``.  ``return_error``
    exposes the source function's optional second output, ``Ree_lower``,
    without changing that existing single-output call contract.
    """
    if win_size is None:
        delaySpread = 2e-6
        sim_ctrl = importlib.import_module(
            "aerial_lls.runtime.configuration_context"
        ).SimCtrl
        if sim_ctrl is not None and getattr(sim_ctrl, "delaySpread", 0) > 0:
            delaySpread = sim_ctrl.delaySpread
    else:
        delaySpread = win_size

    channelEnergy = 1
    dmrsEnergy = 2

    Nfc = 4 * 12
    Nfc_dmrs = 8 * 6

    f = float(df) * np.arange(Nfc + 1, dtype=np.float64)
    f_dmrs = float(df) * (2 * np.arange(Nfc_dmrs, dtype=np.float64) + 1)

    fOCC = np.ones((Nfc_dmrs, 1), dtype=np.float64)
    fOCC[1::2, 0] = -1

    F1, F2 = np.meshgrid(f_dmrs, f_dmrs)
    RYY = _sinc_tbf(float(delaySpread) * (F1 - F2))
    RYY = (fOCC @ fOCC.T + np.ones(Nfc_dmrs)) * RYY
    RYY = dmrsEnergy * channelEnergy * RYY
    RYY = RYY + float(N0) * np.eye(Nfc_dmrs)

    F1, F2 = np.meshgrid(f_dmrs, f)
    RXY = _sinc_tbf(float(delaySpread) * (F1 - F2))
    RXY = np.sqrt(dmrsEnergy) * channelEnergy * RXY

    W_lower = RXY @ np.linalg.pinv(RYY)

    Ree_lower = np.eye(Nfc + 1) - W_lower @ RXY.T
    Ree_lower = np.abs(np.diag(Ree_lower))

    if return_error:
        return W_lower, Ree_lower
    return W_lower


def _sinc_tbf(values):
    """Toolbox-free normalized sinc used by the MATLAB source."""
    values = np.asarray(values, dtype=np.float64)
    output = np.ones(values.shape, dtype=np.float64)
    nonzero = values != 0
    output[nonzero] = np.sin(np.pi * values[nonzero]) / (np.pi * values[nonzero])
    return output
