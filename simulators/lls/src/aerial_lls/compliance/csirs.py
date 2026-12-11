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

"""Live MATLAB R2026a CSI-RS waveform compliance."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from aerial_lls.compliance.matlab_session import (
    MatlabComplianceError,
    shared_matlab_session,
)
from aerial_lls.compliance.pusch import WaveformComplianceResult
from aerial_lls.csirs import CsirsCaseResult

TOLERANCE = 1e-4


def _plain(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _plain(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _state(result: CsirsCaseResult) -> dict[str, object]:
    simulation = result.simulator_result
    system = simulation.SysPar
    config = simulation.gNB.Phy.Config
    return {
        "csirs": _plain(config.csirs),
        "carrier": _plain(config.carrier),
        "table": {},
        "SimCtrl": {
            "genTV": {
                "forceSlotIdxFlag": _plain(system.SimCtrl.genTV.forceSlotIdxFlag),
                "slotIdx": _plain(system.SimCtrl.genTV.slotIdx),
            }
        },
    }


def check_csirs(
    result: CsirsCaseResult,
    *,
    tolerance: float = TOLERANCE,
) -> WaveformComplianceResult:
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    reference = shared_matlab_session().run_csirs(_state(result))
    candidate = result.resource_grid.detach().cpu().numpy()
    if candidate.ndim == 3 and candidate.shape[2] == 1 and reference.ndim == 2:
        candidate = candidate[:, :, 0]
    if candidate.shape != reference.shape:
        raise MatlabComplianceError(
            f"CSI-RS waveform shape mismatch: aerial_lls {candidate.shape}, "
            f"5G Toolbox {reference.shape}"
        )
    magnitude = np.abs(candidate - reference)
    total = float(np.sum(magnitude))
    maximum = float(np.max(magnitude, initial=0.0))
    rms = float(np.sqrt(np.mean(magnitude**2))) if magnitude.size else 0.0
    reference_rms = (
        float(np.sqrt(np.mean(np.abs(reference) ** 2))) if reference.size else 0.0
    )
    relative = rms / reference_rms if reference_rms else float(bool(rms))
    return WaveformComplianceResult(
        passed=total < tolerance,
        tolerance=float(tolerance),
        sum_abs_error=total,
        max_abs_error=maximum,
        rms_abs_error=rms,
        relative_rms_error=relative,
        shape=tuple(map(int, candidate.shape)),
        matlab_release="2026a",
    )


__all__ = ["check_csirs"]
