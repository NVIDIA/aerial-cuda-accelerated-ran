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

"""Live MATLAB R2026a SRS UE-grid compliance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerial_lls.srs import SrsCaseConfig, SrsCaseResult

from .matlab_session import MatlabComplianceError, shared_matlab_session


@dataclass(frozen=True, slots=True)
class SrsComplianceResult:
    passed: bool
    tolerance: float
    sum_abs_error: float
    max_abs_error: float
    matlab_release: str


def _state(config: SrsCaseConfig, index: int) -> dict[str, object]:
    p = config.pdus[index]
    c = config.carrier
    return {
        "srs": {
            "numAntPorts": p.antenna_ports,
            "numSymbols": p.symbols,
            "numRepetitions": p.repetitions,
            "timeStartPosition": p.start_symbol,
            "configIndex": p.configuration_index,
            "sequenceId": p.sequence_id,
            "bandwidthIndex": p.bandwidth_index,
            "combSize": p.comb_size,
            "combOffset": p.comb_offset,
            "cyclicShift": p.cyclic_shift,
            "frequencyPosition": p.frequency_position,
            "frequencyShift": p.frequency_shift,
            "frequencyHopping": p.frequency_hopping,
            "groupOrSequenceHopping": p.group_or_sequence_hopping,
            "resourceType": p.resource_type,
            "Tsrs": p.periodicity,
            "Toffset": p.offset,
        },
        "carrier": {
            "N_ID_CELL": c.cell_identity,
            "mu": c.numerology,
            "N_grid_size_mu": c.grid_resource_blocks,
            "N_grid_start_mu": 0,
            "SFN_start": c.sfn_start,
            "slotIdx": config.slot_index,
        },
    }


def check_srs(
    config: SrsCaseConfig, result: SrsCaseResult, *, tolerance: float = 1e-4
) -> SrsComplianceResult:
    total = maximum = 0.0
    for index, tx in enumerate(result.transmitters):
        reference = np.asarray(shared_matlab_session().run_srs(_state(config, index)))
        candidate = tx.grid[:, :, : tx.pdu.antenna_ports].detach().cpu().numpy()
        if reference.ndim == 2:
            reference = reference[:, :, None]
        if candidate.shape != reference.shape:
            raise MatlabComplianceError(
                f"SRS waveform shape mismatch for UE {index}: {candidate.shape} != {reference.shape}"
            )
        error = np.abs(candidate - reference)
        total += float(np.sum(error))
        maximum = max(maximum, float(np.max(error, initial=0)))
    return SrsComplianceResult(
        passed=total < tolerance,
        tolerance=float(tolerance),
        sum_abs_error=total,
        max_abs_error=maximum,
        matlab_release="2026a",
    )


__all__ = ["SrsComplianceResult", "check_srs"]
