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

"""Live MATLAB R2026a PRACH waveform compliance."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from aerial_lls.prach import PrachCaseConfig, PrachCaseResult, derive_prach_config

from .matlab_session import MatlabComplianceError, shared_matlab_session

TOLERANCE = 1e-4


@dataclass(frozen=True, slots=True)
class PrachComplianceResult:
    passed: bool
    tolerance: float
    sum_abs_error: float
    max_abs_error: float
    rms_abs_error: float
    relative_rms_error: float
    shape: tuple[int, ...]
    matlab_release: str


def _oracle_state(config: PrachCaseConfig) -> dict[str, object]:
    occasion = config.occasions[0]
    derived = derive_prach_config(occasion, config.carrier)
    slots_per_subframe = 2**config.carrier.numerology
    carrier_slot = int(derived.subframe_numbers[0]) * slots_per_subframe
    active_slot = 0
    if (
        derived.l_ra == 139
        and config.carrier.numerology == 1
        and derived.slots_per_subframe == 1
    ):
        active_slot = 1
        carrier_slot += 1
    if derived.preamble_format == "1":
        carrier_slot += 1 if config.carrier.numerology == 1 else 2
    prach_slot = (
        int(derived.subframe_numbers[0])
        if derived.preamble_format == "0"
        else carrier_slot
    )
    return {
        "prach": {
            "configurationIndex": occasion.configuration_index,
            "restrictedSet": occasion.restricted_set,
            "rootSequenceIndex": occasion.root_sequence_index,
            "zeroCorrelationZone": occasion.zero_correlation_zone,
            "prmbIdx": occasion.preamble_index,
            "oracleFrame": derived.sfn_y,
            "oracleCarrierSlot": carrier_slot,
            "oraclePrachSlot": prach_slot,
            "oracleActivePrachSlot": active_slot,
            "oracleDeltaFraHz": derived.delta_f_ra_hz,
        },
        "carrier": {
            "FR": 1 if config.carrier.carrier_frequency_ghz <= 6 else 2,
            "duplex": config.carrier.duplex,
            "mu": config.carrier.numerology,
        },
        "prachTable": {},
    }


def check_prach(
    config: PrachCaseConfig,
    result: PrachCaseResult,
    *,
    tolerance: float = TOLERANCE,
) -> PrachComplianceResult:
    """Compare UE0's GPU TX sequence with the independent Toolbox oracle."""

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    reference, _slot, lra = shared_matlab_session().run_prach(_oracle_state(config))
    transmitter = next(
        (
            value
            for value in result.transmitters
            if value.ue_index == 0 and value.occasion_index == 0
        ),
        None,
    )
    if transmitter is None:
        raise MatlabComplianceError("PRACH result has no UE0 transmitter")
    candidate = (
        transmitter.frequency_grid[:lra, 0].detach().cpu().numpy() * math.sqrt(lra)
    ).reshape(-1)
    reference = np.asarray(reference).reshape(-1, order="F")[:lra]
    if candidate.shape != reference.shape:
        raise MatlabComplianceError(
            "PRACH waveform shape mismatch: "
            f"aerial_lls {candidate.shape}, 5G Toolbox {reference.shape}"
        )
    magnitude = np.abs(candidate - reference)
    sum_abs_error = float(np.sum(magnitude))
    max_abs_error = float(np.max(magnitude, initial=0.0))
    rms_abs_error = float(np.sqrt(np.mean(magnitude**2))) if magnitude.size else 0.0
    reference_rms = (
        float(np.sqrt(np.mean(np.abs(reference) ** 2))) if reference.size else 0.0
    )
    relative_rms_error = (
        rms_abs_error / reference_rms
        if reference_rms
        else (0.0 if rms_abs_error == 0.0 else float("inf"))
    )
    return PrachComplianceResult(
        passed=sum_abs_error < tolerance,
        tolerance=float(tolerance),
        sum_abs_error=sum_abs_error,
        max_abs_error=max_abs_error,
        rms_abs_error=rms_abs_error,
        relative_rms_error=relative_rms_error,
        shape=tuple(int(value) for value in candidate.shape),
        matlab_release="2026a",
    )


__all__ = ["PrachComplianceResult", "check_prach"]
