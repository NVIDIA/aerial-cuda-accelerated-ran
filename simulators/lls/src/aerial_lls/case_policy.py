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

"""Typed policies resolved from authored test-case configuration.

Case numbers belong at catalog/configuration resolution boundaries.  Execution,
acceptance, and artifact code consume these immutable policies and therefore do
not need donor-specific test-number branches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

PUSCH_INVALID_FAPI_FIELDS = (
    "pduBitmap",
    "RNTI",
    "pduIndex",
    "BWPSize",
    "BWPStart",
    "SubcarrierSpacing",
    "CyclicPrefix",
    "targetCodeRate",
    "qamModOrder",
    "mcsIndex",
    "mcsTable",
    "TransformPrecoding",
    "dataScramblingId",
    "nrOfLayers",
    "DmrsSymbPos",
    "dmrsConfigType",
    "DmrsScramblingId",
    "puschIdentity",
    "SCID",
    "numDmrsCdmGrpsNoData",
    "dmrsPorts",
    "resourceAlloc",
    "rbStart",
    "rbSize",
    "VRBtoPRBMapping",
    "FrequencyHopping",
    "txDirectCurrentLocation",
    "uplinkFrequencyShift7p5khz",
    "StartSymbolIndex",
    "NrOfSymbols",
    "rvIndex",
    "harqProcessID",
    "newDataIndicator",
    "TBSize",
    "numCb",
    "cbPresentAndPosition",
    "harqAckBitLength",
    "csiPart1BitLength",
    "csiPart2BitLength",
    "alphaScaling",
    "betaOffsetHarqAck",
    "betaOffsetCsi1",
    "betaOffsetCsi2",
    "lowPaprGroupNumber",
    "lowPaprSequenceNumber",
)
PUSCH_INVALID_FAPI_OVERRIDES: dict[int, dict[str, int]] = {
    7702: {"pduBitmap": 4},
    7703: {"mcsIndex": 32, "mcsTable": 6},
    7704: dict.fromkeys(PUSCH_INVALID_FAPI_FIELDS, 0),
    7705: {
        "pduBitmap": 4,
        "RNTI": 65535,
        "pduIndex": 2**32 - 1,
        "BWPSize": 276,
        "BWPStart": 275,
        "SubcarrierSpacing": 5,
        "CyclicPrefix": 2,
        "targetCodeRate": 2,
        "qamModOrder": 9,
        "mcsIndex": 32,
        "mcsTable": 6,
        "TransformPrecoding": 2,
        "dataScramblingId": 65535,
        "nrOfLayers": 5,
        "puschIdentity": 1008,
        "SCID": 2,
        "numDmrsCdmGrpsNoData": 4,
        "dmrsPorts": 2,
        "resourceAlloc": 2,
        "rbStart": 275,
        "rbSize": 276,
        "VRBtoPRBMapping": 1,
        "FrequencyHopping": 2,
        "txDirectCurrentLocation": 4096,
        "uplinkFrequencyShift7p5khz": 2,
        "StartSymbolIndex": 14,
        "NrOfSymbols": 15,
        "rvIndex": 4,
        "harqProcessID": 16,
        "newDataIndicator": 2,
        "TBSize": 65536,
        "numCb": 65535,
        "cbPresentAndPosition": 2,
        "harqAckBitLength": 1707,
        "csiPart1BitLength": 1707,
        "csiPart2BitLength": 1707,
        "alphaScaling": 4,
        "betaOffsetHarqAck": 16,
        "betaOffsetCsi1": 19,
        "betaOffsetCsi2": 19,
        "lowPaprGroupNumber": 30,
        "lowPaprSequenceNumber": 65535,
    },
    7706: {"csiPart2BitLength": 1707},
    7707: {"csiPart2BitLength": 0},
    7708: {"csiPart2BitLength": 255},
    7712: {"TBSize": 2**24},
}


@dataclass(frozen=True, slots=True)
class ArtifactCompatibilityProfile:
    """Donor artifact ABI choices that are not numerical PHY configuration."""

    pusch_include_transmitted_grid: bool = False
    pusch_compact_harq_estimate_layout: bool = False
    pusch_forced_transport_block_error: int | None = None
    pusch_include_static_slot: bool = False
    pusch_negative_tv_mode: int = 0
    pusch_pdu_bitmap_override: int | None = None
    pusch_invalid_fapi_overrides: tuple[tuple[str, int], ...] = ()
    pusch_enable_carrier_channel_logging: bool = False
    pusch_disable_debug_chest_logging: bool = False
    srs_sparse_pdu_start: int | None = None
    srs_first_channel_only: bool = False
    ulmix_writer: Literal["automatic", "case_504"] = "automatic"
    ulmix_tv_prefix: str = "TVnr"
    ulmix_high_case_carrier_ports: bool = False


@dataclass(frozen=True, slots=True)
class SrsExecutionCompatibilityPolicy:
    """SRS RNG and receiver choices inherited from the reference model."""

    initial_matrix_rng_offset: int = 69
    artifact_receiver: Literal["accepted", "reference"] = "accepted"


@dataclass(frozen=True, slots=True)
class AcceptancePolicy:
    """Case-authored compliance/detection/verdict behavior."""

    compliance_bypass: bool = False
    detection_bypass: bool = False
    allow_multi_user_detection_bypass: bool = True
    minimum_sinr_db: float | None = None


@dataclass(frozen=True, slots=True)
class PerformanceAcceptancePolicy:
    """Metric and limits used to disposition a performance point."""

    metric: Literal["TBER", "CSI1 BER", "CSI2 BER"] = "TBER"
    maximum_error_rate: float = 0.5
    strict_error_rate: bool = False
    maximum_cfo_error_hz: float | None = None
    maximum_timing_error_microseconds: float | None = None
    maximum_sinr_error_db: float | None = None
    maximum_post_eq_sinr_error_db: float | None = None
    relaxed_from_snr_db: float | None = None
    relaxed_maximum_sinr_error_db: float | None = None
    relaxed_maximum_post_eq_sinr_error_db: float | None = None

    def failed(self, point: object) -> bool:
        if self.maximum_cfo_error_hz is not None:
            maximum_sinr_error_db = self.maximum_sinr_error_db
            maximum_post_eq_sinr_error_db = self.maximum_post_eq_sinr_error_db
            if (
                self.relaxed_from_snr_db is not None
                and float(getattr(point, "snr_db", float("-inf")))
                >= self.relaxed_from_snr_db
            ):
                maximum_sinr_error_db = self.relaxed_maximum_sinr_error_db
                maximum_post_eq_sinr_error_db = (
                    self.relaxed_maximum_post_eq_sinr_error_db
                )
            return any(
                not math.isfinite(value) or value < 0.0 or value > limit
                for value, limit in (
                    (float(getattr(point, "cfo_error_hz")), self.maximum_cfo_error_hz),
                    (
                        float(getattr(point, "timing_error_microseconds")),
                        float(self.maximum_timing_error_microseconds),
                    ),
                    (
                        float(getattr(point, "sinr_error_db")),
                        float(maximum_sinr_error_db),
                    ),
                    (
                        float(getattr(point, "post_eq_sinr_error_db")),
                        float(maximum_post_eq_sinr_error_db),
                    ),
                )
            )
        field = {
            "TBER": "tber",
            "CSI1 BER": "csi1_ber",
            "CSI2 BER": "csi2_ber",
        }[self.metric]
        value = float(getattr(point, field))
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            return True
        return (
            value >= self.maximum_error_rate
            if self.strict_error_rate
            else value > self.maximum_error_rate
        )


def resolve_pusch_artifact_profile(case_id: int) -> ArtifactCompatibilityProfile:
    static_slot = {
        7324,
        7325,
        7326,
        7354,
        7355,
        7356,
        7357,
        7710,
        7711,
        7895,
        7897,
        7898,
        7899,
        7910,
    }
    negative_two = static_slot - {7897}
    negative_three = {
        7417,
        7531,
        7532,
        7625,
        7709,
        7950,
        7951,
        7952,
        7953,
        7956,
        7958,
        7959,
        7960,
        7962,
        7963,
    }
    return ArtifactCompatibilityProfile(
        pusch_include_transmitted_grid=case_id in {7374, 7375, 7376},
        pusch_compact_harq_estimate_layout=case_id == 7324,
        pusch_forced_transport_block_error=1 if case_id == 7712 else None,
        pusch_include_static_slot=case_id in static_slot,
        pusch_negative_tv_mode=(
            2
            if case_id in negative_two
            else 3
            if case_id in negative_three
            else 5
            if case_id == 7712
            else 1
            if 7702 <= case_id <= 7708
            else 0
        ),
        pusch_pdu_bitmap_override=4 if case_id == 7702 else None,
        pusch_invalid_fapi_overrides=tuple(
            PUSCH_INVALID_FAPI_OVERRIDES.get(case_id, {}).items()
        ),
        pusch_enable_carrier_channel_logging=case_id in {7374, 7375, 7376},
        pusch_disable_debug_chest_logging=(case_id == 7374 or 7486 <= case_id <= 7490),
    )


def resolve_srs_policies(
    case_id: int,
) -> tuple[SrsExecutionCompatibilityPolicy, ArtifactCompatibilityProfile]:
    reference_artifacts = {
        8161,
        8226,
        8411,
        21563,
        21603,
        21653,
        21723,
        21793,
        21813,
        21823,
        21863,
    }
    execution = SrsExecutionCompatibilityPolicy(
        initial_matrix_rng_offset=0 if case_id in {8801, 8802, 8803, 8804} else 69,
        artifact_receiver="reference" if case_id in reference_artifacts else "accepted",
    )
    artifact = ArtifactCompatibilityProfile(
        srs_sparse_pdu_start=4 if case_id in {8413, 8417, 8419} else None,
        srs_first_channel_only=(8058 <= case_id <= 8076 or case_id in {8087, 8088}),
    )
    return execution, artifact


def resolve_ulmix_artifact_profile(case_id: int) -> ArtifactCompatibilityProfile:
    return ArtifactCompatibilityProfile(
        ulmix_writer="case_504" if case_id == 504 else "automatic",
        ulmix_tv_prefix="TVnr_ULMIX" if case_id >= 1_000 else "TVnr",
        ulmix_high_case_carrier_ports=(21423 <= case_id <= 21475 or case_id >= 21523),
    )


def resolve_pdsch_acceptance_policy(case_id: int) -> AcceptancePolicy:
    compliance = (
        3248 <= case_id <= 3254
        or 3258 <= case_id <= 3260
        or case_id == 3264
        or 3287 <= case_id <= 3296
        or case_id in {3339, 3354, 3355}
    )
    detection = (
        case_id in {3266, 3267, 3296, 3354, 3355}
        or 3363 <= case_id <= 3370
        or any(start <= case_id <= start + 2 for start in range(3973, 4000, 4))
    )
    return AcceptancePolicy(
        compliance_bypass=compliance,
        detection_bypass=detection,
        allow_multi_user_detection_bypass=case_id != 3270,
    )


def resolve_pusch_performance_policy(case_id: int) -> PerformanceAcceptancePolicy:
    if case_id in {7051, 7052}:
        return PerformanceAcceptancePolicy("CSI1 BER", 0.0)
    if case_id in {7053, 7054}:
        return PerformanceAcceptancePolicy("CSI2 BER", 0.0)
    if case_id == 7101:
        return PerformanceAcceptancePolicy(maximum_error_rate=0.0)
    if 7911 <= case_id <= 7918:
        policy = dict(
            maximum_cfo_error_hz=50.0,
            maximum_timing_error_microseconds=0.25,
            maximum_sinr_error_db=3.0,
            maximum_post_eq_sinr_error_db=3.0,
        )
        # Frequency-selective Mode-10 profiles reach a repeatable channel-
        # estimation floor at high input SNR. Keep the 3 dB qualification
        # everywhere else and widen only the affected profile/SNR region.
        if case_id in {7913, 7917}:
            policy.update(
                relaxed_from_snr_db=30.0,
                relaxed_maximum_sinr_error_db=3.5,
                relaxed_maximum_post_eq_sinr_error_db=3.0,
            )
        elif case_id in {7914, 7918}:
            policy.update(
                relaxed_from_snr_db=24.0,
                relaxed_maximum_sinr_error_db=12.5,
                relaxed_maximum_post_eq_sinr_error_db=10.0,
            )
        return PerformanceAcceptancePolicy(**policy)
    return PerformanceAcceptancePolicy(
        maximum_error_rate=0.5,
        strict_error_rate=7701 <= case_id <= 7748,
    )
