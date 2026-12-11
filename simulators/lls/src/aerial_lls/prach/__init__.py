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

"""GPU-native PRACH configuration and numerical workflow."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from .config import (
    DISABLED_CASES,
    PrachCarrierConfig,
    PrachCaseConfig,
    PrachCfgRow,
    PrachChannelConfig,
    PrachOccasionConfig,
    PrachPerformanceConfig,
    PrachPerformanceRow,
    gentv_case_ids,
    gentv_cfg_row,
    performance_case_ids,
    performance_cfg_row,
    resolve_gentv_case,
    resolve_performance_case,
)
from .sequence import (
    find_du,
    find_zc_parameters,
    generate_prach_grid,
    generate_zc_preamble,
)
from .receiver import (
    PrachDetection,
    PrachDetectorParameters,
    detect_prach,
    prepare_detector,
)
from .transmitter import PrachUeTransmitResult, transmit_prach
from .tables import (
    PrachDerivedConfig,
    PrachTables,
    derive_prach_config,
    load_prach_tables,
)
from .waveform import (
    PrachTimeWaveform,
    detector_samples_from_oran,
    oran_prach_projection,
    place_preamble_in_slots,
    prach_frequency_to_time,
    prach_time_to_frequency,
)
from .contracts import (
    AcceptedPrachExecution,
    AcceptedPrachWorkflowAdapter,
    PrachRequest,
)
from .workflow import (
    PrachCasePlan,
    PrachCaseResult,
    PrachOccasionResult,
    prach_occasion_start_slot,
    prach_slot_span,
)
from .performance import PrachPerformancePlan, PrachPerformanceResult
# isort: on

__all__ = [
    "AcceptedPrachExecution",
    "AcceptedPrachWorkflowAdapter",
    "DISABLED_CASES",
    "PrachCarrierConfig",
    "PrachCaseConfig",
    "PrachCasePlan",
    "PrachCaseResult",
    "PrachCfgRow",
    "PrachChannelConfig",
    "PrachDerivedConfig",
    "PrachDetection",
    "PrachDetectorParameters",
    "PrachOccasionConfig",
    "PrachOccasionResult",
    "PrachPerformanceConfig",
    "PrachPerformancePlan",
    "PrachPerformanceResult",
    "PrachPerformanceRow",
    "PrachRequest",
    "PrachTables",
    "PrachTimeWaveform",
    "PrachUeTransmitResult",
    "derive_prach_config",
    "detector_samples_from_oran",
    "detect_prach",
    "find_du",
    "find_zc_parameters",
    "generate_prach_grid",
    "generate_zc_preamble",
    "gentv_case_ids",
    "gentv_cfg_row",
    "performance_case_ids",
    "performance_cfg_row",
    "load_prach_tables",
    "oran_prach_projection",
    "place_preamble_in_slots",
    "prach_frequency_to_time",
    "prepare_detector",
    "prach_occasion_start_slot",
    "prach_slot_span",
    "prach_time_to_frequency",
    "resolve_gentv_case",
    "resolve_performance_case",
    "transmit_prach",
]
