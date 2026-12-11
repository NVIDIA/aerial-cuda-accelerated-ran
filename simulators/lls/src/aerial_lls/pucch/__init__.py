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

"""Typed PUCCH configuration and prepared GPU execution."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from .config import (
    CFG_FIELD_NAMES,
    LLS_PUCCH_INITIAL_RNG_OFFSET,
    PucchAlgorithmConfig,
    PucchCarrierConfig,
    PucchCaseConfig,
    PucchCfgRow,
    PucchChannelConfig,
    PucchPduConfig,
    PucchPerformanceConfig,
    PucchPerformanceRow,
    gentv_case_ids,
    gentv_cfg_row,
    performance_case_ids,
    performance_cfg_row,
    performance_selection,
    resolve_gentv_case,
    resolve_performance_case,
    with_snr,
)
from aerial_lls.pucch.tables import PucchTables, load_pucch_tables
from .transmitter import (
    PucchPayload,
    PucchTransmitResult,
    payload_lengths,
    transmit_pucch,
)
from .receiver import PucchDetection, detect_pucch
from .contracts import (
    AcceptedPucchExecution,
    AcceptedPucchWorkflowAdapter,
    PreparedPucchExecution,
    PucchRequest,
)
from .workflow import PucchCasePlan, PucchCaseResult
from .performance import PucchPerformancePlan, PucchPerformanceResult
# isort: on

__all__ = [
    "CFG_FIELD_NAMES",
    "LLS_PUCCH_INITIAL_RNG_OFFSET",
    "PucchAlgorithmConfig",
    "PucchCarrierConfig",
    "PucchCaseConfig",
    "PucchCfgRow",
    "PucchChannelConfig",
    "PucchPduConfig",
    "PucchPerformanceConfig",
    "PucchPerformanceRow",
    "gentv_case_ids",
    "gentv_cfg_row",
    "performance_case_ids",
    "performance_cfg_row",
    "performance_selection",
    "resolve_gentv_case",
    "resolve_performance_case",
    "with_snr",
    "PucchPayload",
    "PucchTables",
    "PucchTransmitResult",
    "load_pucch_tables",
    "payload_lengths",
    "transmit_pucch",
    "PucchCasePlan",
    "PucchCaseResult",
    "PucchDetection",
    "detect_pucch",
    "AcceptedPucchExecution",
    "AcceptedPucchWorkflowAdapter",
    "PreparedPucchExecution",
    "PucchRequest",
    "PucchPerformancePlan",
    "PucchPerformanceResult",
]
