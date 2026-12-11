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

"""SRS configuration and GPU execution API."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from .config import (
    SrsAlgorithmConfig,
    SrsCaseConfig,
    SrsCfgRow,
    SrsChannelConfig,
    SrsCarrierConfig,
    SrsPduConfig,
    SrsPerformanceConfig,
    SrsPerformanceRow,
    gentv_case_ids,
    gentv_cfg_row,
    gentv_rows,
    performance_case_ids,
    performance_rows,
    resolve_gentv_case,
    resolve_performance_case,
)
from .receiver import SrsDetection, detect_srs
from .transmitter import SrsTransmitResult, transmit_srs
from .contracts import (
    AcceptedSrsExecution,
    AcceptedSrsWorkflowAdapter,
    PreparedSrsExecution,
    SrsRequest,
    SrsSlotInput,
)
from .workflow import SrsCasePlan, SrsCaseResult
# isort: on

__all__ = [
    "AcceptedSrsExecution",
    "AcceptedSrsWorkflowAdapter",
    "PreparedSrsExecution",
    "SrsAlgorithmConfig",
    "SrsCaseConfig",
    "SrsCasePlan",
    "SrsCaseResult",
    "SrsCfgRow",
    "SrsChannelConfig",
    "SrsCarrierConfig",
    "SrsDetection",
    "SrsPduConfig",
    "SrsPerformanceConfig",
    "SrsPerformanceRow",
    "SrsRequest",
    "SrsSlotInput",
    "SrsTransmitResult",
    "detect_srs",
    "gentv_case_ids",
    "gentv_cfg_row",
    "gentv_rows",
    "performance_case_ids",
    "performance_rows",
    "resolve_gentv_case",
    "resolve_performance_case",
    "transmit_srs",
]
