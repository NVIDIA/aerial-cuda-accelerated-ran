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

"""Compatibility PUCCH configuration API; canonical authoring lives in ``config_catalog``."""

from __future__ import annotations

from .config_catalog import (
    CFG,
    CFG_FIELD_NAMES,
    LLS_PUCCH_INITIAL_RNG_OFFSET,
    PucchAlgorithmConfig,
    PucchCarrierConfig,
    PucchCaseConfig,
    PucchCfgRow,
    PucchChannelConfig,
    PucchPduConfig,
    gentv_case_ids,
    gentv_cfg_row,
    resolve_gentv_case,
    with_snr,
)
from .performance_config import (
    PucchPerformanceConfig,
    PucchPerformanceRow,
    performance_case_ids,
    performance_cfg_row,
    performance_selection,
    resolve_performance_case,
)

__all__ = [
    "CFG",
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
]
