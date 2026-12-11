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

"""Compatibility SRS configuration API; canonical authoring lives in ``config_catalog``."""

from __future__ import annotations

from .config_catalog import (
    CFG,
    CFG_FIELD_NAMES,
    DISABLED_RELEASE_10000,
    LLS_SRS_INITIAL_RNG_OFFSET,
    SrsAlgorithmConfig,
    SrsCarrierConfig,
    SrsCaseConfig,
    SrsCfgRow,
    SrsChannelConfig,
    SrsPduConfig,
    gentv_case_ids,
    gentv_cfg_row,
    gentv_rows,
    resolve_gentv_case,
)
from .performance_config import (
    SrsPerformanceConfig,
    SrsPerformanceRow,
    performance_case_ids,
    performance_rows,
    resolve_performance_case,
)

__all__ = [
    "CFG",
    "CFG_FIELD_NAMES",
    "DISABLED_RELEASE_10000",
    "LLS_SRS_INITIAL_RNG_OFFSET",
    "SrsAlgorithmConfig",
    "SrsCaseConfig",
    "SrsCfgRow",
    "SrsChannelConfig",
    "SrsCarrierConfig",
    "SrsPduConfig",
    "SrsPerformanceConfig",
    "SrsPerformanceRow",
    "gentv_case_ids",
    "gentv_cfg_row",
    "gentv_rows",
    "performance_case_ids",
    "performance_rows",
    "resolve_gentv_case",
    "resolve_performance_case",
]
