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

"""Compatibility BFW configuration API; canonical authoring lives in ``config_catalog``."""

from __future__ import annotations

from .config_catalog import (
    CFG,
    DISABLED_RELEASE_10000,
    LLS_BFW_INITIAL_RNG_OFFSET,
    STATIC_TABLES,
    BfwCaseConfig,
    BfwCfgRow,
    BfwEstimateBufferConfig,
    BfwGroupConfig,
    gentv_case_ids,
    gentv_cfg_row,
    load_only_tv_ids,
    override_case,
    resolve_gentv_case,
)

__all__ = [
    "CFG",
    "STATIC_TABLES",
    "BfwCaseConfig",
    "BfwCfgRow",
    "BfwEstimateBufferConfig",
    "BfwGroupConfig",
    "DISABLED_RELEASE_10000",
    "LLS_BFW_INITIAL_RNG_OFFSET",
    "gentv_case_ids",
    "gentv_cfg_row",
    "load_only_tv_ids",
    "override_case",
    "resolve_gentv_case",
]
