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

"""Public PERF-pattern configuration and execution-catalog API."""

from .config import (
    PERF_PATTERN_CONFIG_SCHEMA,
    PerfPatternConfig,
    configurable_genperf_pattern_ids,
    configured_pattern_tv_case_ids,
    configured_perf_pattern_ids,
    executable_pattern_tv_case_ids,
    executable_perf_pattern_ids,
    perf_pattern_tv_table,
    resolve_perf_pattern,
    select_configurable_perf_patterns,
    select_executable_perf_patterns,
    write_perf_pattern_configs,
)

__all__ = [
    "PERF_PATTERN_CONFIG_SCHEMA",
    "PerfPatternConfig",
    "configurable_genperf_pattern_ids",
    "configured_pattern_tv_case_ids",
    "configured_perf_pattern_ids",
    "executable_pattern_tv_case_ids",
    "executable_perf_pattern_ids",
    "perf_pattern_tv_table",
    "resolve_perf_pattern",
    "select_configurable_perf_patterns",
    "select_executable_perf_patterns",
    "write_perf_pattern_configs",
]
