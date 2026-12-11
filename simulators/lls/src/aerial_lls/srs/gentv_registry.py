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

"""SRS GenTV registration."""

from __future__ import annotations

from .config_catalog import (
    DFT_GENTV_CASE_IDS,
    DFT_GENTV_SOURCE_SHA256,
    dft_gentv_case_config,
    dft_gentv_cfg_row,
    gentv_case_ids,
)


def registered_gentv_case_ids(*, include_disabled: bool = False) -> tuple[int, ...]:
    return gentv_case_ids(include_disabled=include_disabled)


__all__ = [
    "DFT_GENTV_CASE_IDS",
    "DFT_GENTV_SOURCE_SHA256",
    "dft_gentv_case_config",
    "dft_gentv_cfg_row",
    "registered_gentv_case_ids",
]
