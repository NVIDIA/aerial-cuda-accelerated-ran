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

"""Python-native mapping of ``config/cfg_parfor.m`` settings."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct

PARALLEL_SETTINGS = struct(auto_create=False, preferred_num_workers=None)


def cfg_parfor(enable_parfor, numWorkers):
    """Record the worker-pool policy consumed by Python regression launchers."""

    PARALLEL_SETTINGS.auto_create = bool(enable_parfor)
    if enable_parfor:
        PARALLEL_SETTINGS.preferred_num_workers = int(numWorkers)
    return PARALLEL_SETTINGS
