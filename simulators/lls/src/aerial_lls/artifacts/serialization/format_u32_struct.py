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

"""Donor-compatible MATLAB structure field projection."""

import numpy as np


def formatU32Struct(value, singleField=None):
    single = set(singleField or [])
    for name in list(value.keys()):
        item = value[name]
        if isinstance(item, dict):
            del value[name]
        else:
            value[name] = np.asarray(
                item, dtype=np.float32 if name in single else np.uint32
            )
    return value
