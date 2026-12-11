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

"""Translation of ``prach/findPrachSlotSpan.m``."""


def findPrachSlotSpan(preambleFormat, mu):
    preamble_format = str(preambleFormat)
    mu = int(mu)
    if preamble_format == "0":
        if mu == 0:
            return 1
        if mu == 1:
            return 2
        raise ValueError("mu is not supported for PRACH format 0")
    if preamble_format == "1":
        if mu == 0:
            return 3
        if mu == 1:
            return 5
        raise ValueError("mu is not supported for PRACH format 1")
    return 1
