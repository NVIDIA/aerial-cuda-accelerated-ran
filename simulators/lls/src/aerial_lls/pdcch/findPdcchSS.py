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

"""Translation of ``pdcch/findPdcchSS.m``."""

import math


def findPdcchSS(coresetIdx, slot_number, rnti, N_CCE, aggrL, M_candidate, isCSS):
    p = int(coresetIdx)
    value = int(rnti) if p > 0 and not isCSS else 0
    multiplier = [39827, 39829, 39839][p % 3]
    for _ in range(int(slot_number) + 1):
        value = (multiplier * value) % 65537
    return [
        int(
            aggrL
            * (
                (value + math.floor(i * N_CCE / (aggrL * M_candidate)))
                % math.floor(N_CCE / aggrL)
            )
        )
        for i in range(int(M_candidate))
    ]
