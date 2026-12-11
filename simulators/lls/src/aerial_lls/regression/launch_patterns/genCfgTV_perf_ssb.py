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

"""Translation of ``test/genCfgTV_perf_ssb.m``."""

from aerial_lls.regression._perf_copy import copy, run_many


def genCfgTV_perf_ssb(caseSet=None, *, workers=1):
    cases = {
        "F08": [(1801, "TVnr_1801_SSB_gNB_CUPHY_s0p0.h5", "TV_cuphy_F08-SS-01.h5")],
        "F09": [(1801, "TVnr_1801_SSB_gNB_CUPHY_s0p0.h5", "TV_cuphy_F09-SS-01.h5")],
        "F14": [
            (1801, "TVnr_1801_SSB_gNB_CUPHY_s0p0.h5", "TV_cuphy_F14-SS-01.h5"),
            (1803, "TVnr_1803_SSB_gNB_CUPHY_s0p1.h5", "TV_cuphy_F14-SS-02.h5"),
        ],
        "V15": [(1802, "TVnr_1802_SSB_gNB_CUPHY_s0p0.h5", "TV_cuphy_V15-SS-01.h5")],
    }
    requests = [
        item
        for name in (caseSet or ["F08", "F09", "F14", "V15"])
        for item in cases.get(name, [])
    ]
    if not requests:
        return (0, 0)
    results = run_many("ssb", [case for case, _, _ in requests], workers=workers)
    for _case, source, target in requests:
        copy(source, target)
    return results[requests[-1][0]]
