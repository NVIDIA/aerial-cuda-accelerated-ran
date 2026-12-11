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

"""Translation of ``test/genCfgTV_perf_pdcch.m``."""

from aerial_lls.regression._perf_copy import copy, run_many


def genCfgTV_perf_pdcch(caseSet=None, *, workers=1):
    cases = {
        "F14": [
            (2801, "F14-DC-01_PRB273"),
            (2802, "F14-DC-02_PRB273"),
            (2810, "F14-DC-40_PRB273"),
            (2811, "F14-DC-42_PRB273"),
        ],
        "F08": [
            (2803, "F08-DC-01_PRB273"),
            (2804, "F08-DC-02_PRB273"),
            (2807, "F08-DC-40_PRB273"),
            (2808, "F08-DC-RC_PRB273"),
        ],
        "V15": [(2809, "V15-DC-01_PRB106")],
        "F09": [(2805, "F09-DC-01_PRB273"), (2805, "F09-DC-02_PRB136")],
    }
    requests = [
        item
        for name in (caseSet or ["F08", "F14", "F09"])
        for item in cases.get(name, [])
    ]
    if not requests:
        return (0, 0)
    results = run_many("pdcch", [case for case, _ in requests], workers=workers)
    for case, target in requests:
        copy(f"TVnr_{case}_PDCCH_gNB_CUPHY_s0p0.h5", f"TV_cuphy_{target}.h5")
    return results[requests[-1][0]]
