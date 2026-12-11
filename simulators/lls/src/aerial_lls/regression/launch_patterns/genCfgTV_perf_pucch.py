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

"""Translation of ``test/genCfgTV_perf_pucch.m``."""

from aerial_lls.regression._perf_copy import copy, run_many


def genCfgTV_perf_pucch(caseSet=None, *, workers=1):
    cases = {
        "F08": [
            (6801, "TVnr_6801_PUCCH_F3_gNB_CUPHY_s0p16.h5", "F08-UC-01_PRB273"),
            (6802, "TVnr_6802_PUCCH_F3_gNB_CUPHY_s0p5.h5", "F08-UC-02_PRB273"),
            (6805, "TVnr_6805_PUCCH_F1_gNB_CUPHY_s0p24.h5", "F08-UC-RC_PRB273"),
        ],
        "F09": [(6807, "TVnr_6807_PUCCH_F1_gNB_CUPHY_s0p32.h5", "F09-UC-40_PRB273")],
        "V15": [(6806, "TVnr_6806_PUCCH_F1_gNB_CUPHY_s0p6.h5", "V15-UC-01_PRB106")],
        "F14": [
            (6803, "TVnr_6803_PUCCH_F3_gNB_CUPHY_s0p36.h5", "F14-UC-01_PRB273"),
            (6804, "TVnr_6804_PUCCH_F3_gNB_CUPHY_s0p10.h5", "F14-UC-02_PRB273"),
            (6807, "TVnr_6807_PUCCH_F1_gNB_CUPHY_s0p32.h5", "F14-UC-40_PRB273"),
        ],
    }
    requests = [
        item
        for name in (caseSet or ["F08", "F09", "F14", "V15"])
        for item in cases.get(name, [])
    ]
    if not requests:
        return (0, 0)
    results = run_many("pucch", [case for case, _, _ in requests], workers=workers)
    for _case, source, target in requests:
        copy(source, f"TV_cuphy_{target}.h5")
    return results[requests[-1][0]]
