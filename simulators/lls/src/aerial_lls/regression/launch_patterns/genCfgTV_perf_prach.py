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

"""Translation of ``test/genCfgTV_perf_prach.m``."""

from aerial_lls.regression._perf_copy import copy, run_many


def genCfgTV_perf_prach(caseSet=None, *, workers=1):
    cases = {
        "F08": [(5801, "F08-RA-01"), (5802, "F08-RA-02")],
        "F14": [(5803, "F14-RA-01"), (5804, "F14-RA-02"), (5807, "F14-RA-40")],
        "F09": [(5805, "F09-RA-01")],
        "V15": [(5806, "V15-RA-01")],
    }
    requests = [
        item
        for name in (caseSet or ["F08", "F14", "F09", "V15"])
        for item in cases.get(name, [])
    ]
    if not requests:
        return (0, 0)
    results = run_many("prach", [case for case, _ in requests], workers=workers)
    for case, target in requests:
        copy(f"TVnr_{case}_PRACH_gNB_CUPHY_s1p0.h5", f"TV_cuphy_{target}.h5")
    return results[requests[-1][0]]
