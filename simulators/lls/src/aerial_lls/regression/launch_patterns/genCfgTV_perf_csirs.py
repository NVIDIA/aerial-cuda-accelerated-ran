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

"""Translation of ``test/genCfgTV_perf_csirs.m``."""

from aerial_lls.regression._perf_copy import copy, run_many

CSIRS_PERFORMANCE_CASES = {
    "F08": ((4801, "F08-CR-01"), (4806, "F08-CR-02")),
    "V15": ((4804, "V15-CR-01"),),
    "F09": ((4802, "F09-CR-01"), (4807, "F09-CR-02_PRB48")),
    "F14": ((4803, "F14-CR-01"), (4805, "F14-CR-42")),
}


def genCfgTV_perf_csirs(caseSet=None, *, workers=1):
    requests = [
        item
        for name in (caseSet or ["F08", "F09", "F14"])
        for item in CSIRS_PERFORMANCE_CASES.get(name, ())
    ]
    if not requests:
        return (0, 0)
    results = run_many("csirs", [case for case, _ in requests], workers=workers)
    for case, target in requests:
        copy(f"TVnr_{case}_CSIRS_gNB_CUPHY_s0p0.h5", f"TV_cuphy_{target}.h5")
    return results[requests[-1][0]]
