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

"""Translation of ``test/genCfgTV_perf_srs.m``."""

from aerial_lls.regression._perf_copy import copy, copy_glob, run_many


def genCfgTV_perf_srs(caseSet=None, *, workers=1):
    selected = list(caseSet or ["F09", "F14"])
    for name in selected:
        from aerial_lls.regression.reference_tv.srs.get_SRS_TV import get_SRS_TV

        antennas = 32 if name == "F09" else 64
        get_SRS_TV(antennas, 272)
        source = f"GPU_TV_SRS_CH_EST_MIMO32x{antennas}_PRB272_SRS_SYM2_FP16.h5"
        target = f"TV_cuphy_{name}-SR-01_snrdb40.00_MIMO{'4x8' if name == 'F09' else '8x16'}_PRB272.h5"
        copy(source, target)
    if not selected:
        return (0, 0)
    results = run_many("srs", [8801, 8802], workers=workers)
    for name in selected:
        copy_glob(
            "*TVnr_8801_SRS_gNB_CUPHY_*.h5",
            f"srs2_TV_cuphy_{name}-SR-01_snrdb40.00_MIMO{'4x8' if name == 'F09' else '8x16'}_PRB272.h5",
        )
        suffix = "SR-02" if name == "F09" else "SR-42"
        copy_glob(
            "*TVnr_8802_SRS_gNB_CUPHY_*.h5",
            f"srs2_TV_cuphy_{name}-{suffix}_snrdb40.00_MIMO{'8x16'}_PRB48.h5",
        )
    return results[8802]
