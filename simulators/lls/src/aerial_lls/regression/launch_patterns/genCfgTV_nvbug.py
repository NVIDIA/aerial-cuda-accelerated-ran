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

"""Line-by-line translation of ``nr_matlab/test/genCfgTV_nvbug.m``."""

from __future__ import annotations

from pathlib import Path

from aerial_lls.project_paths import RUNSIM_CONFIG_ROOT

CONFIG_DIR = RUNSIM_CONFIG_ROOT

CASES = (
    ("cfg_bug3901585.yaml", "bug3901585"),
    ("cfg_bug3862516.yaml", "bug3862516"),
    ("cfg_bug4011756_cell0.yaml", "bug4011756_cell0"),
    ("cfg_bug4011756_cell2.yaml", "bug4011756_cell2"),
    ("cfg_bug4011756_cell3.yaml", "bug4011756_cell3"),
    ("cfg_bug3951344.yaml", "bug3951344"),
    ("cfg_bug4185251.yaml", "bug4185251"),
    ("cfg_bug5098017_PUSCH_sfn943_15.yaml", "bug5098017_PUSCH_sfn943_15"),
    ("cfg_bug5098017_PUSCH_sfn944_15.yaml", "bug5098017_PUSCH_sfn944_15"),
    ("cfg_bug5486238.yaml", "bug5486238"),
    ("cfg_sfn_555_4_pusch_neg.yaml", "bug5714275_PUSCH"),
)


def genCfgTV_nvbug(caseSet=None):
    """Generate all direct bug cases followed by the HARQ mixed-slot case.

    ``caseSet`` is intentionally unused, matching the MATLAB function.
    """

    del caseSet
    from aerial_lls.regression.runsim_application import runSim, runSim_multiSlot
    from aerial_lls.regression.runsim_harq import export_harq_configs

    errCnt = 0
    nTV = 0
    for config_name, tv_name in CASES:
        errFlag = runSim(CONFIG_DIR / config_name, tv_name)[0]
        errCnt += errFlag
        nTV += 1

    export_harq_configs()
    errFlag = runSim_multiSlot(CONFIG_DIR / "cfg_HARQ_MIX_list.yaml", "HARQ_MIX")[0]
    for path in Path.cwd().glob("cfg_HARQ*.yaml"):
        path.unlink()
    errCnt += errFlag
    nTV += 1
    return errCnt, nTV


__all__ = ["CASES", "CONFIG_DIR", "genCfgTV_nvbug"]
