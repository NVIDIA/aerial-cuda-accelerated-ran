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

"""Translation of ``test/genCfgTV_demo.m``."""

from pathlib import Path

from aerial_lls.interop.matlab.payload import matlab_parfor_client_isolated
from aerial_lls.project_paths import RUNSIM_CONFIG_ROOT
from aerial_lls.regression.parallel_cases import (
    replay_output,
    run_case_calls,
    validate_workers,
)

CONFIG_DIR = RUNSIM_CONFIG_ROOT
CASES = [
    ("demo_ssb.yaml", "demo_ssb"),
    ("demo_coreset0.yaml", "demo_coreset0"),
    ("demo_msg1.yaml", "demo_msg1"),
    ("demo_msg2.yaml", "demo_msg2"),
    ("demo_msg3.yaml", "demo_msg3"),
    ("demo_msg4.yaml", "demo_msg4"),
    ("demo_ssb_fxn.yaml", "demo_ssb_fxn"),
    ("demo_sib1_fxn.yaml", "demo_sib1_fxn"),
    ("demo_msg2_fxn.yaml", "demo_msg2_fxn"),
    ("tv_s_slot_dl.yaml", "tv_s_slot_dl"),
    ("tv_s_slot_ul.yaml", "tv_s_slot_ul"),
    ("demo_msg3_fxn.yaml", "demo_msg3_fxn"),
]


@matlab_parfor_client_isolated
def genCfgTV_demo(caseSet=None, *, workers=1):
    del caseSet
    validate_workers(workers)
    Path("GPU_test_input").mkdir(parents=True, exist_ok=True)
    case_lists = [
        [int(i == index) for i in range(len(CASES))] for index in range(len(CASES))
    ]
    if workers == 1:
        return sum(genDemoTV(case_list) for case_list in case_lists)
    calls = [
        (
            "aerial_lls.regression.launch_patterns.genCfgTV_demo",
            "genDemoTV",
            (case_list,),
            {},
        )
        for case_list in case_lists
    ]
    errors = 0
    for result, output in run_case_calls(calls, workers):
        replay_output(output)
        errors += int(result)
    return errors


def genDemoTV(TcList):
    from aerial_lls.regression.runsim_application import runSim

    error = 0
    for enabled, (config, name) in zip(TcList, CASES):
        if enabled:
            error = runSim(CONFIG_DIR / config, name)[0]
    return error
