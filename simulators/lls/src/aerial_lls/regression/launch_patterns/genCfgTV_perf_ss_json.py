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

"""Translation of ``test/genCfgTV_perf_ss_json.m``."""

import json
from pathlib import Path

from aerial_lls.regression.parallel_cases import validate_workers


def genCfgTV_perf_ss_json(spreadsheet, json_file, is_fapi, *, workers=1):
    validate_workers(workers)
    data = json.loads(Path(json_file).read_text())
    key = Path(spreadsheet).name.replace(".xlsm", "_xlsm").replace("-", "_")
    # MATLAB jsondecode applies makeValidName to object keys.  Python's JSON
    # decoder retains the original spelling, so normalize it explicitly.
    data = {
        name.replace(".xlsm", "_xlsm").replace("-", "_"): value
        for name, value in data.items()
    }
    from aerial_lls.regression.launch_patterns.genCfgTV_perf_ss import genCfgTV_perf_ss

    return genCfgTV_perf_ss(
        spreadsheet,
        [str(x) for x in data[key]],
        is_fapi,
        workers=workers,
    )
