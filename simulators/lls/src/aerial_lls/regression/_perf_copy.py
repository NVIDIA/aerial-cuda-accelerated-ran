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

import importlib
import shutil
from pathlib import Path

from aerial_lls.interop.matlab.payload import matlab_parfor_client_isolated
from aerial_lls.regression.parallel_cases import (
    replay_output,
    run_case_calls,
    validate_workers,
    worker_device,
)


@matlab_parfor_client_isolated
def run(channel, case):
    module = importlib.import_module(
        f"aerial_lls.regression.applications.gentv.testCompGenTV_{channel}"
    )
    # runSimGenTV_genRef requests the generator side of testCompGenTV.  The
    # MATLAB call also executes optional 5G Toolbox compliance, which is
    # intentionally outside the LLS conversion contract.
    # Artifact declarations already contain their canonical
    # ``GPU_test_input/`` prefix.  The output root is the campaign workspace,
    # never the artifact subdirectory itself; otherwise downlink files are
    # silently written under ``GPU_test_input/GPU_test_input`` and the copy
    # step cannot consume them.
    output_root = Path.cwd()
    result = getattr(module, f"testCompGenTV_{channel}")(
        case,
        compTvMode="genTV",
        _device=worker_device("cuda:0"),
        _output_root=output_root,
    )
    # Python testCompGenTV returns MATLAB's three outputs followed by the
    # translated detector-error diagnostic: (nComp, errCnt, nTV, detErr).
    # The performance wrappers expose only MATLAB's (errCnt, nTV).
    return result[1], result[2]


def run_many(channel, cases, *, workers=1):
    """Generate each distinct deterministic channel case once, in input order."""

    validate_workers(workers)
    unique_cases = list(dict.fromkeys(int(case) for case in cases))
    if workers == 1:
        return {case: run(channel, case) for case in unique_cases}
    calls = [
        ("aerial_lls.regression._perf_copy", "run", (channel, case), {})
        for case in unique_cases
    ]
    results = {}
    for case, (result, output) in zip(
        unique_cases,
        run_case_calls(calls, workers),
        strict=True,
    ):
        replay_output(output)
        results[case] = result
    return results


def copy(source, target) -> None:
    root = Path("GPU_test_input")
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / source, root / target)


def copy_glob(pattern, target) -> None:
    files = list(Path("GPU_test_input").glob(pattern))
    if len(files) != 1:
        raise RuntimeError(f"Expected one TV matching {pattern}, found {len(files)}")
    shutil.copyfile(files[0], Path("GPU_test_input") / target)
