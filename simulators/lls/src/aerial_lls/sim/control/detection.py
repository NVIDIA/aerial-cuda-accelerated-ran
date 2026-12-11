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

"""Evaluate accepted simulation detection counters."""

from __future__ import annotations

from typing import Any


def _check_prach_detection_results(
    sim_ctrl: Any, print_flag: int, negative_test: bool, detection_error_count: int
) -> int:
    """Accumulate PRACH detection errors and emit the existing occasion-level report."""
    for index, result in enumerate(_results(sim_ctrl, "prach")):
        if result is None:
            continue
        failed = bool(result.falseCnt or result.missCnt)
        if failed and (not negative_test):
            detection_error_count += 1
            if print_flag:
                print(f"RO # {index}: PRACH error !!!")
        elif print_flag:
            print(f"RO # {index}: {result.prmbCnt} Prmb detected")
    return detection_error_count


def checkDetError(testAlloc, SimCtrl, printFlag: int = 1) -> int:
    negative_test = getattr(getattr(SimCtrl, "negTV", {}), "enable", 0) > 0
    detection_errors = 0

    if testAlloc.dl and SimCtrl.enableUeRx:
        detection_errors += _check_results(
            sim_ctrl=SimCtrl,
            allocation=testAlloc,
            channel="ssb",
            error_field="errCnt",
            count_field="totalCnt",
            label="SSB MIB",
            negative_test=negative_test,
            print_flag=printFlag,
        )
        detection_errors += _check_results(
            sim_ctrl=SimCtrl,
            allocation=testAlloc,
            channel="pdcch",
            error_field="errCnt",
            count_field="totalCnt",
            label="PDCCH DCI",
            negative_test=negative_test,
            print_flag=printFlag,
        )
        detection_errors += _check_results(
            sim_ctrl=SimCtrl,
            allocation=testAlloc,
            channel="pdsch",
            error_field="tbErrorCnt",
            count_field="tbCnt",
            label="PDSCH TB",
            negative_test=negative_test,
            print_flag=printFlag,
        )

    if testAlloc.ul:
        detection_errors += _check_results(
            sim_ctrl=SimCtrl,
            allocation=testAlloc,
            channel="pusch",
            error_field="tbErrorCnt",
            count_field=None,
            label="PUSCH TB",
            negative_test=negative_test,
            print_flag=printFlag,
        )
        if testAlloc.prach:
            detection_errors = _check_prach_detection_results(
                sim_ctrl=SimCtrl,
                print_flag=printFlag,
                negative_test=negative_test,
                detection_error_count=detection_errors,
            )
        detection_errors += _check_results(
            sim_ctrl=SimCtrl,
            allocation=testAlloc,
            channel="pucch",
            error_field="errorCnt",
            count_field=None,
            label="PUCCH UCI",
            negative_test=negative_test,
            print_flag=printFlag,
        )
    return detection_errors


def _check_results(
    sim_ctrl: Any,
    allocation: Any,
    channel: str,
    error_field: str,
    count_field: str | None,
    label: str,
    negative_test: bool,
    print_flag: int,
) -> int:
    if not getattr(allocation, channel, 0):
        return 0
    errors = 0
    for index, result in enumerate(_results(sim_ctrl, channel)):
        if result is None:
            continue
        # Mixed slots size result arrays to the total UE population. A UE that
        # is inactive for this particular channel legitimately has no channel
        # counter fields; MATLAB treats that empty placeholder as zero.
        if getattr(result, error_field, 0) and not negative_test:
            errors += 1
            if print_flag:
                print(f"UE # {index}: {label} error !!!")
        elif print_flag:
            if count_field is None:
                print(f"UE # {index}: {label} detected")
            else:
                print(
                    f"UE # {index}: {getattr(result, count_field, 0)} {label} detected"
                )
    return errors


def _results(sim_ctrl: Any, channel: str) -> list[Any]:
    results = getattr(sim_ctrl, "results", {})
    if not isinstance(results, dict) or channel not in results:
        return []
    value = results[channel]
    return value if isinstance(value, list) else [value]
