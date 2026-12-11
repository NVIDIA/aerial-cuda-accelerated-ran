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

from aerial_lls.regression.applications.performance.tune_prach_thr0 import (
    PrachThresholdCaseResult,
    select_case_thresholds,
    select_group_thresholds,
)


def _result(*, false_detection: bool, errors: tuple[int, ...]):
    return PrachThresholdCaseResult(
        case_id=5001,
        false_detection=false_detection,
        frames=100,
        total=10_000,
        numerology=1,
        l_ra=139,
        antennas=2,
        default_threshold=12.0,
        thresholds=(7.0, 8.0, 9.0),
        errors=errors,
        runtime_seconds=1.0,
    )


def test_select_group_thresholds_balances_normalized_targets() -> None:
    selection = select_group_thresholds(
        (
            _result(false_detection=False, errors=(2, 5, 12)),
            _result(false_detection=True, errors=(120, 50, 10)),
        )
    )[0]

    assert selection.selected_threshold == 8.0
    assert selection.worst_pmd == 0.0005
    assert selection.worst_pfd == 0.005
    assert selection.target_utilization == 0.5
    assert selection.feasible


def test_select_group_thresholds_reports_best_infeasible_value() -> None:
    selection = select_group_thresholds(
        (
            _result(false_detection=False, errors=(12, 15, 20)),
            _result(false_detection=True, errors=(200, 150, 120)),
        )
    )[0]

    assert selection.selected_threshold == 8.0
    assert not selection.feasible


def test_select_case_thresholds_keeps_cases_independent() -> None:
    first = _result(false_detection=False, errors=(2, 5, 12))
    second = _result(false_detection=True, errors=(120, 50, 10))
    selections = select_case_thresholds((first, second))

    assert len(selections) == 1
    assert selections[0].case_ids == (5001,)
    assert selections[0].selected_threshold == 8.0
