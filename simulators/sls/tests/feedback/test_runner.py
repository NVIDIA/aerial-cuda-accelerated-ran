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


from __future__ import annotations

import pytest
import torch

from aerial_sls.feedback.process import (
    CsiFeedbackReport,
    CsiSource,
    FeedbackProcess,
    run_due_feedback,
    warmup_feedback_reports,
)


def _report(source: CsiSource, slot: int) -> CsiFeedbackReport:
    value = torch.tensor(slot)
    direction = "ul" if source == "srs" else "dl"
    return CsiFeedbackReport(
        source=source,
        measured_direction=direction,
        updated_slot=slot,
        channel_estimate=value,
        reported_precoder=value,
        reported_rank=value,
        effective_channel=value,
    )


def test_warmup_generates_every_source() -> None:
    processes = (
        FeedbackProcess("csirs", 2, 10, 0, ("D",)),
        FeedbackProcess("srs", 1, 20, 4, ("U",)),
    )

    reports = warmup_feedback_reports(
        processes, lambda process, slot: _report(process.source, slot)
    )

    assert list(reports) == ["csirs", "srs"]
    assert all(report.updated_slot == -1 for report in reports.values())


def test_due_feedback_replaces_only_due_sources() -> None:
    processes = (
        FeedbackProcess("csirs", 2, 10, 0, ("D",)),
        FeedbackProcess("srs", 1, 20, 4, ("U",)),
    )
    old_csirs = _report("csirs", -1)
    old_srs = _report("srs", -1)
    reports = {"csirs": old_csirs, "srs": old_srs}

    updated = run_due_feedback(
        processes,
        reports,
        slot=0,
        slot_type="D",
        generate=lambda process, slot: _report(process.source, slot),
    )

    assert updated == ("csirs",)
    assert reports["csirs"] is not old_csirs
    assert reports["srs"] is old_srs


def test_sources_follow_independent_wall_clock_phases() -> None:
    processes = (
        FeedbackProcess("csirs", 2, 2, 0, ("D",)),
        FeedbackProcess("srs", 1, 3, 1, ("U",)),
        FeedbackProcess("perfect", 1, 5, 2, ("S",)),
    )
    reports = warmup_feedback_reports(
        processes, lambda process, slot: _report(process.source, slot)
    )
    occasions = {process.source: [] for process in processes}

    for slot, slot_type in enumerate("DUSDUSDUSD"):
        updated = run_due_feedback(
            processes,
            reports,
            slot=slot,
            slot_type=slot_type,
            generate=lambda process, due_slot: _report(process.source, due_slot),
        )
        for source in updated:
            occasions[source].append(slot)

    assert occasions == {"csirs": [0, 6], "srs": [1, 4, 7], "perfect": [2]}
    assert {source: report.updated_slot for source, report in reports.items()} == {
        "csirs": 6,
        "srs": 7,
        "perfect": 2,
    }


def test_runner_rejects_mismatched_report_source() -> None:
    process = FeedbackProcess("csirs", 2, 1, 0, ("D",))

    with pytest.raises(ValueError, match="returned a srs report"):
        warmup_feedback_reports((process,), lambda _, slot: _report("srs", slot))


def test_runner_rejects_mismatched_report_slot() -> None:
    process = FeedbackProcess("csirs", 2, 1, 0, ("D",))

    with pytest.raises(ValueError, match="slot must be -1"):
        warmup_feedback_reports((process,), lambda _, __: _report("csirs", 3))
