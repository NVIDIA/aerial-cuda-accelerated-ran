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

"""Missing report observations remain unknown and cannot alter other trials."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.traffic.progress import (
    CellServiceRecord,
    SchedulingSnapshot,
    TransmissionProgress,
    UeServiceRecord,
)
from aerial_sls.traffic.results import FileResult, TrafficResults


def _pending_result() -> TrafficResults:
    file = FileResult(0, 0, 0.0, 0, 100, 0, 100, 0, 0, None, None, available_slot=0)
    tb = TransmissionProgress(
        HarqTransmissionId(0, 0, 0), ((0, 100),), outcome="retry", next_retry_slot=4
    )
    return TrafficResults(
        ((file,),), (0.002,), (SchedulingSnapshot(transmissions=(tb,)),), (0.001,)
    )


def test_combine_preserves_known_timing_and_leaves_missing_timing_unknown() -> None:
    known = _pending_result()
    unknown = replace(known, slot_durations=())
    combined = TrafficResults.combine((known, unknown, known))
    assert combined.slot_durations == (0.001, None, 0.001)
    assert combined.report(trial=0) == combined.report(trial=2) == known.report()
    pending = combined.report(trial=1)["transmissions"][0]
    assert pending["next_retry_slot"] == 4
    assert pending["pending_state"] is None
    assert pending["tb_age_s"] is None
    assert known.report()["transmissions"][0]["pending_state"] == "retry_not_yet_due"
    assert known.report()["transmissions"][0]["tb_age_s"] == 0.002


@pytest.mark.parametrize("slot_durations", [(0,), (float("inf"),), (0.003,), (None, None)])
def test_optional_slot_timing_still_validates_known_values_and_alignment(
    slot_durations: tuple[int] | tuple[float] | tuple[None, None],
) -> None:
    with pytest.raises(ValueError):
        replace(_pending_result(), slot_durations=slot_durations)


@pytest.mark.parametrize("outcome", ["ack", "drop"])
def test_terminal_transmissions_have_no_outstanding_age(outcome: str) -> None:
    pending = _pending_result()
    delivered, discarded = (100, 0) if outcome == "ack" else (0, 100)
    file = replace(
        pending.files[0][0],
        in_flight_bits=0,
        delivered_bits=delivered,
        discarded_bits=discarded,
        completion_slot=0 if delivered else None,
        completion_time=0.001 if delivered else None,
    )
    assert pending.scheduling[0] is not None
    tb = replace(
        pending.scheduling[0].transmissions[0],
        outcome=outcome,
        next_retry_slot=None,
        last_tx_slot=0,
        attempts_sent=1,
    )
    terminal = replace(
        pending, files=((file,),), scheduling=(SchedulingSnapshot(transmissions=(tb,)),)
    )
    for duration in (0.002, 0.01):
        row = replace(terminal, trial_durations=(duration,)).report()["transmissions"][0]
        assert not row["pending"]
        assert row["tb_age_s"] is None
        assert row["pending_state"] is None
        assert row.keys() == pending.report()["transmissions"][0].keys()


def test_fifo_positions_follow_ingestion_order_and_exclude_in_flight_payload() -> None:
    files = (
        FileResult(9, 0, 0.0, 0, 100, 0, 100, 0, 0, None, None, available_slot=0),
        FileResult(7, 1, 0.0, 0, 30, 30, 0, 0, 0, None, None, available_slot=0),
        FileResult(2, 0, 0.0, 0, 100, 40, 60, 0, 0, None, None, available_slot=0),
        FileResult(8, 0, 0.0, 0, 100, 100, 0, 0, 0, None, None, available_slot=0),
        FileResult(1, 1, 0.0, 0, 20, 20, 0, 0, 0, None, None, available_slot=0),
    )
    result = TrafficResults((files,), (0.002,))
    for snapshots in ((), (None,), (SchedulingSnapshot(),)):
        rows = replace(result, scheduling=snapshots).report()["files"]
        assert [r["queued_ahead_bits"] for r in rows] == [0, 0, 0, 40, 30]
        assert [r["queued_state"] for r in rows] == [
            None,
            "at_queue_head",
            "at_queue_head",
            "waiting_behind_queued_payload",
            "waiting_behind_queued_payload",
        ]


def test_report_has_consistent_record_keys_and_explicit_missing_observations() -> None:
    files = tuple(
        FileResult(i, i, 0.0, 0, 100, 100, 0, 0, 0, None, None, available_slot=0) for i in range(2)
    )
    result = TrafficResults((files,), (0.002,), (SchedulingSnapshot(ues=(UeServiceRecord(0, 1),)),))
    report = result.report()
    assert set(report) == {
        "duration_s",
        "scheduling_observed",
        "totals",
        "files",
        "ues",
        "cells",
        "transmissions",
    }
    known, missing = report["ues"]
    assert known.keys() == missing.keys()
    assert report["files"][0].keys() == report["files"][1].keys()
    assert known["backlogged_dl_slots"] == 0
    assert known["waiting_reasons"] == {}
    assert missing["backlogged_dl_slots"] is None
    assert missing["waiting_reasons"] is None
    assert known["eligible_dl_slots"] is None
    assert known["cell_id"] == 1 and missing["cell_id"] is None
    assert missing["queued_bits"] == 100


def test_trial_index_accepts_numpy_integers_and_distinguishes_invalid_indices() -> None:
    result = _pending_result()
    assert result.report(trial=np.int64(0)) == result.report(trial=0)
    for index in (True, False, 0.5, "0"):
        with pytest.raises(TypeError):
            result.report(trial=index)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.
    for index in (-1, 1):
        with pytest.raises(IndexError):
            result.report(trial=index)


def test_cell_totals_do_not_assign_files_without_ue_observations() -> None:
    files = tuple(
        FileResult(i, i, 0.0, 0, 100, 100, 0, 0, 0, None, None, available_slot=0) for i in range(3)
    )
    snapshot = SchedulingSnapshot(
        ues=(UeServiceRecord(0, 1), UeServiceRecord(1, 0)),
        cells=tuple(CellServiceRecord(i) for i in range(3)),
    )
    report = TrafficResults((files,), (0.002,), (snapshot,)).report()
    assert report["totals"]["arrived_bits"] == 300
    assert [cell["arrived_bits"] for cell in report["cells"]] == [100, 100, 0]
    assert [file["cell_id"] for file in report["files"]] == [1, 0, None]
