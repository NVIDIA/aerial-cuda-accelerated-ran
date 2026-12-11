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

"""Finite baseline HARQ retains file payload until ACK or retry exhaustion."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from aerial_sls.scheduler.baseline.config import BaselineParameters
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler, TimeDomainSchedOutput
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.state import PF_AVERAGE_FLOOR

from ._baseline_runtime import _run_files


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_retry_only_final_bytes_and_new_tb_share_one_slot(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    results, captured, attempts, p = _run_files(
        monkeypatch,
        [(0, 0, 401), (0, 5, 501)],
        mode=mode,
        slots=6,
        nack=lambda meta, entry, identity: meta.slot == 0,
    )
    ue = captured["ues"][0]
    initial = attempts[0]
    assert initial["entry"].payload_bits == 401 < initial["entry"].coded_tbs
    assert [attempt["meta"].slot for attempt in attempts] == [0, 5, 5]
    for slot in (0, 1, 2):
        snapshot = captured["snapshots"][slot]
        assert snapshot["queued"][ue] == 0
        assert snapshot["balance"].in_flight_bits == 401
        assert snapshot["active"][ue]
        assert snapshot["files"][0].completion_slot is None
        assert not snapshot["user_tbs"].any()
        assert snapshot["pf"][ue] == PF_AVERAGE_FLOOR
    retry = next(attempt for attempt in attempts[1:] if attempt["meta"].harq_retr)
    new = next(attempt for attempt in attempts[1:] if not attempt["meta"].harq_retr)
    assert retry["identity"] == initial["identity"]
    assert retry["payload"] == initial["payload"]
    assert retry["entry"].coded_tbs == initial["entry"].coded_tbs
    assert retry["entry"].mcs_ue == initial["entry"].mcs_ue
    assert retry["meta"].physical_prbs == initial["meta"].physical_prbs
    assert retry["meta"].stored_sinr is not None
    assert new["identity"].initial_slot == 5
    assert new["identity"].process_id != initial["identity"].process_id
    assert new["entry"].payload_bits == 501
    final = captured["snapshots"][5]
    assert [file.completion_slot for file in final["files"]] == [5, 5]
    assert final["balance"].delivered_bits == 902
    assert final["balance"].queued_bits == final["balance"].in_flight_bits == 0
    assert not final["active"].any()
    assert not final["occupied"].any()
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == 902
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    assert float(final["pf"][ue]) == pytest.approx(902 / p.scheduler.parameters.pf_window_slots)


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_two_pending_processes_keep_separate_file_associations(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _, captured, attempts, p = _run_files(
        monkeypatch,
        [(0, 0, 401), (0, 1, 501), (0, 5, 601)],
        mode=mode,
        slots=6,
        nack=lambda meta, entry, identity: meta.slot < 5,
    )
    ue = captured["ues"][0]
    initials = [attempt for attempt in attempts if not attempt["meta"].harq_retr]
    retries = [attempt for attempt in attempts if attempt["meta"].harq_retr]
    assert [attempt["meta"].slot for attempt in initials] == [0, 1]
    assert [attempt["meta"].slot for attempt in retries] == [5, 5]
    assert len({attempt["identity"].process_id for attempt in initials}) == 2
    assert captured["snapshots"][2]["balance"].in_flight_bits == 902
    assert captured["snapshots"][2]["occupied"][ue].sum() == 2
    assert {attempt["identity"] for attempt in retries} == {
        attempt["identity"] for attempt in initials
    }
    for retry in retries:
        original = next(item for item in initials if item["identity"] == retry["identity"])
        assert retry["payload"] == original["payload"]
        assert retry["entry"].coded_tbs == original["entry"].coded_tbs
    final = captured["snapshots"][5]
    assert final["balance"].delivered_bits == 902
    assert final["balance"].queued_bits == 601
    assert final["balance"].in_flight_bits == 0
    assert final["queued"][ue] == 601
    assert final["active"][ue]
    assert [file.completion_slot for file in final["files"]] == [5, 5, None]
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    assert float(final["pf"][ue]) == pytest.approx(902 / p.scheduler.parameters.pf_window_slots)


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_deferred_retry_preserves_payload_and_combining_until_actual_send(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    clock = {}

    def current_slot(
        p: SimParams, runtime: DownlinkSlotRuntime, slot: int, captured: dict[str, Any]
    ) -> None:
        clock["slot"] = slot

    def unusable_retry_beam(
        self: BaselinePfScheduler,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
    ) -> None:
        if clock["slot"] in (5, 6):
            result.policy_state.rank_estimates.effective_channel.zero_()

    results, captured, attempts, _ = _run_files(
        monkeypatch,
        [(0, 0, 401)],
        mode=mode,
        slots=12,
        controlled_estimates=unusable_retry_beam,
        before_slot=current_slot,
        nack=lambda meta, entry, identity: True,
    )
    assert [attempt["meta"].slot for attempt in attempts] == [0, 7, 11]
    initial = attempts[0]
    ue, process = initial["identity"].ue_id, initial["identity"].process_id
    for slot in (5, 6):
        before, deferred = captured["snapshots"][2], captured["snapshots"][slot]
        assert deferred["balance"].in_flight_bits == 401
        assert deferred["balance"].delivered_bits == deferred["balance"].discarded_bits == 0
        for name in ("num_attempts", "retry_slots", "sinr", "sinr_rows", "sinr_cols"):
            torch.testing.assert_close(deferred[name][ue, process], before[name][ue, process])
        assert deferred["files"][0].completion_slot is None
        assert deferred["active"][ue]
    assert all(attempt["identity"] == initial["identity"] for attempt in attempts)
    assert all(attempt["payload"] == initial["payload"] for attempt in attempts)
    after_retry = captured["snapshots"][7]
    assert after_retry["retry_slots"][ue, process].tolist() == [7, 11]
    assert after_retry["num_attempts"][ue, process] == 2
    if mode == "ir":
        assert after_retry["sinr_cols"][ue, process] == 2
    else:
        assert after_retry["sinr_cols"][ue, process] == 1
    final = captured["snapshots"][11]
    assert final["balance"].discarded_bits == 401
    assert final["balance"].queued_bits == final["balance"].in_flight_bits == 0
    assert final["files"][0].completion_slot is None
    assert not final["occupied"].any()
    assert not final["active"].any()
    assert results.downlink is not None
    assert not results.downlink.user_tbs.any()
    assert (final["pf"] == PF_AVERAGE_FLOOR).all()


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("terminal_failure", [False, True])
def test_cqi_drop_preserves_retry_and_file_progress(
    monkeypatch: pytest.MonkeyPatch, terminal_failure: bool, mode: str
) -> None:
    clock = {}

    def current_slot(
        p: SimParams, runtime: DownlinkSlotRuntime, slot: int, captured: dict[str, Any]
    ) -> None:
        clock["slot"] = slot

    def degraded_channel(
        self: BaselinePfScheduler,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
    ) -> None:
        if 0 < clock["slot"] < 21:
            result.policy_state.rank_estimates.effective_channel.mul_(1e-3)

    results, captured, attempts, _ = _run_files(
        monkeypatch,
        [(0, 0, 401), (0, 5, 501)],
        mode=mode,
        max_retx=4,
        slots=22,
        before_slot=current_slot,
        controlled_estimates=degraded_channel,
        nack=lambda meta, entry, identity: (
            identity.initial_slot == 0 and (terminal_failure or meta.slot == 0)
        ),
    )
    first = attempts[0]
    retries = [a for a in attempts if a["identity"] == first["identity"]]
    assert [a["meta"].slot for a in retries] == ([0, 5, 10, 15, 20] if terminal_failure else [0, 5])
    assert all(a["payload"] == first["payload"] for a in retries)
    assert all(a["entry"].mcs_ue == first["entry"].mcs_ue for a in retries)
    assert [a["entry"].n_attempts for a in retries] == list(range(len(retries)))
    assert captured["snapshots"][5]["queued"][first["identity"].ue_id] == 501
    final = captured["snapshots"][21]
    assert not final["occupied"].any()
    assert final["balance"].queued_bits == final["balance"].in_flight_bits == 0
    assert final["balance"].discarded_bits == (401 if terminal_failure else 0)
    assert final["balance"].delivered_bits == (501 if terminal_failure else 902)
    assert final["files"][1].completion_slot == 21
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == final["balance"].delivered_bits
