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

"""Service reports distinguish unresolved work from actual failed transmissions."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import replace
from typing import Any

import pytest
import torch

import aerial_sls as sls
from aerial_sls import engine, sim
from aerial_sls.receiver.receive_batch import _ProcessOutcome, _ProcMeta
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler, TimeDomainSchedOutput
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.results import TrafficResults

from ._baseline_runtime import _run_files


def test_report_counts_actual_retries_and_explains_deferrals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {}

    def set_slot(
        p: SimParams, runtime: DownlinkSlotRuntime, slot: int, captured: dict[str, Any]
    ) -> None:
        clock["slot"] = slot

    def unavailable(
        self: BaselinePfScheduler,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
    ) -> None:
        if clock["slot"] in (5, 6):
            result.policy_state.rank_estimates.effective_channel.zero_()

    results, captured, attempts, _ = _run_files(
        monkeypatch,
        [(0, 0, 401), (0, 5, 501)],
        mode="chase",
        slots=12,
        before_slot=set_slot,
        controlled_estimates=unavailable,
        nack=lambda meta, entry, identity: identity.initial_slot == 0,
    )
    assert results.downlink is not None
    traffic = results.downlink.traffic
    assert traffic is not None
    report = traffic.report()
    json.dumps(report, allow_nan=False)
    original = next(tb for tb in report["transmissions"] if tb["identity"]["initial_slot"] == 0)
    assert original["attempts_sent"] == 3
    assert original["retransmissions_sent"] == 2
    assert original["last_tx_slot"] == 11
    assert original["outcome"] == "drop"
    assert original["terminal_reason"] == "terminal_nack"
    assert original["deferred_dl_opportunities"] == 2
    assert original["due_dl_opportunities"] == 4
    assert original["max_due_wait_slots"] == 2
    assert original["deferral_reasons"] == {"invalid_retry_layout_or_estimate": 2}
    assert original["file_bits"] == ((0, 401),)
    assert len(attempts) == sum(tb["attempts_sent"] for tb in report["transmissions"])
    ue = next(u for u in report["ues"] if u["ue_id"] == captured["ues"][0])
    assert ue["waiting_reasons"] is not None
    assert ue["waiting_reasons"]["deferred_harq"] == 2
    assert ue["backlogged_dl_slots"] == 8
    assert report["totals"]["discarded_bits"] == 401
    assert (
        sum(cell["delivered_bits"] for cell in report["cells"])
        == report["totals"]["delivered_bits"]
    )
    assert all(cell["dl_slots"] == 8 for cell in report["cells"])
    for cell in report["cells"]:
        assert cell["dl_prb_utilization"] is not None
        assert 0 <= cell["dl_prb_utilization"] <= 1
    assert report["totals"]["arrived_bits"] == sum(
        report["totals"][name]
        for name in ("queued_bits", "in_flight_bits", "delivered_bits", "discarded_bits")
    )


def test_end_of_run_report_retains_due_date_and_fifo_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, captured, _, _ = _run_files(
        monkeypatch,
        [(0, 0, 401), (0, 1, 501), (0, 5, 601), (0, 5, 701)],
        mode="chase",
        slots=6,
        nack=lambda *args: True,
    )
    assert results.downlink is not None
    assert results.downlink.traffic is not None
    report = results.downlink.traffic.report()
    assert len(report["transmissions"]) == 2
    assert all(tb["pending_state"] == "retry_not_yet_due" for tb in report["transmissions"])
    assert all(
        tb["attempts_sent"] == 2 and tb["deferred_dl_opportunities"] == 0
        for tb in report["transmissions"]
    )
    assert [file["outcome"] for file in report["files"]] == ["unfinished"] * 4
    assert [file["queued_ahead_bits"] for file in report["files"]] == [0, 0, 0, 601]
    assert report["files"][0]["in_flight_state"] == "unresolved_harq"
    assert report["files"][3]["queued_state"] == "waiting_behind_queued_payload"
    assert report["files"][3]["ue_last_wait_reason"] == "harq_process_unavailable"
    ue = next(u for u in report["ues"] if u["ue_id"] == captured["ues"][0])
    assert ue["max_no_delivery_dl_slots"] == 4
    assert ue["last_delivery_slot"] is None
    assert report["files"][3]["outstanding_age_s"] == pytest.approx(0.0005)


def test_reporting_reused_processes_and_combined_trials_remain_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, _, attempts, _ = _run_files(monkeypatch, [(0, 0, 401), (0, 1, 501)], slots=2)
    assert results.downlink is not None
    traffic = results.downlink.traffic
    assert traffic is not None
    report = traffic.report()
    assert len(report["transmissions"]) == 2
    first, second = report["transmissions"]
    assert first["identity"]["process_id"] == second["identity"]["process_id"]
    assert first["identity"]["initial_slot"] != second["identity"]["initial_slot"]
    assert all(tb["attempts_sent"] == 1 and tb["outcome"] == "ack" for tb in (first, second))
    combined = TrafficResults.combine((traffic, traffic))
    assert combined.report(trial=0) == combined.report(trial=1) == report
    assert sum(tb["attempts_sent"] for tb in report["transmissions"]) == len(attempts)
    old = json.dumps(report, sort_keys=True)
    assert json.dumps(traffic.report(), sort_keys=True) == old
    assert not replace(traffic, scheduling=()).report()["scheduling_observed"]
    with pytest.raises(ValueError, match="align"):
        replace(combined, scheduling=traffic.scheduling)
    with pytest.raises(IndexError):
        combined.report(trial=-1)


def test_arrivals_after_last_downlink_slot_have_no_missed_opportunities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, captured, attempts, _ = _run_files(monkeypatch, [(0, 3, 401)], slots=5)
    assert results.downlink is not None
    assert results.downlink.traffic is not None
    report = results.downlink.traffic.report()
    ue = next(u for u in report["ues"] if u["ue_id"] == captured["ues"][0])
    assert not attempts
    assert ue["backlogged_dl_slots"] == 0
    assert ue["waiting_reasons"] == {}
    assert report["files"][0]["outstanding_age_s"] == pytest.approx(0.001)
    assert report["files"][0]["ue_last_wait_reason"] is None
    assert report["totals"]["queued_bits"] == 401
    assert all(c["dl_slots"] == 3 for c in report["cells"])


def test_observation_hooks_do_not_change_scheduling_or_reception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = []
    for enabled in (True, False):
        with monkeypatch.context() as patch:
            if not enabled:
                patch.setattr(sim, "prepare_file_scheduling", lambda *args, **kwargs: lambda: None)
                patch.setattr(sim, "finish_file_scheduling", lambda *args, **kwargs: None)
            result, _, _, _ = _run_files(
                patch,
                [(0, 0, 401), (1, 1, 501), (0, 5, 601)],
                mode="chase",
                slots=12,
                nack=lambda meta, entry, identity: meta.slot < 5,
            )
            runs.append(result.downlink)
    for owner in (lambda r: r, lambda r: r.scheduler):
        left, right = map(owner, runs)
        for field in dataclasses.fields(left):
            value = getattr(left, field.name)
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(
                    value, getattr(right, field.name), rtol=0, atol=0, equal_nan=True
                )
    assert runs[1] is not None
    assert runs[0] is not None
    assert runs[1].traffic is not None
    assert runs[0].traffic is not None
    assert runs[0].traffic.files == runs[1].traffic.files


@pytest.mark.parametrize("duplex", ["FDD", "TDD"])
def test_greedy_reports_actual_attempts_and_capacity_deferrals(
    monkeypatch: pytest.MonkeyPatch, duplex: str
) -> None:
    simulation = sls.Simulation(
        runtime=sls.RuntimeContext(device="cpu"),
        scene=sls.Scene(
            num_tiers=0, num_ues_cell=2, bs_ant=(2, 2), bs_subarray=(1, 1), ue_ant=(1, 1)
        ),
        channel=sls.Channel(backend="native"),
        csi=(sls.Csi(type="csirs", max_rank=1), sls.Csi(type="srs", max_rank=1)),
        scheduler=sls.Scheduler(algorithm="greedy", max_mu_ues=1, num_threads=1),
        traffic=sls.Traffic(model="nfb"),
        harq=sls.Harq(mode="chase", max_retx=1),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        # On this drop UEs 0 and 1 both attach to cell 0.
        sim=sls.SimConfig(
            duplex=duplex, tdd_pattern="DDDSU" if duplex == "TDD" else None, num_slots=8, seed=0
        ),
    )
    receive = sim._apply_procs
    attempts = []

    def arrivals(p: SimParams, generator: torch.Generator | None = None) -> ArrivalSchedule:
        return ArrivalSchedule(
            tuple(
                FileArrival(ue, ue, ue * p.slot_duration, ue, 1_000_000, available_slot=ue)
                for ue in range(2)
            ),
            p.num_slots,
        )

    def controlled_receive(
        metas: list[_ProcMeta], *args: Any, **kwargs: Any
    ) -> list[_ProcessOutcome]:
        attempts.extend((meta.ue, meta.slot, meta.harq_retr) for meta in metas)
        outcomes = receive(metas, *args, **kwargs)
        controlled = []
        for outcome in outcomes:
            nack = (outcome.harq.slot, outcome.harq.uu) in ((0, 0), (1, 1))
            controlled.append(
                replace(
                    outcome,
                    harq=replace(outcome.harq, is_harq=int(nack)),
                    olla=replace(outcome.olla, nack=nack) if outcome.olla else None,
                )
            )
        return controlled

    monkeypatch.setattr(engine, "ue_arrival", arrivals)
    monkeypatch.setattr(sim, "_apply_procs", controlled_receive)
    simulation.gen_drop(seed=1)
    assert simulation.drop is not None
    assert simulation.drop.serving_cell[:2].tolist() == [0, 0]
    result = simulation.run()
    assert result.downlink is not None
    assert result.downlink.traffic is not None
    report = result.downlink.traffic.report()
    json.dumps(report, allow_nan=False)
    assert sum(tb["attempts_sent"] for tb in report["transmissions"]) == len(attempts)
    assert sum(tb["retransmissions_sent"] for tb in report["transmissions"]) == sum(
        retry for _, _, retry in attempts
    )
    assert report["totals"]["arrived_bits"] == sum(
        report["totals"][key]
        for key in ("queued_bits", "in_flight_bits", "delivered_bits", "discarded_bits")
    )
    for cell in report["cells"]:
        assert cell["dl_prb_utilization"] is not None
        assert 0 <= cell["dl_prb_utilization"] <= 1
    if duplex == "TDD":
        deferred = next(
            tb
            for tb in report["transmissions"]
            if tb["identity"] == {"ue_id": 1, "process_id": 0, "initial_slot": 1}
        )
        assert deferred["deferral_reasons"] == {"resource_or_layer_constraints": 1}
        assert deferred["deferred_dl_opportunities"] == 1
        assert deferred["attempts_sent"] == 2
        assert deferred["last_tx_slot"] == 6
