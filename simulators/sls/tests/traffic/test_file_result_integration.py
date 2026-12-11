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

"""Directional results expose file outcomes from the actual downlink runtime."""

from __future__ import annotations

import pytest

from ._baseline_runtime import _run_files as _run_baseline
from .test_greedy_fdd import _run_files as _run_fdd
from .test_greedy_tdd import _run_files as _run_tdd


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_public_fdd_results_preserve_out_of_order_file_completion(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    results, runtime, _, _ = _run_fdd(
        monkeypatch,
        [(0, 37), (1, 43), (5, 59)],
        mode=mode,
        nack=lambda entry: entry.slot == 0,
    )
    assert results.downlink is not None
    traffic = results.downlink.traffic
    duration = results.slot_duration
    assert results.traffic is traffic
    assert traffic is not None
    assert [file.completion_slot for file in traffic.files[0]] == [4, 1, 5]
    assert traffic.completion_latencies() == pytest.approx((5 * duration, duration, duration))
    assert traffic.summary()["completed_files"] == 3
    assert traffic.summary()["delivered_bits"] == results.user_tbs.sum() == 139
    assert traffic.delivered_payload_throughput() == pytest.approx(139 / results.total_time)
    assert traffic.completed_file_goodput() == pytest.approx(139 / results.total_time)
    assert runtime.ue_latency_slots is runtime.ue_tx_tbs is None


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
def test_public_fdd_results_separate_loss_from_outstanding_payload(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    results, _, _, _ = _run_fdd(monkeypatch, [(0, 31)], mode=mode, slots=3, nack=lambda entry: True)
    assert results.downlink is not None
    traffic = results.downlink.traffic
    assert traffic is not None
    file = traffic.files[0][0]
    assert file.outcome == ("failed" if mode == "off" else "unfinished")
    assert file.discarded_bits == (31 if mode == "off" else 0)
    assert file.in_flight_bits == (0 if mode == "off" else 31)
    assert file.completion_slot is file.completion_time is file.latency is None
    assert traffic.completion_latencies() == ()
    assert traffic.summary()["arrived_files"] == 1
    assert traffic.delivered_payload_throughput() == 0
    assert traffic.completed_file_goodput() == 0


def test_public_tdd_results_include_non_downlink_tail_arrivals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, _, _, _, _ = _run_tdd(
        monkeypatch,
        [(0, 3.25, 19), (0, 4.75, 29), (0, 7.5, 37), (0, 8.25, 43)],
        slots=10,
        srs=False,
    )
    assert results.downlink is not None
    traffic = results.downlink.traffic
    duration = results.slot_duration
    assert traffic is not None
    assert [file.outcome for file in traffic.files[0]] == [
        "completed",
        "completed",
        "unfinished",
        "unfinished",
    ]
    assert traffic.completion_latencies() == pytest.approx((2.75 * duration, 1.25 * duration))
    assert traffic.outstanding_ages() == pytest.approx((2.5 * duration, 1.75 * duration))
    summary = traffic.summary()
    assert summary["arrived_files"] == 4
    assert summary["queued_bits"] == 80
    assert summary["delivered_bits"] == results.user_tbs.sum() == 48
    assert traffic.delivered_payload_throughput() == pytest.approx(48 / (10 * duration))


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_public_baseline_results_project_restored_mu_payload(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    results, _, attempts, _ = _run_baseline(
        monkeypatch,
        [(0, 0, 401), (1, 0, 499)],
        mode=mode,
        slots=6,
        max_layers=2,
        nack=lambda meta, entry, identity: not meta.harq_retr,
    )
    assert results.downlink is not None
    traffic = results.downlink.traffic
    assert len(attempts) == 4
    assert traffic is not None
    assert [file.completion_slot for file in traffic.files[0]] == [5, 5]
    assert traffic.completion_latencies() == pytest.approx((results.total_time, results.total_time))
    assert traffic.summary()["arrived_bits"] == 900
    assert traffic.summary()["delivered_bits"] == results.user_tbs.sum() == 900
    assert traffic.outstanding_ages() == ()


def test_public_nfb_without_arrivals_still_returns_a_traffic_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, _, _, _ = _run_fdd(monkeypatch, [], slots=2)
    assert results.downlink is not None
    traffic = results.downlink.traffic
    assert traffic is not None
    assert traffic.files == ((),)
    assert traffic.trial_durations == (results.total_time,)
    assert traffic.summary()["arrived_files"] == 0
    assert traffic.summary()["completed_fraction"] is None
