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

"""Uplink feedback production does not require a payload runtime."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace
from typing import TypedDict, cast

import pytest
import torch

from aerial_sls.feedback.process import (
    CsiFeedbackReport,
    CsiSource,
    FeedbackProcess,
    SchedulerReport,
)
from aerial_sls.feedback.srs import generate_user_feedback_ul_batched
from aerial_sls.feedback.state import FeedbackState
from aerial_sls.phy.parameters import default_phy_params
from aerial_sls.runtime import RuntimeContext
from aerial_sls.sim import update_uplink_feedback
from aerial_sls.sim_params import SimParams


class _FeedbackInputs(TypedDict):
    h_serving: torch.Tensor
    serving_cell: torch.Tensor
    range_loss_ul: torch.Tensor
    tx_powers: torch.Tensor
    feedback_covariance: torch.Tensor
    feedback: FeedbackState


COMPLEX = torch.complex64
REAL = torch.float32

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    ),
]


def _report_values(report: CsiFeedbackReport) -> dict[str, torch.Tensor | str | int | None]:
    return {
        field.name: value.detach().clone() if isinstance(value, torch.Tensor) else value
        for field in fields(report)
        for value in [getattr(report, field.name)]
    }


def _assert_report_values(
    report: CsiFeedbackReport, expected: dict[str, torch.Tensor | str | int | None]
) -> None:
    for name, value in expected.items():
        actual = getattr(report, name)
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual, value, rtol=0, atol=0)
        else:
            assert actual == value


def _inputs(
    granularity: str = "prbg",
    max_rank: int = 2,
    source: CsiSource = "srs",
    runtime: RuntimeContext | None = None,
) -> tuple[SimParams, _FeedbackInputs]:
    runtime = RuntimeContext(device="cpu") if runtime is None else runtime
    p = SimpleNamespace(
        runtime=runtime,
        num_ues=2,
        num_tx=4,
        num_rx=2,
        num_prbgs=2,
        sched_alloc_size=1,
        max_ue_rank=2,
        freq_granularity=granularity,
        subcarrier_inds=torch.arange(1, 25),
        phy=default_phy_params(runtime=runtime),
        target_bler_pdsch=0.1,
        feedback_processes=(
            FeedbackProcess("csirs", 2, 5, 0, ("D",)),
            FeedbackProcess(source, max_rank, 5, 1, ("U",)),
        ),
    )
    channel = torch.zeros(2, 2, 2, 4, dtype=COMPLEX)
    channel[:, :, 0, 0] = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    channel[:, :, 1, 1] = 1.0
    if granularity == "subcarrier":
        channel = torch.cat(
            (torch.full_like(channel[:, :1], 99), channel.repeat_interleave(12, dim=1)),
            dim=1,
        )
    inputs: _FeedbackInputs = {
        "h_serving": channel,
        "serving_cell": torch.tensor([1, 0]),
        "range_loss_ul": torch.tensor([[90.0, -6.0], [-3.0, 80.0]], dtype=REAL),
        "tx_powers": torch.tensor([3.0, 6.0], dtype=REAL),
        "feedback_covariance": torch.tensor([[2.0, 4.0], [1.0, 2.0]], dtype=REAL),
        "feedback": FeedbackState(occasion_slots={"csirs": [], source: []}),
    }
    return cast(SimParams, p), inputs


@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
@pytest.mark.parametrize("source", ["srs", "perfect"])
@pytest.mark.parametrize("max_rank", [1, 2])
def test_feedback_without_payload_preserves_layers_and_reciprocity(
    granularity: str, source: CsiSource, max_rank: int
) -> None:
    p, inputs = _inputs(granularity, max_rank, source)
    locked = torch.ones(2, 2, dtype=torch.long) if max_rank == 1 else torch.tensor([[1, 2], [2, 1]])
    before_rng = torch.get_rng_state()

    update_uplink_feedback(p, slot=1, locked_rank=locked, **inputs)

    report = inputs["feedback"].reports[source]
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert report.source == source
    assert report.measured_direction == "ul"
    assert report.updated_slot == 1
    assert report.channel_estimate is None
    assert report.reported_precoder is None
    assert report.effective_channel is None
    assert report.singular_channel is not None
    assert report.singular_channel.dtype == COMPLEX
    assert report.singular_channel.device == inputs["h_serving"].device
    assert report.reported_sinr is not None
    assert report.reported_sinr.dtype == REAL
    assert torch.equal(report.reported_rank, locked)
    assert inputs["feedback"].occasion_slots == {"csirs": [], source: [1]}

    expected_values = torch.tensor([[[[2.0, 3.0]], [[1.0, 1.0]]], [[[4.0, 5.0]], [[1.0, 1.0]]]])
    torch.testing.assert_close(report.singular_values, expected_values)
    covariance = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=REAL)
    expected_sinr = (
        expected_values.square() / covariance[:, None, None, :] / locked[:, None, None, :]
    )
    expected_sinr[:, 1, 0, :] *= locked == 2
    torch.testing.assert_close(report.reported_sinr, expected_sinr)

    downlink = SchedulerReport.from_report(report, direction="dl")
    assert downlink.reported_sinr is None
    assert downlink.reported_precoder.shape == (2, 4, 2, 1, 2)
    torch.testing.assert_close(
        downlink.reported_precoder.norm(dim=1), torch.ones_like(expected_values)
    )
    assert downlink.effective_channel is not None
    torch.testing.assert_close(downlink.effective_channel.norm(dim=1), expected_values)


def test_feedback_without_rank_lock_obeys_source_rank_cap() -> None:
    p, inputs = _inputs(max_rank=1)

    update_uplink_feedback(p, slot=1, **inputs)

    report = inputs["feedback"].reports["srs"]
    assert torch.equal(report.reported_rank, torch.ones(2, 2, dtype=torch.long))
    assert report.reported_sinr is not None
    assert torch.count_nonzero(report.reported_sinr[:, 1]) == 0
    assert report.singular_values is not None
    assert torch.all(report.singular_values[:, 1] > 0)
    assert report.singular_channel is not None
    assert torch.all(report.singular_channel[:, :, 1].norm(dim=1) > 0)


@pytest.mark.parametrize("device", _DEVICES)
def test_identical_measurements_reproduce_every_report_field_without_consuming_rng(
    device: str,
) -> None:
    with torch.device(device):
        p, inputs = _inputs(runtime=RuntimeContext(device=device))
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None

    update_uplink_feedback(p, slot=1, **inputs)
    first = inputs["feedback"].reports["srs"]
    expected = _report_values(first)
    inputs["feedback"] = FeedbackState()

    update_uplink_feedback(p, slot=1, **inputs)

    repeated = inputs["feedback"].reports["srs"]
    assert repeated is not first
    _assert_report_values(repeated, expected)
    assert repeated.channel_estimate is None
    assert repeated.reported_precoder is None
    assert repeated.effective_channel is None
    for value in expected.values():
        if isinstance(value, torch.Tensor):
            assert value.device.type == device
            assert torch.isfinite(value).all()
            if value.is_complex():
                assert value.dtype == torch.complex64
            elif value.is_floating_point():
                assert value.dtype == torch.float32
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    if cuda_rng is not None:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)


@pytest.mark.parametrize("device", _DEVICES)
def test_feedback_updates_only_due_processes_and_retains_previous_reports(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    with torch.device(device):
        p, inputs = _inputs(max_rank=1, runtime=RuntimeContext(device=device))
    update_uplink_feedback(p, slot=1, **inputs)
    first = inputs["feedback"].reports["srs"]
    original_values = _report_values(first)

    with monkeypatch.context() as patch:

        def unexpected_generation(*args: object, **kwargs: object) -> None:
            pytest.fail("feedback generated outside its configured U-slot occasion")

        patch.setattr("aerial_sls.sim.generate_user_feedback_ul_batched", unexpected_generation)
        for slot in (2, 5):
            update_uplink_feedback(p, slot=slot, **inputs)

    assert inputs["feedback"].reports["srs"] is first
    assert inputs["feedback"].occasion_slots == {"csirs": [], "srs": [1]}

    # Change beam directions as well as gains to expose reused report buffers.
    inputs["h_serving"] = 2 * inputs["h_serving"].flip(-2).roll(1, dims=-1)
    update_uplink_feedback(p, slot=6, **inputs)

    second = inputs["feedback"].reports["srs"]
    assert second.updated_slot == 6
    assert first.updated_slot == 1
    assert inputs["feedback"].occasion_slots == {"csirs": [], "srs": [1, 6]}
    assert first.singular_values is not None
    torch.testing.assert_close(second.singular_values, 2 * first.singular_values)
    assert first.singular_vectors is not None
    assert second.singular_vectors is not None
    assert not torch.equal(second.singular_vectors, first.singular_vectors)
    _assert_report_values(first, original_values)


def test_failed_feedback_generation_does_not_record_an_occasion() -> None:
    p, inputs = _inputs()
    update_uplink_feedback(p, slot=1, **inputs)
    first = inputs["feedback"].reports["srs"]
    inputs["feedback_covariance"].zero_()

    with pytest.raises(ValueError, match="positive and finite"):
        update_uplink_feedback(p, slot=6, **inputs)

    assert inputs["feedback"].reports["srs"] is first
    assert inputs["feedback"].occasion_slots == {"csirs": [], "srs": [1]}


@pytest.mark.parametrize("failed_sources", [("srs",), ("perfect",), ("srs", "perfect")])
def test_multisource_feedback_preserves_successes_after_generation_failure(
    monkeypatch: pytest.MonkeyPatch, failed_sources: tuple[str] | tuple[str, str]
) -> None:
    p, inputs = _inputs(max_rank=1)
    p.feedback_processes += (FeedbackProcess("perfect", 1, 5, 1, ("U",)),)
    inputs["feedback"].occasion_slots["perfect"] = []
    update_uplink_feedback(p, slot=1, **inputs)
    previous = inputs["feedback"].reports.copy()
    inputs["h_serving"] = inputs["h_serving"] * 2
    failures = {source: ValueError(f"{source} feedback failed") for source in failed_sources}
    attempted = []

    def generate(
        params: SimParams,
        range_loss: torch.Tensor,
        h_fd: torch.Tensor,
        covariance: torch.Tensor,
        locked_rank: torch.Tensor | None = None,
        *,
        workspace_bytes: int = 256 << 20,
        slot: int = -1,
        source: CsiSource = "srs",
        max_rank: int | None = None,
    ) -> CsiFeedbackReport:
        attempted.append(source)
        if source in failures:
            raise failures[source]
        return generate_user_feedback_ul_batched(
            params,
            range_loss,
            h_fd,
            covariance,
            locked_rank,
            workspace_bytes=workspace_bytes,
            slot=slot,
            source=source,
            max_rank=max_rank,
        )

    monkeypatch.setattr("aerial_sls.sim.generate_user_feedback_ul_batched", generate)
    exception_type = ValueError if len(failures) == 1 else ExceptionGroup
    with pytest.raises(exception_type) as caught:
        update_uplink_feedback(p, slot=6, **inputs)

    if len(failures) == 1:
        assert caught.value is failures[failed_sources[0]]
    else:
        assert isinstance(caught.value, ExceptionGroup)
        assert caught.value.exceptions == tuple(failures.values())
    assert attempted == ["srs", "perfect"]
    assert inputs["feedback"].occasion_slots["csirs"] == []
    for source in ("srs", "perfect"):
        old = previous[source]
        report = inputs["feedback"].reports[source]
        if source in failures:
            assert report is previous[source]
            assert report.updated_slot == 1
            assert inputs["feedback"].occasion_slots[source] == [1]
        else:
            assert report is not previous[source]
            assert report.updated_slot == 6
            assert inputs["feedback"].occasion_slots[source] == [1, 6]
            assert old.singular_values is not None
            torch.testing.assert_close(report.singular_values, 2 * old.singular_values)
            assert old.reported_sinr is not None
            torch.testing.assert_close(report.reported_sinr, 4 * old.reported_sinr)


def test_multisource_feedback_updates_every_due_source() -> None:
    p, inputs = _inputs(max_rank=1)
    p.feedback_processes += (FeedbackProcess("perfect", 1, 5, 1, ("U",)),)
    inputs["feedback"].occasion_slots["perfect"] = []
    update_uplink_feedback(p, slot=1, **inputs)
    previous = inputs["feedback"].reports.copy()
    inputs["h_serving"] = inputs["h_serving"] * 2

    update_uplink_feedback(p, slot=6, **inputs)

    assert inputs["feedback"].occasion_slots == {"csirs": [], "srs": [1, 6], "perfect": [1, 6]}
    for source in ("srs", "perfect"):
        old = previous[source]
        report = inputs["feedback"].reports[source]
        assert report is not previous[source]
        assert report.updated_slot == 6
        assert old.singular_values is not None
        torch.testing.assert_close(report.singular_values, 2 * old.singular_values)
        assert old.reported_sinr is not None
        torch.testing.assert_close(report.reported_sinr, 4 * old.reported_sinr)


def test_feedback_creates_history_only_for_successful_updates() -> None:
    p, inputs = _inputs()
    inputs["feedback"] = FeedbackState()
    covariance = inputs["feedback_covariance"].clone()
    inputs["feedback_covariance"].zero_()

    with pytest.raises(ValueError, match="positive and finite"):
        update_uplink_feedback(p, slot=1, **inputs)

    assert inputs["feedback"].reports == {}
    assert inputs["feedback"].occasion_slots == {}

    inputs["feedback_covariance"] = covariance
    update_uplink_feedback(p, slot=6, **inputs)

    assert set(inputs["feedback"].reports) == {"srs"}
    assert inputs["feedback"].occasion_slots == {"srs": [6]}
