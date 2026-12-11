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

"""Directional result contracts and wall-clock KPI semantics."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import pytest
import torch

from aerial_sls.results import (
    FeedbackStats,
    FileResult,
    LinkResults,
    RunMetadata,
    SchedulerStats,
    SimResults,
    TrafficResults,
    TrialStats,
)

_SLOTS = ("D", "D", "U", "S", "D", "U")


def _link(direction: Literal["dl", "ul"]) -> LinkResults:
    active = torch.tensor([slot == ("D" if direction == "dl" else "U") for slot in _SLOTS])
    return LinkResults(
        direction=direction,
        user_tbs=torch.tensor([[80.0]]),
        cell_tbs=torch.arange(1, 7, dtype=torch.float32).reshape(1, 1, 6) * 10,
        num_layers=torch.arange(1, 7, dtype=torch.float32).reshape(1, 1, 1, 6),
        num_ues=torch.tensor([[[[1.0, 2.0, 8.0, 8.0, 3.0, 8.0]]]]),
        active_slot_mask=active,
        serving_cell=torch.zeros(1, 1, dtype=torch.long),
    )


def _results(*, both: bool = False) -> SimResults:
    return SimResults(
        downlink=_link("dl"),
        uplink=_link("ul") if both else None,
        feedback=FeedbackStats({"csirs": (0, 4), "srs": (2, 5)}),
        metadata=RunMetadata(
            num_slots=len(_SLOTS),
            slot_duration=1.0,
            slot_types=_SLOTS,
            seed=17,
        ),
    )


def test_directional_metrics_mark_inactive_slots_missing() -> None:
    link = _results().downlink
    assert link is not None

    assert torch.isnan(link.cell_tbs[..., ~link.active_slot_mask]).all()
    assert not torch.isnan(link.cell_tbs[..., link.active_slot_mask]).any()


def test_throughput_uses_wall_clock_and_slot_rate_uses_active_slots() -> None:
    link = _results().downlink
    assert link is not None

    assert link.cell_throughput().item() == pytest.approx(80.0 / 6.0)
    active_rates = link.cell_rate_per_active_slot()
    assert active_rates is not None
    assert active_rates.tolist() == pytest.approx([10.0, 20.0, 50.0])
    assert link.num_active_slots == 3
    assert link.duty_cycle == pytest.approx(0.5)


def test_scheduled_ue_average_counts_ues_per_cell_not_nonempty_allocations() -> None:
    link = _results().downlink
    assert link is not None

    assert link.mean_scheduled_ues_per_cell(since_slot=1) == pytest.approx(2.0)


def test_bidirectional_flat_access_is_rejected() -> None:
    results = _results(both=True)

    with pytest.raises(ValueError, match=r"results\.downlink.*results\.uplink"):
        results.cell_throughput()
    assert results.downlink is not None
    assert results.downlink.cell_throughput().numel() == 1
    assert results.uplink is not None
    assert results.uplink.cell_throughput().numel() == 1


def test_feedback_occasions_are_detached() -> None:
    slots = [1, 3]
    feedback = FeedbackStats({"srs": slots})  # ty: ignore[invalid-argument-type]  # Constructor normalizes lists into the stored tuples.
    slots.append(5)

    assert feedback.occasion_slots == {"srs": (1, 3)}


def test_zero_active_direction_has_clear_summary_error() -> None:
    slots = ("D", "D")
    link = LinkResults(
        direction="ul",
        user_tbs=torch.zeros(1, 1),
        cell_tbs=torch.zeros(1, 1, 2),
        num_layers=torch.zeros(1, 1, 1, 2),
        num_ues=torch.zeros(1, 1, 1, 2),
        active_slot_mask=torch.zeros(2, dtype=torch.bool),
    )
    results = SimResults(
        uplink=link,
        metadata=RunMetadata(num_slots=2, slot_duration=1.0, slot_types=slots),
    )

    assert results.cell_throughput().item() == 0.0
    with pytest.raises(ValueError, match="allocates no slot"):
        results.summary()


def test_metadata_requires_exact_wall_clock_sequence() -> None:
    with pytest.raises(ValueError, match="one entry per"):
        RunMetadata(num_slots=2, slot_duration=1.0, slot_types=("D",))


def test_link_rejects_incoherent_metric_axes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        LinkResults(
            direction="dl",
            user_tbs=torch.zeros(1, 2),
            cell_tbs=torch.zeros(1, 1, 2),
            num_layers=torch.zeros(1, 1, 1, 2),
            num_ues=torch.zeros(1, 2, 1, 2),
            active_slot_mask=torch.ones(2, dtype=torch.bool),
        )


def test_link_rejects_incoherent_scheduler_axes() -> None:
    with pytest.raises(ValueError, match="scheduler.pf_weights"):
        LinkResults(
            direction="dl",
            user_tbs=torch.zeros(1, 2),
            cell_tbs=torch.zeros(1, 1, 2),
            num_layers=torch.zeros(1, 1, 1, 2),
            num_ues=torch.zeros(1, 1, 1, 2),
            active_slot_mask=torch.ones(2, dtype=torch.bool),
            scheduler=SchedulerStats(
                pf_weights=torch.zeros(3, 2),
                ues_scheduled=torch.zeros(1, 2),
                olla_offset=torch.zeros(2),
            ),
        )


def test_link_accepts_final_olla_state_for_each_ue_and_width_position() -> None:
    link = LinkResults(
        direction="dl",
        user_tbs=torch.zeros(1, 3),
        cell_tbs=torch.zeros(1, 1, 2),
        num_layers=torch.zeros(1, 1, 1, 2),
        num_ues=torch.zeros(1, 1, 1, 2),
        active_slot_mask=torch.ones(2, dtype=torch.bool),
        scheduler=SchedulerStats(
            pf_weights=torch.zeros(3, 2),
            ues_scheduled=torch.zeros(1, 2),
            olla_offset=torch.ones(3, 2),
        ),
    )

    assert link.scheduler is not None
    assert link.scheduler.olla_offset.shape == (3, 2)


def test_link_rejects_final_olla_state_for_the_wrong_number_of_ues() -> None:
    with pytest.raises(ValueError, match="scheduler.olla_offset"):
        LinkResults(
            direction="dl",
            user_tbs=torch.zeros(1, 3),
            cell_tbs=torch.zeros(1, 1, 2),
            num_layers=torch.zeros(1, 1, 1, 2),
            num_ues=torch.zeros(1, 1, 1, 2),
            active_slot_mask=torch.ones(2, dtype=torch.bool),
            scheduler=SchedulerStats(
                pf_weights=torch.zeros(3, 2),
                ues_scheduled=torch.zeros(1, 2),
                olla_offset=torch.ones(2, 2),
            ),
        )


def test_link_cannot_be_rebound_to_a_different_time_base() -> None:
    link = _link("dl")
    SimResults(
        downlink=link,
        metadata=RunMetadata(num_slots=6, slot_duration=1.0, slot_types=_SLOTS),
    )

    with pytest.raises(ValueError, match="different run metadata"):
        SimResults(
            downlink=link,
            metadata=RunMetadata(num_slots=6, slot_duration=2.0, slot_types=_SLOTS),
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            {"metadata": RunMetadata(1, 1.0, ("D",))},
            "cannot mix directional and flat SimResults arguments",
        ),
        ({}, "flat SimResults requires all four result tensors"),
        (
            {
                "cell_tbs": torch.zeros(1, 1, 1),
                "num_layers": torch.zeros(1, 1, 1, 1),
                "num_ues": torch.zeros(1, 1, 1, 1),
            },
            "flat SimResults requires slot_duration and num_slots",
        ),
    ],
)
def test_legacy_result_validation_preserves_error_precedence(
    arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(TypeError, match=f"^{message}$"):
        SimResults(user_tbs=torch.zeros(1, 1), **arguments)


@pytest.mark.parametrize("direction, slot_type", [("dl", "D"), ("ul", "U")])
@pytest.mark.parametrize("arguments", [{}, {"slot_types": None}])
def test_detailed_legacy_results_default_missing_slot_sequence(
    direction: Literal["dl", "ul"], slot_type: str, arguments: dict[str, Any]
) -> None:
    results = SimResults(
        user_tbs=torch.zeros(1, 1),
        cell_tbs=torch.zeros(1, 1, 2),
        num_layers=torch.zeros(1, 1, 1, 2),
        num_ues=torch.zeros(1, 1, 1, 2),
        slot_duration=0.001,
        num_slots=2,
        direction=direction,
        **arguments,
    )

    assert results.direction == direction
    assert results.slot_types == (slot_type, slot_type)
    link = results.downlink if direction == "dl" else results.uplink
    assert link is not None
    assert link.active_slot_mask.tolist() == [True, True]


@pytest.mark.parametrize("direction", ["dl", "ul"])
def test_detailed_legacy_results_reject_explicit_empty_slot_sequence(
    direction: Literal["dl", "ul"],
) -> None:
    with pytest.raises(
        ValueError, match="^cell_tbs must have 3 dimensions and a 0-slot trailing axis$"
    ):
        SimResults(
            user_tbs=torch.zeros(1, 1),
            cell_tbs=torch.zeros(1, 1, 2),
            num_layers=torch.zeros(1, 1, 1, 2),
            num_ues=torch.zeros(1, 1, 1, 2),
            slot_duration=0.001,
            num_slots=2,
            slot_types=(),
            direction=direction,
        )


def test_file_results_remain_directional_and_absent_when_untracked() -> None:
    results = _results(both=True)
    assert results.downlink is not None
    assert results.downlink.traffic is None
    assert results.uplink is not None
    assert results.uplink.traffic is None

    traffic = TrafficResults(files=((),), trial_durations=(6.0,))
    results = SimResults(
        downlink=replace(results.downlink, traffic=traffic),
        uplink=results.uplink,
        metadata=results.metadata,
    )

    assert results.downlink is not None
    assert results.downlink.traffic is traffic
    assert results.uplink is not None
    assert results.uplink.traffic is None
    with pytest.raises(ValueError, match=r"results\.downlink.*results\.uplink"):
        _ = results.traffic
    assert SimResults(downlink=results.downlink, metadata=results.metadata).traffic is traffic


@pytest.mark.parametrize("aggregated", [False, True])
def test_file_results_require_the_same_trial_count_as_link_metrics(aggregated: bool) -> None:
    link = _link("dl")
    values = (
        {
            "cell_tbs": torch.zeros(1, 1),
            "num_layers": torch.zeros(1, 1),
            "num_ues": torch.zeros(1, 1),
            "_aggregated": True,
        }
        if aggregated
        else {}
    )

    with pytest.raises(ValueError, match="traffic and user_tbs.*same trial"):
        replace(
            link,
            traffic=TrafficResults(files=((), ()), trial_durations=(6.0, 6.0)),
            **values,
        )


def test_file_result_durations_must_match_run_metadata() -> None:
    link = replace(
        _link("dl"),
        traffic=TrafficResults(files=((),), trial_durations=(5.0,)),
    )

    with pytest.raises(ValueError, match="traffic trial durations.*run metadata"):
        SimResults(
            downlink=link,
            metadata=RunMetadata(num_slots=6, slot_duration=1.0, slot_types=_SLOTS),
        )


def test_aggregated_links_preserve_ragged_file_rows_per_trial() -> None:
    file = FileResult(0, 0, 0.0, 0, 10, 10, 0, 0, 0, None, None, available_slot=0)
    traffic = TrafficResults(files=((file,), ()), trial_durations=(6.0, 6.0))
    link = LinkResults(
        direction="dl",
        user_tbs=torch.zeros(2, 1),
        cell_tbs=torch.zeros(2, 1),
        num_layers=torch.zeros(2, 1),
        num_ues=torch.zeros(2, 1),
        active_slot_mask=torch.tensor([slot == "D" for slot in _SLOTS]),
        traffic=traffic,
        _aggregated=True,
    )
    results = SimResults(
        downlink=link,
        metadata=RunMetadata(num_slots=6, slot_duration=1.0, slot_types=_SLOTS),
    )

    assert results.traffic is not None
    assert results.traffic.files == ((file,), ())
    assert results.traffic.trial_durations == (6.0, 6.0)


def test_trial_stats_rejects_traffic_from_multiple_trials() -> None:
    with pytest.raises(ValueError, match="TrialStats.traffic.*exactly one trial"):
        TrialStats(
            user_tbs=torch.zeros(1),
            cell_tbs=torch.zeros(1, 6),
            num_layers=torch.zeros(1, 1, 6),
            num_ues=torch.zeros(1, 1, 6),
            serving_cell=torch.zeros(1, dtype=torch.long),
            scheduled_tbs=torch.zeros(1),
            traffic=TrafficResults(files=((), ()), trial_durations=(6.0, 6.0)),
        )
