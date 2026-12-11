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

from dataclasses import FrozenInstanceError, replace

import pytest

from aerial_sls import Csi, Scheduler, SimConfig, Simulation
from aerial_sls.feedback.process import (
    FeedbackProcess,
    normalize_csi_processes,
)
from aerial_sls.runtime import RuntimeContext

_FRAME = tuple("DDDSUUDDDD")


def test_process_resolves_period_and_default_offset() -> None:
    process = FeedbackProcess.from_config(
        Csi(type="csirs", availability_rate_ms=5),
        slot_duration=5e-4,
        frame=_FRAME,
    )
    assert process.period_slots == 10
    assert process.offset_slots == 0
    assert process.is_due(0, "D")
    assert process.is_due(10, "D")
    assert not process.is_due(10, "U")
    assert not process.is_due(11, "D")


def test_incompatible_occasion_is_rejected() -> None:
    with pytest.raises(ValueError, match="incompatible slot type"):
        FeedbackProcess.from_config(
            Csi(type="srs", availability_rate_ms=5, offset_slots=0),
            slot_duration=5e-4,
            frame=_FRAME,
        )


@pytest.mark.parametrize("period_ms", [0.25, 0.75])
def test_period_must_resolve_to_whole_slots(period_ms: float) -> None:
    error = NotImplementedError if period_ms < 0.5 else ValueError
    with pytest.raises(error):
        FeedbackProcess.from_config(
            Csi(availability_rate_ms=period_ms),
            slot_duration=5e-4,
            frame=_FRAME,
        )


def test_default_offset_searches_for_a_schedulable_phase() -> None:
    process = FeedbackProcess.from_config(
        Csi(type="srs", availability_rate_ms=1),
        slot_duration=5e-4,
        frame=tuple("USUDUUUUUU"),
    )
    assert process.offset_slots == 0


def test_explicit_offset_is_normalized_to_the_period() -> None:
    process = FeedbackProcess.from_config(
        Csi(type="csirs", availability_rate_ms=5, offset_slots=12),
        slot_duration=5e-4,
        frame=_FRAME,
    )

    assert process.offset_slots == 2
    assert process.is_due(2, "D")
    assert process.is_due(12, "D")


def test_unschedulable_periodic_phase_is_rejected() -> None:
    with pytest.raises(ValueError, match="no schedulable slot phase"):
        FeedbackProcess.from_config(
            Csi(type="srs", availability_rate_ms=0.5),
            slot_duration=5e-4,
            frame=tuple("UD"),
        )


def test_large_period_has_bounded_cycle_validation() -> None:
    process = FeedbackProcess.from_config(
        Csi(type="csirs", availability_rate_ms=500_000_000),
        slot_duration=5e-4,
        frame=tuple("DDDDDDDDDD"),
    )
    assert process.period_slots == 1_000_000_000


def test_process_is_immutable() -> None:
    process = FeedbackProcess.from_config(Csi(), slot_duration=5e-4, frame=_FRAME)
    with pytest.raises(FrozenInstanceError):
        process.offset_slots = 2  # ty: ignore[invalid-assignment] - Exercise frozen field protection.


def test_simulation_resolves_feedback_process() -> None:
    params = Simulation(
        runtime=RuntimeContext(device="cpu"),
        csi=Csi(type="srs", availability_rate_ms=10),
        sim=SimConfig(duplex="TDD", direction="ul", tdd_pattern="DDDSUUDDDD"),
    ).build_params(1)
    assert len(params.feedback_processes) == 1
    assert params.feedback_processes[0].source == "srs"
    assert params.feedback_processes[0].period_slots == 20


def test_simulation_resolves_independent_feedback_processes() -> None:
    params = Simulation(
        runtime=RuntimeContext(device="cpu"),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        sim=SimConfig(duplex="TDD", direction="both", tdd_pattern="DDDSUUDDDD"),
    ).build_params(1)

    assert [process.source for process in params.feedback_processes] == ["csirs", "srs"]
    assert params.dl_report_source == "csirs"
    assert params.ul_report_source == "srs"


@pytest.mark.parametrize(
    ("duplex", "direction", "sources", "required"),
    [
        ("FDD", "dl", ("csirs",), False),
        ("FDD", "dl", ("csirs", "srs"), False),
        ("FDD", "ul", ("srs",), True),
        ("FDD", "ul", ("perfect",), True),
        ("TDD", "dl", ("csirs",), False),
        ("TDD", "dl", ("perfect",), False),
        ("TDD", "dl", ("csirs", "srs"), True),
        ("TDD", "ul", ("srs",), True),
        ("TDD", "ul", ("perfect",), True),
        ("TDD", "both", ("csirs", "srs"), True),
        ("TDD", "both", ("perfect",), True),
    ],
)
def test_uplink_measurements_follow_payload_and_tdd_srs(
    duplex: str, direction: str, sources: tuple[str] | tuple[str, str], required: bool
) -> None:
    params = Simulation(
        runtime=RuntimeContext(device="cpu"),
        csi=tuple(Csi(type=source) for source in sources),
        sim=SimConfig(
            duplex=duplex,
            direction=direction,
            tdd_pattern="DDDSU" if duplex == "TDD" else "",
        ),
    ).build_params(1)

    assert params.needs_ul_measurements is required


@pytest.mark.parametrize("direction", ["ul", "both"])
def test_uplink_measurement_requirement_follows_replaced_feedback_and_direction(
    direction: str,
) -> None:
    params = Simulation(
        runtime=RuntimeContext(device="cpu"),
        csi=(Csi(type="perfect"), Csi(type="srs")),
        sim=SimConfig(duplex="TDD", direction="dl", tdd_pattern="DDDSU"),
    ).build_params(1)
    without_srs = replace(
        params,
        feedback_processes=tuple(
            process for process in params.feedback_processes if process.source != "srs"
        ),
    )

    assert params.needs_ul_measurements
    assert not without_srs.needs_ul_measurements
    assert replace(without_srs, feedback_processes=params.feedback_processes).needs_ul_measurements

    uplink_payload = replace(without_srs, direction=direction)
    assert uplink_payload.needs_ul_measurements
    assert not replace(uplink_payload, direction="dl").needs_ul_measurements


def test_independent_processes_keep_independent_periods() -> None:
    """Cadence is per process, so one source's period cannot leak into another's."""
    params = Simulation(
        runtime=RuntimeContext(device="cpu"),
        csi=(
            Csi(type="csirs", availability_rate_ms=160),
            Csi(type="srs", availability_rate_ms=5),
        ),
        sim=SimConfig(duplex="TDD", direction="both", tdd_pattern="DDDSUUDDDD"),
    ).build_params(1)

    periods = {process.source: process.period_slots for process in params.feedback_processes}
    assert periods == {"csirs": 320, "srs": 10}


def test_bidirectional_scheduler_sources_are_both_validated() -> None:
    with pytest.raises(ValueError, match="configured ul report source"):
        Simulation(
            runtime=RuntimeContext(device="cpu"),
            csi=(Csi(type="csirs"), Csi(type="srs")),
            scheduler=Scheduler(ul_report_source="perfect"),
            sim=SimConfig(duplex="TDD", direction="both", tdd_pattern="DDDSUUDDDD"),
        ).build_params(1)


def test_feedback_sources_must_be_unique() -> None:
    with pytest.raises(ValueError, match="at most one"):
        normalize_csi_processes((Csi(type="srs"), Csi(type="srs")))


def test_feedback_process_list_must_not_be_empty() -> None:
    with pytest.raises(ValueError, match="at least one"):
        normalize_csi_processes(())


def test_fdd_perfect_csi_accepts_uplink_timing() -> None:
    params = Simulation(
        runtime=RuntimeContext(device="cpu"),
        csi=Csi(type="perfect", slot_types=("U",)),
        sim=SimConfig(duplex="FDD", direction="ul"),
    ).build_params(1)
    assert params.feedback_processes[0].slot_types == ("U",)


@pytest.mark.parametrize(
    ("direction", "source"),
    [("dl", "srs"), ("ul", "csirs")],
)
def test_fdd_rejects_cross_direction_feedback_source(direction: str, source: str) -> None:
    with pytest.raises(ValueError, match="no feedback report"):
        Simulation(
            runtime=RuntimeContext(device="cpu"),
            csi=Csi(type=source),
            sim=SimConfig(duplex="FDD", direction=direction),
        ).build_params(1)


def test_fdd_chooses_valid_perfect_fallback() -> None:
    params = Simulation(
        runtime=RuntimeContext(device="cpu"),
        csi=(Csi(type="csirs"), Csi(type="perfect", slot_types=("U",))),
        sim=SimConfig(duplex="FDD", direction="ul"),
    ).build_params(1)

    assert params.ul_report_source == "perfect"


@pytest.mark.parametrize(("direction", "slot_type"), [("dl", "U"), ("ul", "D")])
def test_fdd_rejects_perfect_feedback_without_an_active_slot(
    direction: str, slot_type: str
) -> None:
    with pytest.raises(ValueError, match="no feedback report"):
        Simulation(
            runtime=RuntimeContext(device="cpu"),
            csi=Csi(type="perfect", slot_types=(slot_type,)),
            sim=SimConfig(duplex="FDD", direction=direction),
        ).build_params(1)
