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

import importlib.util
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import aerial_sls.sim as sim_runtime
from aerial_sls import engine

_PATH = Path(__file__).parents[1] / "benchmarks" / "bench_slot_breakdown.py"
_SPEC = importlib.util.spec_from_file_location("bench_slot_breakdown", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
profile = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = profile
_SPEC.loader.exec_module(profile)

_SRS_SPEC = importlib.util.spec_from_file_location(
    "bench_srs_signaling", _PATH.with_name("bench_srs_signaling.py")
)
assert _SRS_SPEC is not None and _SRS_SPEC.loader is not None
srs_benchmark = importlib.util.module_from_spec(_SRS_SPEC)
sys.modules[_SRS_SPEC.name] = srs_benchmark
_SRS_SPEC.loader.exec_module(srs_benchmark)


def test_reference_simulation_matches_documented_large_scale_run() -> None:
    sim = profile.build_reference_simulation()

    assert sim.scene.num_tiers == 1
    assert sim.scene.num_ues_cell == 10
    assert sim.channel.backend == "gpu3gpp"
    assert sim.channel.model == "UMa"
    assert sim.channel.freq_granularity == "prbg"
    assert sim.phy.bandwidth_mhz == 100
    assert sim.harq.mode == "off"
    assert len(sim.csi) == 1
    assert sim.csi[0].type == "csirs"
    assert sim.csi[0].availability_rate_ms == 10.0
    assert sim.traffic.model == "full_buffer"
    assert sim.scheduler.num_threads == 0
    assert sim.sim.duplex == "FDD"
    assert sim.sim.direction == "dl"
    assert sim.sim.num_slots == 10
    assert sim.sim.seed == 0
    assert profile.effective_scheduler_threads(sim, gil_enabled=False) == 21
    assert profile.effective_scheduler_threads(sim, gil_enabled=True) == 1


def test_srs_reference_variant_preserves_reference_configuration() -> None:
    reference = profile.build_reference_simulation()
    simulation = srs_benchmark._build_simulation(scenario="reference-21", arm="csirs", seed=13)

    for block in ("scene", "channel", "phy", "harq", "scheduler", "traffic", "csi"):
        assert getattr(simulation, block) == getattr(reference, block)
    assert simulation.sim == replace(reference.sim, duplex="TDD", tdd_pattern="DDDSU", seed=13)
    assert reference.sim.duplex == "FDD"
    assert reference.sim.seed == 0


@pytest.mark.parametrize("scenario", ["small", "reference-21"])
def test_srs_benchmark_arms_differ_only_by_srs(scenario: str) -> None:
    csirs = srs_benchmark._build_simulation(scenario=scenario, arm="csirs", seed=19)
    mixed = srs_benchmark._build_simulation(scenario=scenario, arm="mixed", seed=19)

    for block in ("scene", "channel", "phy", "harq", "scheduler", "traffic", "sim"):
        assert getattr(mixed, block) == getattr(csirs, block)
    assert mixed.sim.seed == 19
    assert len(csirs.csi) == 1
    assert len(mixed.csi) == 2
    assert mixed.csi[:1] == csirs.csi
    assert mixed.csi[1].type == "srs"
    assert mixed.csi[1].availability_rate_ms == csirs.csi[0].availability_rate_ms


@pytest.mark.parametrize(
    ("scenario", "num_slots", "period_slots", "occasions"),
    [
        ("small", 11, 5, {"csirs": (0, 5, 10), "srs": (4, 9)}),
        ("reference-21", 10, 20, {"csirs": (0,), "srs": (4,)}),
    ],
)
def test_srs_benchmark_tdd_cadence_matches_measured_occasions(
    scenario: str,
    num_slots: int,
    period_slots: int,
    occasions: dict[str, tuple[int, ...]],
) -> None:
    simulation = srs_benchmark._build_simulation(scenario=scenario, arm="mixed", seed=0)
    params = simulation.build_params()

    assert params.num_slots == num_slots
    assert params.tdd_slot_struct == [1, 1, 1, 3, 2] * 2
    assert all(process.period_slots == period_slots for process in params.feedback_processes)
    assert {
        process.source: tuple(
            slot
            for slot in range(params.num_slots)
            if process.is_due(slot, simulation.sim.tdd_pattern[slot % 5])
        )
        for process in params.feedback_processes
    } == occasions


@pytest.mark.parametrize(
    ("axis", "value", "expected"),
    [
        ("frequency", "subcarrier", ("channel.freq_granularity", "subcarrier")),
        ("bandwidth", "20", ("phy.bandwidth_mhz", 20)),
        ("bs_ports", "16", ("scene.bs_subarray", (6, 2))),
        ("ue_ports", "8", ("scene.ue_ant", (2, 2))),
        ("ue_density", "20", ("scene.num_ues_cell", 20)),
        ("topology", "57", ("scene.num_tiers", 2)),
        ("run_length", "100", ("sim.num_slots", 100)),
        ("receiver_threads", "8", ("phy.receiver_num_threads", 8)),
    ],
)
def test_scaling_simulation_changes_only_the_selected_public_parameter(
    axis: str, value: str, expected
) -> None:
    case = next(case for case in profile.scaling_cases(axis) if case.value == value)
    simulation = profile.build_scaling_simulation(case)
    owner, attribute = expected[0].split(".")

    assert getattr(getattr(simulation, owner), attribute) == expected[1]
    reference = profile.build_reference_simulation()
    for block in ("scene", "channel", "phy", "harq", "scheduler", "traffic", "csi", "sim"):
        baseline = getattr(reference, block)
        wanted = replace(baseline, **{attribute: expected[1]}) if block == owner else baseline
        assert getattr(simulation, block) == wanted


def test_scaling_reference_cases_match_the_fixed_reference_simulation() -> None:
    reference = profile.build_reference_simulation()
    reference_values = {
        "frequency": "prbg",
        "bandwidth": "100",
        "bs_ports": "64",
        "ue_ports": "4",
        "ue_density": "10",
        "topology": "21",
        "run_length": "10",
        "receiver_threads": "0",
    }

    for axis, value in reference_values.items():
        case = next(case for case in profile.scaling_cases(axis) if case.value == value)
        simulation = profile.build_scaling_simulation(case)
        assert simulation.scene == reference.scene
        assert simulation.channel == reference.channel
        assert simulation.phy == reference.phy
        assert simulation.sim == reference.sim


@pytest.mark.parametrize("value", ["subcarrier", "prb", "prbg"])
def test_frequency_scaling_labels_match_the_runtime_channel_grid(value: str) -> None:
    case = next(case for case in profile.scaling_cases("frequency") if case.value == value)

    params = profile.build_scaling_simulation(case).build_params()
    channel_bins = params.size_fft if value == "subcarrier" else params.n_freq
    assert case.derived == f"{channel_bins} channel bins"


def test_breakdown_rows_reconcile_each_component_to_its_parent() -> None:
    result = profile.ProfileResult(
        gen_drop_seconds=2.0,
        run_seconds=10.0,
        setup_seconds=1.0,
        slots_seconds=8.0,
        scheduler_seconds=2.0,
        receive_seconds=5.0,
        channel_seconds=1.0,
        finalization_seconds=1.0,
        num_slots=10,
    )

    assert result.rows() == [
        profile.ProfileRow("Complete run", 12.0, None, 0),
        profile.ProfileRow("gen_drop()", 2.0, 12.0, 1),
        profile.ProfileRow("run()", 10.0, 12.0, 1),
        profile.ProfileRow("Initialization and CSI warm-up", 1.0, 10.0, 2),
        profile.ProfileRow("All 10 slots", 8.0, 10.0, 2),
        profile.ProfileRow("Scheduler", 2.0, 8.0, 3),
        profile.ProfileRow("Channel generation", 1.0, 8.0, 3),
        profile.ProfileRow("Receiver and CSI processing", 4.0, 8.0, 3),
        profile.ProfileRow("Remaining slot orchestration", 1.0, 8.0, 3),
        profile.ProfileRow("Finalization and results", 1.0, 10.0, 2),
    ]


def test_breakdown_rejects_overlapping_component_timings() -> None:
    result = profile.ProfileResult(
        gen_drop_seconds=2.0,
        run_seconds=10.0,
        setup_seconds=1.0,
        slots_seconds=8.0,
        scheduler_seconds=4.0,
        receive_seconds=5.0,
        channel_seconds=1.0,
        finalization_seconds=1.0,
        num_slots=10,
    )

    with pytest.raises(ValueError, match="slot components exceed"):
        result.rows()


def test_profile_simulation_measures_nested_gpu_work_and_restores_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeChannel:
        def gen_slot_chunks(
            self, *_args: Any, **_kwargs: Any
        ) -> Iterator[tuple[list[int], object]]:
            yield [0], object()

    channel = FakeChannel()

    def receive() -> None:
        list(channel.gen_slot_chunks(None, 1))

    monkeypatch.setattr(sim_runtime, "_slot_schedule", lambda: None)
    monkeypatch.setattr(sim_runtime, "_slot_receive", receive)

    def slot() -> None:
        cast(Callable[[], None], sim_runtime._slot_schedule)()
        cast(Callable[[], None], sim_runtime._slot_receive)()

    monkeypatch.setattr(engine, "run_downlink_slot", slot)
    original_slot = engine.run_downlink_slot
    original_schedule = sim_runtime._slot_schedule
    original_receive = sim_runtime._slot_receive
    original_chunks = FakeChannel.gen_slot_chunks

    class FakeSimulation:
        sim = SimpleNamespace(num_slots=1, seed=0)
        _channel_model = channel

        def gen_drop(self, **_kwargs: Any) -> None:
            return None

        def run(self, **_kwargs: Any) -> None:
            cast(Callable[[], None], engine.run_downlink_slot)()

    ticks = iter(float(value) for value in range(20))
    result = profile.profile_simulation(
        FakeSimulation(), synchronize=lambda: None, clock=ticks.__next__
    )

    assert result == profile.ProfileResult(
        gen_drop_seconds=1.0,
        run_seconds=11.0,
        setup_seconds=1.0,
        slots_seconds=9.0,
        scheduler_seconds=1.0,
        receive_seconds=5.0,
        channel_seconds=2.0,
        finalization_seconds=1.0,
        num_slots=1,
    )
    assert engine.run_downlink_slot is original_slot
    assert sim_runtime._slot_schedule is original_schedule
    assert sim_runtime._slot_receive is original_receive
    assert FakeChannel.gen_slot_chunks is original_chunks


def test_channel_timer_excludes_receiver_work_between_streamed_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    elapsed = 0.0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    class FakeChannel:
        def gen_slot_chunks(
            self, *_args: Any, **_kwargs: Any
        ) -> Iterator[tuple[list[int], object]]:
            advance(2.0)
            yield [0], object()
            advance(3.0)
            yield [1], object()

    channel = FakeChannel()

    def receive() -> None:
        for _ in channel.gen_slot_chunks(None, 1):
            advance(7.0)

    def slot() -> None:
        cast(Callable[[], None], sim_runtime._slot_schedule)()
        cast(Callable[[], None], sim_runtime._slot_receive)()
        advance(1.0)

    monkeypatch.setattr(sim_runtime, "_slot_schedule", lambda: advance(1.0))
    monkeypatch.setattr(sim_runtime, "_slot_receive", receive)
    monkeypatch.setattr(engine, "run_downlink_slot", slot)

    class FakeSimulation:
        sim = SimpleNamespace(num_slots=1, seed=0)
        _channel_model = channel

        def gen_drop(self, **_kwargs: Any) -> None:
            advance(4.0)

        def run(self, **_kwargs: Any) -> None:
            cast(Callable[[], None], engine.run_downlink_slot)()

    result = profile.profile_simulation(
        FakeSimulation(), synchronize=lambda: None, clock=lambda: elapsed
    )
    assert result.channel_seconds == 5.0
    assert result.receive_seconds - result.channel_seconds == 14.0
    assert result.scheduler_seconds == 1.0
    assert result.slots_seconds == 21.0


def _scaling_result(slot_seconds: float, *, num_slots: int = 10) -> profile.ProfileResult:
    return profile.ProfileResult(
        gen_drop_seconds=2.0,
        run_seconds=slot_seconds * num_slots + 2.0,
        setup_seconds=1.0,
        slots_seconds=slot_seconds * num_slots,
        scheduler_seconds=0.2 * num_slots,
        receive_seconds=0.5 * num_slots,
        channel_seconds=0.1 * num_slots,
        finalization_seconds=1.0,
        num_slots=num_slots,
    )


def _markdown_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [
            cell.strip().replace("**", "").replace("&nbsp;", "").strip()
            for cell in line.strip("|").split("|")
        ]
        if not cells[0].startswith("---"):
            rows.append(cells)
    return rows


def test_profile_report_percentages_use_the_immediate_parent() -> None:
    output = profile.format_report(_scaling_result(0.8))
    rows = {cells[0]: cells[1:] for cells in _markdown_rows(output)[1:]}

    for component, seconds, share in [
        ("gen_drop()", 2.0, 16.7),
        ("run()", 10.0, 83.3),
        ("All 10 slots", 8.0, 80.0),
        ("Scheduler", 2.0, 25.0),
        ("Receiver and CSI processing", 4.0, 50.0),
    ]:
        assert float(rows[component][0].removesuffix(" s")) == seconds
        assert float(rows[component][1].removesuffix("%")) == share
    rate = re.search(r"(\d+\.\d+) s/slot", output)
    assert rate is not None
    assert float(rate[1]) == 0.8


def test_scaling_report_preserves_rates_memory_units_and_reference_ratio() -> None:
    subcarrier, _, prbg = profile.scaling_cases("frequency")
    measurements = [
        profile.aggregate_scaling_samples(subcarrier, [(_scaling_result(2.0), 2048.0)]),
        profile.aggregate_scaling_samples(prbg, [(_scaling_result(1.0), 1024.0)]),
    ]
    rows = _markdown_rows(profile.format_scaling_report("frequency", measurements))[1:]

    assert len(rows) == 2
    for row, complete, active_slot, gib, ratio in zip(
        rows, [24.0, 14.0], [2.0, 1.0], [2.0, 1.0], [2.0, 1.0], strict=True
    ):
        assert float(row[2].removesuffix(" s")) == complete
        assert float(row[4].removesuffix(" s")) == active_slot
        assert float(row[8].removesuffix(" GiB")) == gib
        assert float(row[9].removesuffix("×")) == ratio


def test_scaling_measurement_uses_medians_across_cold_processes() -> None:
    case = profile.scaling_cases("frequency")[0]
    samples = [
        (_scaling_result(2.0), 3000.0),
        (_scaling_result(1.0), 1000.0),
        (_scaling_result(1.5), 2000.0),
    ]

    measurement = profile.aggregate_scaling_samples(case, samples)

    assert measurement.repeats == 3
    assert measurement.complete_seconds == 19.0
    assert measurement.active_slot_seconds == 1.5
    assert measurement.scheduler_seconds == 0.2
    assert measurement.channel_seconds == 0.1
    assert measurement.receiver_seconds == 0.4
    assert measurement.gpu_memory_mb == 2000.0


def test_gpu_memory_parser_sums_only_the_child_process_rows() -> None:
    output = "123, 1024\n456, 800\n123, 256\n"

    assert profile.parse_gpu_memory_mb(output, pid=123) == 1280.0
    assert profile.parse_gpu_memory_mb(output, pid=999) == 0.0


def test_scaling_cli_is_opt_in_and_preserves_reference_default() -> None:
    assert profile.parse_args([]).command is None
    args = profile.parse_args(["scaling", "topology", "--repeats", "2"])
    assert args.command == "scaling"
    assert args.axis == "topology"
    assert args.repeats == 2


def test_scaling_child_output_restores_the_complete_profile_result() -> None:
    result = _scaling_result(1.25)
    output = f"backend diagnostics\n{profile.SCALING_JSON}{profile.encode_profile_result(result)}\n"

    assert profile.parse_scaling_child_output(output) == result


def test_collect_scaling_axis_aggregates_each_case_in_documented_order() -> None:
    slots = {"subcarrier": 3.0, "prb": 2.0, "prbg": 1.0}

    def sample_case(case: profile.ScalingCase) -> tuple[profile.ProfileResult, float]:
        return _scaling_result(slots[case.value]), 1024.0

    measurements = profile.collect_scaling_axis("frequency", repeats=2, sample_case=sample_case)

    assert [measurement.case.value for measurement in measurements] == [
        "subcarrier",
        "prb",
        "prbg",
    ]
    assert [measurement.repeats for measurement in measurements] == [2, 2, 2]
    assert [measurement.active_slot_seconds for measurement in measurements] == [3.0, 2.0, 1.0]
