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

"""Traffic profiles preserve actual arrivals and end-of-slot payload balances."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import aerial_sls as sls
from aerial_sls.harq.outcome import HarqOutcome
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.results import TrafficContext, TrafficHistory
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import FilePayloadState
from aerial_sls.traffic.results import TrafficResults, snapshot_traffic


class _Selection(TypedDict, total=False):
    ue: int
    cell: int


def _profile() -> tuple[TrafficResults, FilePayloadState]:
    from aerial_sls.traffic.metrics import _TrafficRecorder  # noqa: PLC0415

    arrivals = ArrivalSchedule(
        (
            FileArrival(0, 0, 0.0, 0, 8, available_slot=0),
            FileArrival(1, 1, 0.0005, 0, 12, available_slot=1),
            FileArrival(2, 0, 0.002, 2, 4, available_slot=2),
        ),
        num_slots=4,
    )
    ledger = FilePayloadState(2)
    recorder = _TrafficRecorder(2, 4)
    identity = HarqTransmissionId(0, 0, 0)
    for slot in range(4):
        ledger.ingest(arrivals, slot)
        if slot == 0:
            ledger.commit(identity, ledger.select_payload(0, 5))
        if slot == 1:
            ledger.resolve(HarqOutcome(identity, "retry", slot, 5))
        if slot == 2:
            ledger.resolve(HarqOutcome(identity, "ack", slot, 5))
        recorder.record(ledger, slot)
    result = snapshot_traffic(ledger, num_slots=4, slot_duration=0.001)
    return replace(result, history=(recorder.finish(torch.tensor([0, 1])),)), ledger


def _plots(result: TrafficResults, **kwargs: Any) -> tuple[Axes, Axes]:
    return result.plot_profile(**kwargs), result.plot_buffer_state(**kwargs)


def test_profile_preserves_queue_and_in_flight_across_retry_and_ack() -> None:
    """Preserve recorded payload balances across retries, ACKs, and later commits."""
    result, ledger = _profile()
    history = result.history[0]
    assert history is not None
    assert history.queued_bits.tolist() == [[3, 3, 7, 7], [0, 12, 12, 12]]
    assert history.in_flight_bits.tolist() == [[5, 5, 0, 0], [0, 0, 0, 0]]
    assert history.queued_bits.device.type == "cpu"
    assert history.queued_bits.dtype == torch.int64
    ledger.commit(HarqTransmissionId(0, 0, 4), ledger.select_payload(0, 7))
    assert history.queued_bits[0, -1] == 7


@pytest.mark.parametrize(
    "selection,offered,queued,in_flight",
    [
        ({}, [0.020, 0, 0.004, 0], [3, 15, 19, 19], [5, 5, 0, 0]),
        ({"ue": 0}, [0.008, 0, 0.004, 0], [3, 3, 7, 7], [5, 5, 0, 0]),
        ({"cell": 1}, [0.012, 0, 0, 0], [0, 12, 12, 12], [0, 0, 0, 0]),
    ],
)
def test_profile_plot_uses_physical_arrivals_and_selected_end_of_slot_buffers(
    selection: _Selection, offered: list[float | int], queued: list[int], in_flight: list[int]
) -> None:
    """Plot physical arrival rates and selected end-of-slot payload balances.

    Args:
        selection: Optional UE or cell keyword selection.
        offered: Expected per-bin offered payload rates in Mbps.
        queued: Expected queued payload bits at each slot end.
        in_flight: Expected in-flight payload bits at each slot end.
    """
    result, _ = _profile()
    fig, axes = plt.subplots(2, 1)
    try:
        assert result.plot_profile(ax=axes[0], **selection) is axes[0]
        assert result.plot_buffer_state(ax=axes[1], **selection) is axes[1]
        assert axes[0].lines[0].get_ydata()[:-1] == pytest.approx(offered)
        assert axes[1].lines[0].get_ydata() == pytest.approx(queued)
        assert axes[1].lines[1].get_ydata() == pytest.approx(in_flight)
        assert np.asarray(axes[1].lines[0].get_xdata()).tolist() == [1, 2, 3, 4]
        assert axes[0].lines[0].get_drawstyle() == "steps-post"
    finally:
        plt.close(fig)


@pytest.mark.parametrize("unknown_timing", [(), (None,)])
def test_profile_combine_preserves_trials_without_recorded_history(
    unknown_timing: tuple[()] | tuple[None],
) -> None:
    """Preserve missing timing and history when combining traffic trials.

    Args:
        unknown_timing: Empty timing metadata or one explicitly unknown slot duration.
    """
    result, _ = _profile()
    untimed = replace(result, slot_durations=unknown_timing)
    combined = TrafficResults.combine([replace(untimed, history=()), result, untimed])
    assert combined.slot_durations == (None, 0.001, None)
    assert combined.profile_data(trial=2) == result.profile_data()
    assert combined.history[0] is None
    assert combined.history[1] is result.history[0]
    with pytest.raises(ValueError, match="recorded buffer history"):
        combined.plot_profile(trial=0)
    ax = combined.plot_profile(trial=1)
    plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize("selection", [{"ue": 2}, {"cell": 3}, {"ue": 0, "cell": 0}])
def test_profile_rejects_unknown_or_ambiguous_selections(selection: _Selection) -> None:
    """Reject unknown UE/cell identifiers and ambiguous selections.

    Args:
        selection: Invalid UE or cell keyword selection.
    """
    result, _ = _profile()
    with pytest.raises(ValueError):
        result.plot_profile(**selection)


def test_empty_profile_plot_keeps_zero_values_visible() -> None:
    """Keep empty arrival and payload profiles visible at zero."""
    from aerial_sls.traffic.metrics import _TrafficRecorder  # noqa: PLC0415

    ledger = FilePayloadState(1)
    recorder = _TrafficRecorder(1, 1)
    recorder.record(ledger, 0)
    result = replace(
        snapshot_traffic(ledger, num_slots=1, slot_duration=0.001),
        history=(recorder.finish(torch.tensor([0])),),
    )
    axes = _plots(result)
    assert np.asarray(axes[0].lines[0].get_ydata()).tolist() == [0, 0]
    assert np.asarray(axes[1].lines[0].get_ydata()).tolist() == [0]
    assert axes[1].lines[0].get_marker() != "None"
    for ax in axes:
        plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize(
    "field,value",
    [
        ("queued_bits", torch.zeros(2, 4, dtype=torch.float32)),
        ("in_flight_bits", torch.zeros(2, 3, dtype=torch.int64)),
        ("in_flight_bits", -torch.ones(2, 4, dtype=torch.int64)),
        ("serving_cell", torch.tensor([0])),
    ],
)
def test_history_rejects_invalid_buffer_contracts(field: str, value: torch.Tensor) -> None:
    """Reject history tensors with invalid shapes, dtypes, or payload values.

    Args:
        field: TrafficHistory field to replace.
        value: Invalid replacement tensor for the selected field.
    """
    result, _ = _profile()
    with pytest.raises(ValueError):
        replace(result.history[0], **{field: value})  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


def test_history_transfers_buffers_and_prevents_later_recording() -> None:
    """Transfer recorder buffers into history and reject later recording."""
    from aerial_sls.traffic.metrics import _TrafficRecorder  # noqa: PLC0415

    ledger = FilePayloadState(1)
    recorder = _TrafficRecorder(1, 1)
    recorder.record(ledger, 0)
    history = recorder.finish(torch.tensor([0]))
    assert history.queued_bits.data_ptr() == recorder.queued_bits.data_ptr()
    assert history.in_flight_bits.data_ptr() == recorder.in_flight_bits.data_ptr()
    ledger.ingest(ArrivalSchedule((FileArrival(0, 0, 0, 0, 8, available_slot=0),), 1), 0)
    with pytest.raises(RuntimeError, match="finalized"):
        recorder.record(ledger, 0)
    with pytest.raises(RuntimeError, match="finalized"):
        recorder.finish(torch.tensor([0]))
    assert history.queued_bits.tolist() == [[0]]


def test_finite_traffic_history_is_included_in_host_memory_budget(tmp_path: Path) -> None:
    """Include finite-traffic history and cell mapping in the host-memory estimate.

    Args:
        tmp_path: Temporary directory fixture for the simulation TOML file.
    """
    from aerial_sls.loader import load_blocks  # noqa: PLC0415
    from aerial_sls.memory import estimate_run_memory  # noqa: PLC0415

    config = tmp_path / "traffic.toml"
    config.write_text(
        "[scene]\nnum_tiers = 0\nnum_ues_cell = 2\n"
        '[simulation]\nnum_slots = 5\n[traffic]\nmodel = "nfb"\n'
    )
    blocks, sim_config, _ = load_blocks(config)
    params = sls.Simulation(**blocks, sim=sim_config).build_params()
    finite = estimate_run_memory(params, chunk=1)
    full_buffer = estimate_run_memory(replace(params, traffic_model=0), chunk=1)
    # Six UEs retain two five-slot int64 buffers and a cell map, plus 15 float32 RU scalars.
    assert finite.slot_statistics_bytes - full_buffer.slot_statistics_bytes == 528 + 60


@pytest.mark.slow
@pytest.mark.parametrize(
    "algorithm,duplex", [("greedy", "FDD"), ("greedy", "TDD"), ("baseline", "TDD")]
)
def test_public_finite_traffic_records_every_slot_automatically(
    algorithm: str, duplex: str
) -> None:
    """Record every slot of a finite-traffic run, including inactive TDD slots.

    Args:
        algorithm: Scheduler algorithm to exercise.
        duplex: Duplex mode, FDD or TDD.
    """
    csi = (sls.Csi(type="csirs", availability_rate_ms=2.5),)
    if duplex == "TDD":
        csi += (sls.Csi(type="srs", availability_rate_ms=2.5),)
    simulation = sls.Simulation(
        sls.Scene(num_tiers=0, num_ues_cell=1, bs_ant=(2, 2), bs_subarray=(1, 1), ue_ant=(1, 1)),
        channel=sls.Channel(backend="native"),
        csi=csi,
        scheduler=sls.Scheduler(algorithm=algorithm, num_threads=1, allocation_size_rbs=4),
        traffic=sls.Traffic(model="nfb", arrival_lambda=3000, file_size_bytes=100),
        harq=sls.Harq(mode="chase"),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(
            duplex=duplex, tdd_pattern="DDDSU" if duplex == "TDD" else "", num_slots=10, seed=7
        ),
    )
    result = simulation.run().downlink
    assert result is not None
    assert result.traffic is not None
    history = result.traffic.history[0]
    assert history is not None
    assert history.queued_bits.shape == (3, 10)
    assert history.num_slots == 10
    assert history.queued_bits[:, -1].sum() == result.traffic.summary()["queued_bits"]
    assert history.in_flight_bits[:, -1].sum() == result.traffic.summary()["in_flight_bits"]
    if duplex == "TDD":
        assert torch.equal(history.in_flight_bits[:, 2], history.in_flight_bits[:, 3])
        assert torch.equal(history.in_flight_bits[:, 3], history.in_flight_bits[:, 4])


def test_profile_bins_conserve_delivered_and_arrived_bits_with_short_final_bin() -> None:
    """Conserve arrivals and delivered bits across full and partial profile bins."""
    result, _ = _profile()
    data = result.profile_data(bin_slots=3)
    assert data["slot_edges"] == (0, 3, 4)
    assert data["offered_mbps"] == pytest.approx((24 / 3000, 0))
    assert data["delivered_mbps"] == pytest.approx((5 / 3000, 0))
    assert data["discarded_mbps"] == (0, 0)
    assert data["sample_slots"] == (2, 3)
    assert data["sample_times_ms"] == (3, 4)
    assert data["outstanding_bits"] == (19, 19)
    cropped = result.profile_data(bin_slots=2, slot_range=(1, 4))
    assert cropped["offered_mbps"] == pytest.approx((4 / 2000, 0))
    assert cropped["queued_bits"] == (19, 19)


def test_profile_configured_load_mapping_and_tdd_context() -> None:
    """Preserve configured offered load, cell mapping, and TDD plot context."""
    result, _ = _profile()
    assert result.history[0] is not None
    history = replace(result.history[0], serving_cell=torch.tensor([0, 0]))
    result = replace(result, history=(history,), context=(TrafficContext(10, 100, "DSU"),))
    assert result.profile_data()["expected_offered_mbps"] == 0.002
    assert result.profile_data(cell=0)["expected_offered_mbps"] == 0.002
    assert result.profile_data(ue=0)["expected_offered_mbps"] == 0.001
    axes = _plots(result, ue=0)
    try:
        assert "slots DSU" in axes[0].get_title()
        assert len(axes[0].collections) == 2
        assert axes[1].get_xlabel() == "Elapsed time (ms)"
        axes[0].figure.canvas.draw()
    finally:
        for ax in axes:
            plt.close(cast(Figure, ax.figure))
    combined = TrafficResults.combine([replace(result, context=()), result])
    assert combined.context == (None, result.context[0])


@pytest.mark.parametrize(
    "selection,expected_mbps,queued",
    [
        ({}, 0.002, (10, 10)),
        ({"ue": 1}, 0.001, (0, 0)),
        ({"cell": 1}, 0.001, (0, 0)),
    ],
)
def test_profile_uses_history_mapping_for_ues_absent_from_scheduling(
    selection: _Selection, expected_mbps: float, queued: tuple[int, int]
) -> None:
    """Use history cell mapping for UEs without scheduling observations.

    Args:
        selection: Optional UE or cell keyword selection.
        expected_mbps: Expected configured offered payload rate in Mbps.
        queued: Expected queued payload bits at the two slot ends.
    """
    from aerial_sls.traffic.metrics import _TrafficRecorder  # noqa: PLC0415

    arrivals = ArrivalSchedule((FileArrival(0, 0, 0.0, 0, 10, available_slot=0),), num_slots=2)
    ledger = FilePayloadState(2)
    recorder = _TrafficRecorder(2, 2)
    for slot in range(2):
        ledger.ingest(arrivals, slot)
        ledger.scheduling.observe_ue(slot=slot, ue=0, cell=0, wait_reason="no_accepted_allocation")
        recorder.record(ledger, slot)
    result = snapshot_traffic(
        ledger,
        num_slots=2,
        slot_duration=0.001,
        history=recorder.finish(torch.tensor([0, 1])),
        context=TrafficContext(100, 10, "D"),
    )
    data = result.profile_data(**selection)
    assert data["expected_offered_mbps"] == pytest.approx(expected_mbps)
    assert data["queued_bits"] == queued


def _long_tdd_profile() -> TrafficResults:
    history = TrafficHistory(
        torch.zeros(1, 200_000, dtype=torch.int64),
        torch.zeros(1, 200_000, dtype=torch.int64),
        torch.tensor([0]),
    )
    return TrafficResults(
        ((),),
        (100.0,),
        history=(history,),
        context=(TrafficContext(10, 100, "DDDSU"),),
    )


@pytest.mark.parametrize("time_unit,scale", [("slot", 1), ("ms", 0.5)])
@pytest.mark.parametrize(
    "slot_range,expected",
    [
        ((2, 9), {"U slots": [(4, 5)], "S slots": [(3, 4), (8, 9)]}),
        ((4, 10), {"U slots": [(4, 5), (9, 10)], "S slots": [(8, 9)]}),
    ],
)
def test_tdd_shading_preserves_absolute_slot_positions_and_units(
    time_unit: str,
    scale: int | float,
    slot_range: tuple[int, int],
    expected: dict[str, list[tuple[int, int]]],
) -> None:
    """Align TDD slot shading with absolute slot positions and display units.

    Args:
        time_unit: Horizontal-axis unit, slot or ms.
        scale: Display-coordinate units per slot.
        slot_range: Half-open absolute slot interval to plot.
        expected: Expected half-open shaded slot intervals by slot-type label.
    """
    axes = _plots(_long_tdd_profile(), time_unit=time_unit, slot_range=slot_range)
    try:
        for axis in axes:
            spans = {
                collection.get_label(): [
                    (np.asarray(path.vertices)[:, 0].min(), np.asarray(path.vertices)[:, 0].max())
                    for path in collection.get_paths()
                ]
                for collection in axis.collections
            }
            assert spans.keys() == expected.keys()
            for kind, boundaries in expected.items():
                for actual, (start, stop) in zip(spans[kind], boundaries, strict=True):
                    assert actual == pytest.approx((start * scale, stop * scale))
    finally:
        for ax in axes:
            plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize("stop,shaded", [(500, True), (501, False), (200_000, False)])
def test_long_tdd_windows_bound_shading_without_hiding_the_pattern(stop: int, shaded: bool) -> None:
    """Bound TDD shading for long windows while retaining the pattern label.

    Args:
        stop: Exclusive upper bound of the plotted slot interval.
        shaded: Whether the interval is short enough to retain slot shading.
    """
    axes = _plots(_long_tdd_profile(), slot_range=(0, stop), bin_slots=1000)
    try:
        assert "DDDSU" in axes[0].get_title()
        assert ("Slot shading omitted" in axes[0].get_title()) is not shaded
        for axis in axes:
            assert bool(axis.collections) is shaded
        axes[0].figure.canvas.draw()
    finally:
        for ax in axes:
            plt.close(cast(Figure, ax.figure))


def test_profile_does_not_invent_delivery_when_observations_are_missing() -> None:
    """Mark delivered throughput unavailable when scheduling observations are absent."""
    result, _ = _profile()
    result = replace(result, scheduling=())
    assert result.profile_data()["delivered_mbps"] is None
    axes = _plots(result, time_unit="slot")
    try:
        assert "unavailable" in axes[0].texts[0].get_text()
        assert np.asarray(axes[1].lines[0].get_xdata()).tolist() == [1, 2, 3, 4]
    finally:
        for ax in axes:
            plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize(
    "options",
    [
        {"bin_slots": 0},
        {"bin_slots": True},
        {"slot_range": (2, 2)},
        {"slot_range": (-1, 3)},
        {"slot_range": (0, 5)},
        {"slot_range": (True, 3)},
        {"slot_range": (0, 2.5)},
        {"slot_range": 2},
        {"slot_range": (0,)},
        {"time_unit": "seconds"},
    ],
)
def test_profile_rejects_invalid_window_and_binning(
    options: dict[str, int]
    | dict[str, bool]
    | dict[str, tuple[int, int]]
    | dict[str, tuple[bool, int]]
    | dict[str, tuple[int, float]]
    | dict[str, tuple[int]]
    | dict[str, str],
) -> None:
    """Reject invalid profile windows, bin sizes, and time units.

    Args:
        options: Invalid plotting keyword arguments to exercise.
    """
    result, _ = _profile()
    with pytest.raises(ValueError):
        result.plot_profile(**options)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


def test_dense_history_retains_a_late_arrival_and_every_slot() -> None:
    """Retain every slot and late arrivals in dense history and cropped profiles."""
    from aerial_sls.traffic.metrics import _TrafficRecorder  # noqa: PLC0415

    ledger = FilePayloadState(1)
    recorder = _TrafficRecorder(1, 5)
    arrivals = ArrivalSchedule((FileArrival(0, 0, 0.003, 3, 8, available_slot=3),), 5)
    for slot in range(5):
        ledger.ingest(arrivals, slot)
        recorder.record(ledger, slot)
    history = recorder.finish(torch.tensor([0]))
    assert history.queued_bits.tolist() == [[0, 0, 0, 8, 8]]
    result = snapshot_traffic(ledger, num_slots=5, slot_duration=0.001, history=history)
    assert result.profile_data()["sample_times_ms"] == (1, 2, 3, 4, 5)
    assert result.profile_data()["queued_bits"] == (0, 0, 0, 8, 8)
    assert result.profile_data(slot_range=(0, 2))["sample_slots"] == (0, 1)


@pytest.mark.parametrize("method", ["plot_profile", "plot_buffer_state"])
def test_profile_and_buffers_create_independent_single_axis_figures(method: str) -> None:
    """Create an independent single-axis figure for each profile plot.

    Args:
        method: TrafficResults profile or buffer plotting method to exercise.
    """
    result, _ = _profile()
    ax = getattr(result, method)(slot_range=(1, 3), time_unit="slot")
    try:
        assert len(ax.figure.axes) == 1
        assert ax.get_xlim() == (1, 3)
        assert "Slots [1, 3)" in ax.get_title()
        assert "2 ms" in ax.get_title()
        assert "Trial" not in ax.get_title()
        assert ax.get_ylabel() == (
            "Payload rate (Mbps)" if method == "plot_profile" else "Payload (bits)"
        )
        ax.figure.canvas.draw()
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("method", ["plot_profile", "plot_buffer_state"])
def test_profile_plots_reject_axes_sequences(method: str) -> None:
    """Reject axes sequences without drawing profile data.

    Args:
        method: TrafficResults profile or buffer plotting method to exercise.
    """
    result, _ = _profile()
    fig, ax = plt.subplots()
    try:
        with pytest.raises(TypeError, match="Axes"):
            getattr(result, method)(ax=(ax,))
        assert not ax.lines
    finally:
        plt.close(fig)
