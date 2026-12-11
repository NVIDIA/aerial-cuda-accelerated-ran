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

"""Independent per-UE Poisson arrivals, lossless packet records and slot boundaries."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import Channel, Phy, Scene, Simulation, Traffic
from aerial_sls.loader import load_blocks
from aerial_sls.runtime import RuntimeContext
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_link_state
from aerial_sls.traffic import ArrivalSchedule, assign_arrivals, detect_active_ues, ue_arrival
from aerial_sls.traffic.payload import FilePayloadState


def _params(rate: float = 50.0) -> SimParams:
    return cast(
        SimParams,
        SimpleNamespace(
            runtime=RuntimeContext(device="cpu"),
            traffic_model=1,
            traffic_lambda=rate,
            traffic_size_file=64,
            num_slots=8,
            slot_duration=0.125,
            num_ues=4,
        ),
    )


def test_every_arrival_survives_same_ue_and_cross_ue_slot_collisions() -> None:
    arrivals = assign_arrivals(
        [[0.08, 0.02, 0.02, 0.03], [0.02], []],
        num_slots=2,
        slot_duration=0.1,
        size_bits=64,
    )
    assert [event.file_id for event in arrivals.events] == list(range(5))
    assert [event.ue_id for event in arrivals.events] == [0, 0, 1, 0, 0]
    assert [event.arrival_time for event in arrivals.events] == [0.02, 0.02, 0.02, 0.03, 0.08]
    assert arrivals.at_slot(0) == ()
    assert len(arrivals.at_slot(1)) == 5
    assert sum(event.size_bits for event in arrivals.events) == 5 * 64


def test_half_open_slot_boundaries_and_empty_intervals() -> None:
    arrivals = assign_arrivals(
        [[0, 0.125, 0.25, 0.499, 0.5]],
        num_slots=4,
        slot_duration=0.125,
        size_bits=8,
    )
    assert [event.slot for event in arrivals.events] == [0, 1, 2]
    assert [event.arrival_time for event in arrivals.at_slot(1)] == [0.125]
    empty = assign_arrivals([[]], num_slots=4, slot_duration=0.125, size_bits=8)
    assert empty.events == ()
    assert empty.at_slot(3) == ()
    with pytest.raises(ValueError, match="outside"):
        empty.at_slot(4)


def test_seeded_arrivals_replay_without_using_global_rng() -> None:
    p = _params()
    before = torch.random.get_rng_state().clone()
    first = ue_arrival(p, generator=make_generator(7))
    assert first == ue_arrival(p, generator=make_generator(7))
    assert first != ue_arrival(p, generator=make_generator(8))
    assert torch.equal(torch.random.get_rng_state(), before)
    assert first is not None
    assert {event.ue_id for event in first.events} == set(range(p.num_ues))


@pytest.mark.parametrize("slot_duration", [0.1, 0.0005])
def test_rounded_division_does_not_move_arrivals_across_slot_edges(slot_duration: float) -> None:
    for slot in range(1, 64):
        boundary = slot * slot_duration
        arrivals = assign_arrivals(
            [[math.nextafter(boundary, 0.0), boundary, math.nextafter(boundary, math.inf)]],
            num_slots=65,
            slot_duration=slot_duration,
            size_bits=8,
        )
        assert [event.slot for event in arrivals.events] == [slot - 1, slot, slot]
        assert [event.available_slot for event in arrivals.events] == [slot, slot, slot + 1]


@pytest.mark.parametrize("rate", [0.25, 64.0])
def test_generated_counts_follow_poisson_rate_including_dense_slots(rate: float) -> None:
    p = _params(rate)
    counts = []
    total_first_half = 0
    for seed in range(256):
        schedule = ue_arrival(p, generator=make_generator(seed))
        assert schedule is not None
        events = schedule.events
        counts.extend(sum(event.ue_id == ue for event in events) for ue in range(p.num_ues))
        total_first_half += sum(event.arrival_time < 0.5 for event in events)
    counts = torch.tensor(counts, dtype=torch.float64)
    expected = rate * (p.num_slots - 1) * p.slot_duration
    standard_error = (expected / len(counts)) ** 0.5
    assert abs(float(counts.mean()) - expected) < 5 * standard_error
    assert abs(float(counts.var()) - expected) < 0.25 * expected + 0.1
    assert (
        abs(total_first_half - counts.sum().item() * 4 / 7) < 5 * (counts.sum().item() / 4) ** 0.5
    )
    if rate == 64:
        assert counts.mean() > p.num_slots


def test_default_arrivals_have_equal_poisson_load_and_independent_ue_counts() -> None:
    p = _params(Traffic().arrival_lambda)
    p.num_ues, p.num_slots, p.slot_duration = 10, 1000, 0.0005
    counts = torch.zeros(512, p.num_ues, dtype=torch.float64)
    for seed in range(len(counts)):
        schedule = ue_arrival(p, generator=make_generator(seed))
        assert schedule is not None
        events = schedule.events
        for event in events:
            counts[seed, event.ue_id] += 1

    expected = p.traffic_lambda * (p.num_slots - 1) * p.slot_duration
    assert 1 / p.traffic_lambda == 0.020
    assert ((counts.mean(dim=0) - expected).abs() < 5 * (expected / len(counts)) ** 0.5).all()
    variance_error = ((expected + 2 * expected**2) / (len(counts) - 1)) ** 0.5
    assert ((counts.var(dim=0) - expected).abs() < 5 * variance_error).all()
    covariance = counts.T.cov()
    cross_ue = covariance[~torch.eye(p.num_ues, dtype=torch.bool)]
    assert (cross_ue.abs() < 5 * expected / len(counts) ** 0.5).all()


def test_full_buffer_allocates_no_arrivals_or_packet_queues_and_draws_no_rng() -> None:
    p = sim_params(traffic_model=0, build_codebook=False, build_phy=False)
    generator = make_generator(9)
    before = generator.get_state().clone()
    assert ue_arrival(p, generator=generator) is None
    assert torch.equal(generator.get_state(), before)
    assert init_link_state(p, "dl").traffic.file_queues is None


@pytest.mark.parametrize("times", [[float("nan")], [-0.1], [1.1]])
def test_invalid_arrival_times_are_rejected(times: list[float]) -> None:
    with pytest.raises(ValueError, match="arrival times"):
        assign_arrivals([times], num_slots=2, slot_duration=0.5, size_bits=8)


def test_packet_size_cannot_silently_truncate() -> None:
    with pytest.raises(ValueError, match="size_bits"):
        assign_arrivals([[]], num_slots=2, slot_duration=0.5, size_bits=1.5)


def test_empty_schedule_does_not_reserve_per_slot_storage() -> None:
    schedule = ArrivalSchedule((), num_slots=1_000_000)
    assert schedule.at_slot(999_999) == ()


@pytest.mark.parametrize(
    ("traffic", "size_bits"),
    [
        (Traffic(model="nfb"), 40_960),
        (Traffic(model="nfb", file_size_bytes=1_234), 9_872),
        (Traffic(model="nfb", arrival_lambda=5.0, file_size_bytes=500_000), 4_000_000),
    ],
)
def test_configured_nfb_payload_reaches_the_arrival_state(traffic: Traffic, size_bits: int) -> None:
    params = Simulation(
        Scene(num_tiers=0, num_ues_cell=1, bs_ant=(2, 2), bs_subarray=(1, 1)),
        channel=Channel(backend="native"),
        phy=Phy(bandwidth_mhz=10),
        traffic=traffic,
        runtime=RuntimeContext(device="cpu"),
    ).build_params(1)
    assert params.traffic_lambda == traffic.arrival_lambda
    assert params.traffic_size_file == size_bits
    state = init_link_state(params, "dl").traffic
    arrivals = assign_arrivals(
        [[0.0], [], []],
        num_slots=1,
        slot_duration=params.slot_duration,
        size_bits=params.traffic_size_file,
    )

    detect_active_ues(state, params, 0, arrivals)

    assert state.active_mask.tolist() == [True, False, False]
    assert state.arrival_slot.tolist() == [1, -1, -1]
    assert state.file_size_remaining.tolist() == [size_bits, 0, 0]
    assert isinstance(state.file_queues, FilePayloadState)
    assert state.file_queues.pending_files(0)[0][0].size_bits == size_bits


def test_toml_and_python_traffic_defaults_match() -> None:
    blocks, _, _ = load_blocks("params.toml")
    assert blocks["traffic"] == Traffic()
    assert SimParams.traffic_size_file == Traffic().file_size_bytes * 8
