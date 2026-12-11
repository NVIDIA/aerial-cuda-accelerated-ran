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

"""Verify the baseline scheduler's sliding-window throughput average.

The baseline scheduler's proportional-fair (PF) metric uses each UE's mean delivered bits
per slot as its denominator. `pf_window_slots` sets the window length. Samples
expire when they fall outside the window, and slots with no delivery contribute
zero. A positive lower bound prevents division by zero in the PF metric.
The `greedy` scheduler accumulates scaled scheduled transport block sizes
without expiring earlier contributions.

These tests supply known delivered-bit counts to `advance_pf_window` and the
scheduler's `observe_delivered_tbs` hook. They check initialization, averaging,
sample expiration, skipped slots, and input validation. They also verify that
the baseline scheduler updates the window through the hook, while greedy leaves
it unchanged.

Supplying deliveries directly isolates these checks from channel generation,
scheduling, reception, and HARQ processing. These tests do not verify that a
complete simulation produces the correct delivered-bit counts and passes them
to the observation hook.
"""

from __future__ import annotations

import pytest
import torch

from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.scheduler import BaselinePfScheduler, GreedyPfScheduler
from aerial_sls.scheduler.baseline.config import BaselineParameters
from aerial_sls.scheduler.baseline.pf_window import advance_pf_window
from aerial_sls.sim_params import SimParams
from aerial_sls.state import PF_AVERAGE_FLOOR, LinkState, init_link_state

_WINDOW = 4
_UES = 3  # per cell, so the ring keeps a UE axis wide enough to get wrong


def _setup(window: int = _WINDOW) -> tuple[SimParams, LinkState]:
    """Params and link state for a run using the baseline scheduler with the given horizon."""
    p = build_params(
        scene=Scene(num_tiers=0, num_ues_cell=_UES),
        channel=Channel(model="UMa"),
        csi=Csi(type="csirs"),
        harq=Harq(),
        scheduler=Scheduler(algorithm="baseline", parameters={"pf_window_slots": window}),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=100),
        duplex="FDD",
        direction="dl",
        num_slots=50,
        tdd_pattern="",
        build_codebook=False,
        build_phy=False,
    )
    return p, init_link_state(p, "dl")


def _deliver(link: LinkState, slot: int, *leading_ues: float, window: int = _WINDOW) -> None:
    """Deliver to the first UEs and nothing to the rest, whatever the cell holds."""
    delivered = torch.zeros(link.pf_average_tbs.shape[0])
    delivered[: len(leading_ues)] = torch.tensor(leading_ues)
    advance_pf_window(link, delivered, slot, window)


@pytest.mark.parametrize("window", [1, 7])
def test_the_ring_is_sized_by_the_configured_horizon_on_first_delivery(window: int) -> None:
    """Allocated by the policy that wants it, so a run without one carries none."""
    _, link = _setup(window)
    assert link.pf_delivered_window is None

    _deliver(link, 0, 1.0, window=window)

    assert link.pf_delivered_window is not None
    assert link.pf_delivered_window.shape == (link.pf_average_tbs.shape[0], window)
    parameters = Scheduler(algorithm="baseline").parameters
    assert isinstance(parameters, BaselineParameters)
    assert parameters.pf_window_slots == 100


def test_a_delivery_older_than_the_window_leaves_the_denominator() -> None:
    """The property that separates this from greedy's accumulator."""
    _, link = _setup()

    _deliver(link, 0, 400.0, 0.0)
    assert float(link.pf_average_tbs[0]) == pytest.approx(100.0)  # 400 over 4 slots

    for slot in range(1, _WINDOW):
        _deliver(link, slot, 0.0, 0.0)
    assert float(link.pf_average_tbs[0]) == pytest.approx(100.0), "still inside the window"

    _deliver(link, _WINDOW, 0.0, 0.0)
    assert float(link.pf_average_tbs[0]) == pytest.approx(PF_AVERAGE_FLOOR)


def test_the_denominator_advances_across_a_multi_slot_fixture() -> None:
    """A UE served every slot converges on its per-slot rate, and holds there."""
    _, link = _setup()
    seen = []
    for slot in range(3 * _WINDOW):
        _deliver(link, slot, 80.0, 40.0)
        seen.append(float(link.pf_average_tbs[0]))

    assert seen == sorted(seen), "a filling window cannot decrease under constant delivery"
    assert seen[0] == pytest.approx(20.0)  # one slot of 80 spread over 4
    assert seen[_WINDOW - 1] == pytest.approx(80.0)
    assert seen[-1] == pytest.approx(80.0), "a full window holds the rate"
    assert float(link.pf_average_tbs[1]) == pytest.approx(40.0)


def test_the_window_averages_rather_than_accumulating() -> None:
    """Greedy's rule would total these; this one divides by the horizon."""
    _, link = _setup()

    for slot in range(_WINDOW):
        _deliver(link, slot, 100.0, 0.0)

    assert float(link.pf_average_tbs[0]) == pytest.approx(100.0)


def test_a_skipped_slot_delivers_nothing_rather_than_a_stale_wrap() -> None:
    """A TDD downlink runs on a subset of slots, so gaps have to clear."""
    _, link = _setup()
    _deliver(link, 0, 400.0, 0.0)

    # Slots 1..4 never run, so slot 0's position must be cleared as it wraps.
    _deliver(link, _WINDOW + 1, 0.0, 0.0)

    assert float(link.pf_average_tbs[0]) == pytest.approx(PF_AVERAGE_FLOOR)
    assert link.pf_delivered_window is not None
    assert bool((link.pf_delivered_window == 0).all())


def test_a_gap_wider_than_the_window_clears_it_entirely() -> None:
    _, link = _setup()
    for slot in range(_WINDOW):
        _deliver(link, slot, 100.0, 100.0)

    _deliver(link, 10 * _WINDOW, 0.0, 0.0)

    assert link.pf_delivered_window is not None
    assert bool((link.pf_delivered_window == 0).all())


def test_the_denominator_never_reaches_zero() -> None:
    """A starved UE would otherwise divide the PF metric by zero."""
    _, link = _setup()

    _deliver(link, 0, 0.0, 0.0)

    assert float(link.pf_average_tbs.min()) == pytest.approx(PF_AVERAGE_FLOOR)


def test_the_slot_has_to_advance() -> None:
    _, link = _setup()
    _deliver(link, 5, 1.0, 1.0)

    with pytest.raises(ValueError, match="does not follow"):
        _deliver(link, 5, 1.0, 1.0)


def test_the_delivered_vector_has_to_cover_every_ue() -> None:
    _, link = _setup()

    with pytest.raises(ValueError, match="delivered_tbs must be"):
        advance_pf_window(link, torch.zeros(link.pf_average_tbs.shape[0] + 1), 0, _WINDOW)


def test_only_the_windowed_policy_observes_delivered_bytes() -> None:
    """Greedy advances its accumulator at schedule time, so the hook is a no-op.

    It also allocates nothing: the ring is the windowed policy's cost alone, even
    though the field it occupies belongs to the shared link state.
    """
    p, link = _setup()
    delivered = torch.full((link.pf_average_tbs.shape[0],), 500.0)

    GreedyPfScheduler().observe_delivered_tbs(p, link, delivered, 0)

    assert float(link.pf_average_tbs.max()) == pytest.approx(PF_AVERAGE_FLOOR)
    assert link.pf_window_last_slot == -1
    assert link.pf_delivered_window is None

    BaselinePfScheduler().observe_delivered_tbs(p, link, delivered, 0)

    assert float(link.pf_average_tbs.max()) > PF_AVERAGE_FLOOR
    assert link.pf_window_last_slot == 0
    users = link.pf_average_tbs.shape[0]
    assert link.pf_delivered_window.shape == (users, _WINDOW), "sized from its own params"


@pytest.mark.parametrize("window", [0, -1])
def test_rejects_a_nonpositive_horizon(window: int) -> None:
    with pytest.raises(ValueError, match="pf_window_slots must be >= 1"):
        Scheduler(algorithm="baseline", parameters={"pf_window_slots": window})


@pytest.mark.parametrize(
    "window", [1.5, 1.0, True, False, float("inf"), float("-inf"), float("nan")]
)
def test_rejects_a_noninteger_horizon(window: float | bool) -> None:
    with pytest.raises(ValueError, match="pf_window_slots must be an integer"):
        Scheduler(algorithm="baseline", parameters={"pf_window_slots": window})
