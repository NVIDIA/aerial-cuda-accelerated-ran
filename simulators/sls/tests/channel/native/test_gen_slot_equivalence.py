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

"""Native batched slot generation against the serial reference."""

from __future__ import annotations

import pytest
import torch

import aerial_sls as sls
from aerial_sls import Simulation
from aerial_sls.channel.native.generation import (
    LinkState,
    build_batched_link_state,
    cir_to_frequency,
    gen_slot_batched,
    update_cir_accel,
)
from aerial_sls.runtime import RuntimeContext

COMPLEX = torch.complex64
REAL = torch.float32


@pytest.fixture(scope="module")
def native_drop() -> Simulation:
    sim = sls.Simulation(
        sls.Scene(num_tiers=0, num_ues_cell=2, isd=200.0),
        channel=sls.Channel(backend="native"),
        phy=sls.Phy(bandwidth_mhz=10),
        runtime=RuntimeContext(device="cpu"),
    )
    sim.gen_drop(seed=0)
    return sim


def test_fixture_covers_variable_link_states(native_drop: Simulation) -> None:
    assert native_drop.drop is not None
    links = [state for ue in native_drop.drop.states for state in ue]
    assert {bool(state.has_los) for state in links} == {False, True}
    assert len({state.n_cl for state in links}) > 1


@pytest.mark.parametrize("slot", [1, 2, 8])
def test_gen_slot_matches_serial_reference(native_drop: Simulation, slot: int) -> None:
    p = native_drop.build_params()
    assert native_drop.drop is not None
    states = native_drop.drop.states
    assert native_drop._channel_model is not None
    actual = native_drop._channel_model.gen_slot(states, slot)
    expected = torch.zeros_like(actual)
    coherence = max(1, int(p.channel_coherence_slots))
    block = (slot - 1) // coherence
    t_slot = block * coherence * p.slot_duration

    for ue, ue_states in enumerate(states):
        for cell, state in enumerate(ue_states):
            h_time = update_cir_accel(state, int(state.has_los), t_slot)
            expected[ue, cell] = cir_to_frequency(h_time, p.size_fft)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=0)


def _one_tap_link(tap: int, value: complex) -> LinkState:
    return LinkState(
        max_doppler_freq=0.0,
        n_cl=1,
        m_r=1,
        n_taps=1,
        expv=torch.zeros(1, 1, dtype=REAL),
        pg=torch.ones(1, dtype=REAL),
        kp=torch.full((1, 1, 1, 1), value, dtype=COMPLEX),
        subcl_taps=torch.zeros(3, 3, dtype=torch.long),
        cl_taps=torch.zeros(1, dtype=torch.long),
        tap_assign=torch.tensor([[tap]], dtype=torch.long),
        has_los=False,
    )


def test_overflowing_tap_does_not_leak_into_the_next_link() -> None:
    size_fft = 8
    states = [[_one_tap_link(size_fft, 7 + 0j)], [_one_tap_link(0, 3 + 0j)]]

    h = gen_slot_batched(build_batched_link_state(states, size_fft), 0.0)

    assert torch.allclose(h[1, 0], torch.full_like(h[1, 0], 3 + 0j))
    assert torch.allclose(h[0, 0], torch.zeros_like(h[0, 0]))
