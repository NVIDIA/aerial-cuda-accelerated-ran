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

"""Full-size batched-vs-serial sweep — batched Doppler-advance + FFT.

The thin equivalence oracle lives in
``tests/channel/native/test_gen_slot_equivalence.py`` and runs in the default
gate. What is left here is the full-size drop, kept ``slow`` for the wider
cluster spread (n_cl 10-20) the thin fixture does not reach.
"""

from __future__ import annotations

import pytest
import torch

import aerial_sls as sls
from aerial_sls import Simulation
from aerial_sls.channel.native.generation import (
    cir_to_frequency,
    gen_slot_batched,
    update_cir_accel,
)
from aerial_sls.channel.native.uma import NativeUMaModel
from aerial_sls.runtime import RuntimeContext

COMPLEX = torch.complex64


def _make_drop(num_tiers: int = 0, num_ues_cell: int = 5, seed: int = 0) -> Simulation:
    """Helper: build a ChannelDrop via the public API."""

    scene = sls.Scene(num_tiers=num_tiers, num_ues_cell=num_ues_cell)
    sim = sls.Simulation(
        scene, channel=sls.Channel(backend="native"), runtime=RuntimeContext(device="cpu")
    )
    sim.gen_drop(seed=seed)
    return sim


@pytest.mark.slow
def test_full_size_batched_matches_serial() -> None:
    """Correctness at a non-zero slot time (Doppler phase matters)."""
    sim = _make_drop(num_tiers=0, num_ues_cell=5, seed=3)
    model = sim._channel_model
    assert isinstance(model, NativeUMaModel)
    assert sim.drop is not None
    states = sim.drop.states
    p = sim.build_params()

    bs = model._batched_state
    t_slot = 5 * p.slot_duration  # slot 6

    assert bs is not None
    h_batched = gen_slot_batched(bs, t_slot)

    h_serial = torch.zeros(
        len(states), len(states[0]), p.size_fft, p.num_rx, p.num_tx, dtype=COMPLEX
    )
    for ue_idx, ue_states in enumerate(states):
        for cell_idx, cell_state in enumerate(ue_states):
            if cell_state is not None:
                h_time = update_cir_accel(cell_state, int(cell_state.has_los), t_slot)
                h_serial[ue_idx, cell_idx] = cir_to_frequency(h_time, p.size_fft)

    max_diff = (h_batched - h_serial).abs().max().item()
    assert max_diff < 1e-5, f"Non-zero t_slot max diff: {max_diff:.2e}"
