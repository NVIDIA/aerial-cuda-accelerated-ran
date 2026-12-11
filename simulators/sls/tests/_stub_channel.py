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

"""Synthetic channel model for slot-loop tests."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import torch

from aerial_sls.channel.native.generation import LinkState, cir_to_frequency, update_cir_accel
from aerial_sls.sim_params import SimParams


class StubChannelModel:
    def __init__(self, p: SimParams | SimpleNamespace, num_rx: int, num_tx: int) -> None:
        self.p = p
        self.shape = (num_rx, num_tx)

    def gen_slot(self, states: list[list[LinkState | None]], islot: int) -> torch.Tensor:
        p = self.p
        block = (islot - 1) // max(1, int(p.channel_coherence_slots))
        h = torch.zeros(
            len(states),
            len(states[0]) if states else 0,
            p.size_fft,
            *self.shape,
            dtype=p.runtime.complex_dtype,
            device=p.runtime.device,
        )
        for ue, ue_states in enumerate(states):
            for cell, state in enumerate(ue_states):
                if state is not None:
                    h_time = update_cir_accel(state, int(state.has_los), block * p.slot_duration)
                    h[ue, cell] = cir_to_frequency(h_time, p.size_fft)
        return h

    def gen_slot_chunks(
        self, states: list[list[LinkState | None]], islot: int, *, chunk: int | None = None
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        h = self.gen_slot(states, islot)
        size = len(states) if chunk is None else chunk
        for start in range(0, len(states), size):
            stop = min(start + size, len(states))
            yield list(range(start, stop)), h[start:stop]

    def release_slot_cache(self) -> None:
        pass
