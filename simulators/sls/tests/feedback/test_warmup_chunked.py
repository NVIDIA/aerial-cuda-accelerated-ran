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

from typing import cast

import torch

from aerial_sls.channel.model import ChannelDrop
from aerial_sls.feedback.warmup import warmup_all_chunked
from aerial_sls.sim_params import SimParams


def test_chunked_warmup_calls_feedback_identically() -> None:
    num_ues, num_cells, n_bins, rx, tx = 6, 3, 8, 2, 4
    h_all = torch.randn(num_ues, num_cells, n_bins, rx, tx, dtype=torch.complex64)

    class _P:
        num_ues: int

    p = _P()
    p.num_ues = num_ues

    class _Drop:
        range_loss = torch.randn(num_cells, num_ues)
        serving_cell = torch.tensor([0, 1, 2, 0, 1, 2])

    seen = []

    def fb(
        _p: SimParams, ue: int, range_loss_ue: torch.Tensor, h_ue: torch.Tensor, s_cell: int
    ) -> None:
        seen.append((ue, range_loss_ue.clone(), h_ue.clone(), s_cell))

    warmup_all_chunked(
        cast(SimParams, p),
        cast(ChannelDrop, _Drop()),
        (([0, 1], h_all[0:2]), ([2, 3], h_all[2:4]), ([4, 5], h_all[4:6])),
        feedback_fn=fb,
    )

    assert [s[0] for s in seen] == list(range(num_ues)), "UEs seen out of order"
    for ue, rl, h_ue, s_cell in seen:
        assert torch.equal(h_ue, h_all[ue])
        assert torch.equal(rl, _Drop.range_loss[:, ue])
        assert s_cell == int(_Drop.serving_cell[ue])
