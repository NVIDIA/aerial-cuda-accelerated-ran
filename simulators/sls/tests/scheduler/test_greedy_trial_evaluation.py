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

"""Batched greedy trials preserve scalar rate decisions and live histories."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy import PhyParams, default_phy_params
from aerial_sls.phy.eesm import eesm_tx
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler.greedy import algorithm as greedy
from aerial_sls.scheduler.greedy.algorithm import _AllocState, _Cell


def _scalar_score(
    c: SimpleNamespace, a: SimpleNamespace, candidate: int, rank: int, sinr: torch.Tensor
) -> tuple[float, list[tuple[torch.Tensor, int, float, float | None]]] | None:
    sinr = sinr.reshape(-1, sinr.shape[-1])
    estimates = []
    score = 0.0
    first = 0
    for position, (row, member_rank) in enumerate(
        zip([*a.sched_idx, candidate], [*a.sched_ri, rank], strict=True)
    ):
        sd = a.sec_dim[row] - 1
        segment = sinr[:, first : first + member_rank]
        first += member_rank
        previous = c.sinr_accum[row][sd]
        count = c.num_prbs[row][sd]
        if position < a.num_sched:
            previous = previous[: -segment.shape[0]]
        else:
            count += 1
        samples = torch.cat((previous, segment)) if previous is not None else segment
        bler = eesm_tx(samples, c.phy, count)
        mcs = c.illa.select_mcs(bler, c.target)
        if mcs < 0:
            return None
        tbs = float(c.tbs[mcs, member_rank - 1, 0])
        full_tbs = float(c.tbs[mcs, member_rank - 1, count - 1]) if c.full_tb_admission else None
        if position < a.num_harqs:
            mcs = int(a.sched_mcs_orig[position])
            tbs = a.sched_tbs_orig[position]
            full_tbs = None
            if float(bler[mcs]) >= c.target:
                return None
        estimates.append((samples, mcs, tbs, full_tbs))
        gain = full_tbs - a.new_tbs_before[row] if full_tbs is not None else tbs
        if position == a.num_sched and a.new_tbs_before is not None and gain <= 0:
            return None
        score += gain / (float(c.sched_tbs_local[a.queue.ue_ids[row]]) ** c.alpha)
    return score, estimates


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("srs", [False, True])
@pytest.mark.parametrize("full_tb_admission", [False, True])
def test_batched_trials_match_scalar_with_mixed_histories(
    rank: int, dtype: torch.dtype, srs: bool, full_tb_admission: bool
) -> None:
    """Compare batched decisions with a scalar reference for both admission rules.

    Args:
        rank: Candidate layer count.
        dtype: Real precision for PHY tables and SINR histories.
        srs: Whether each allocation supplies PRB samples or one nominal sample.
        full_tb_admission: Whether to score complete-TB capacity changes.
    """
    runtime = RuntimeContext(device="cpu", dtype=dtype)
    phy = default_phy_params(runtime=runtime)
    histories = [
        [torch.tensor([[25.0, 18.0], [12.0, 8.0]], dtype=dtype), None],
        [torch.tensor([[20.0]], dtype=dtype), None],
        [None, torch.full((2, rank), 18.0, dtype=dtype)],
        [None, None],
        [torch.full((1, rank), 5.0, dtype=dtype), None],
    ]
    width = 16 if srs else 1
    histories = [
        [value.repeat_interleave(width, dim=0) if value is not None else None for value in row]
        for row in histories
    ]
    c = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        phy=phy.eesm_tables,
        tbs=phy.tbs,
        illa=ILLA(),
        target=0.1,
        alpha=1.3,
        sinr_accum=histories,
        num_prbs=[[2, 0], [1, 0], [0, 2], [0, 0], [1, 0]],
        sched_tbs_local=torch.tensor([300.0, 500.0, 700.0, 900.0, 1100.0], dtype=dtype),
        prb_channel=torch.empty(0) if srs else None,
        full_tb_admission=full_tb_admission,
    )
    a = SimpleNamespace(
        num_sched=2,
        sched_idx=[0, 1],
        sched_ri=[2, 1],
        sec_dim=[1, 1, 2, 1, 1],
        num_harqs=1,
        sched_mcs_orig=[0],
        sched_tbs_orig=[1234.0],
        queue=SimpleNamespace(ue_ids=(4, 1, 3, 0, 2)),
        new_tbs_before=(0.0, 12000.0, 80000.0, 0.0, 2000.0) if full_tb_admission else None,
    )
    candidates = [2, 3, 4]
    sinr = torch.linspace(12.0, 35.0, 3 * width * (3 + rank), dtype=dtype).reshape(
        3, width, 3 + rank
    )
    if not srs:
        sinr = sinr.squeeze(1)
    sinr[-1].fill_(float("nan"))
    saved = deepcopy(histories)
    counts = deepcopy(c.num_prbs)
    expected = [
        _scalar_score(c, a, candidate, rank, sinr[i]) for i, candidate in enumerate(candidates)
    ]

    actual = greedy._score_groups(cast(_Cell, c), cast(_AllocState, a), candidates, rank, sinr)

    assert any(value is not None for value in expected)
    if full_tb_admission:
        assert expected[0] is None
    assert expected[-1] is None
    for value, reference in zip(actual, expected, strict=True):
        if reference is None:
            assert value is None
            continue
        assert value is not None
        score, estimates = value
        assert score == reference[0]
        for estimate, (samples, mcs, tbs, full_tbs) in zip(estimates, reference[1], strict=True):
            assert estimate.mcs == mcs
            assert estimate.tbs == tbs
            assert estimate.full_tbs == full_tbs
            torch.testing.assert_close(estimate.sinr_samples, samples, rtol=0, atol=0)
    assert c.num_prbs == counts
    for before, after in zip(saved, histories, strict=True):
        for left, right in zip(before, after, strict=True):
            if left is None:
                assert right is None
            else:
                assert right is not None
                assert torch.equal(left, right)


@pytest.mark.parametrize(
    "retained_bler, accepted", [(0.7, True), (0.8, False), (float("nan"), True)]
)
def test_retained_harq_bler_preserves_python_threshold(
    monkeypatch: pytest.MonkeyPatch, retained_bler: float, accepted: bool
) -> None:
    phy = default_phy_params()
    c = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        phy=phy.eesm_tables,
        tbs=phy.tbs,
        illa=ILLA(),
        target=0.7,
        alpha=1.0,
        sinr_accum=[[torch.ones(1, 1), None], [None, None]],
        num_prbs=[[1, 0], [0, 0]],
        sched_tbs_local=torch.ones(2),
        prb_channel=None,
        full_tb_admission=False,
    )
    a = SimpleNamespace(
        num_sched=1,
        sched_idx=[0],
        sched_ri=[1],
        sec_dim=[1, 1],
        num_harqs=1,
        sched_mcs_orig=[0],
        sched_tbs_orig=[1234.0],
        queue=SimpleNamespace(ue_ids=(0, 1)),
        new_tbs_before=None,
    )

    def bler_for_trials(_groups: list[torch.Tensor], _tables: PhyParams) -> torch.Tensor:
        bler = torch.ones(2, 28)
        bler[:, 1] = 0.1
        bler[0, 0] = retained_bler
        return bler

    monkeypatch.setattr(greedy, "eesm_bler_grouped", bler_for_trials)

    result = greedy._score_groups(cast(_Cell, c), cast(_AllocState, a), [1], 1, torch.ones(1, 2))[0]

    assert (result is not None) is accepted
    if accepted:
        assert result is not None
        assert result[1][0].mcs == 0
        assert result[1][0].tbs == 1234.0
