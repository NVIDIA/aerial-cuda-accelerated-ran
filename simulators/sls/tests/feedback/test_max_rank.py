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

"""Rank-1 reporting and rejection of unsupported ranks."""

from __future__ import annotations

import pytest
import torch

import aerial_sls as sls
from aerial_sls.api._params_builder import build_params
from aerial_sls.api.csi import Csi
from aerial_sls.api.scene import Scene
from aerial_sls.api.simulation import Simulation
from aerial_sls.feedback.csirs import _csirs_warmup_select
from aerial_sls.receiver.mmse import mmse_irc
from aerial_sls.runtime import RuntimeContext

COMPLEX = torch.complex64


def _sim(rank: int, csi_type: str = "csirs") -> Simulation:
    sc = Scene(num_tiers=0, num_ues_cell=4)
    sc.drop_ues(seed=11)
    return Simulation(
        sc, runtime=RuntimeContext(device="cpu"), csi=Csi(type=csi_type, max_rank=rank)
    )


@pytest.mark.parametrize("csi_type", ["csirs", "perfect"])
def test_rank1_reports_and_runs(csi_type: str) -> None:
    res = _sim(1, csi_type).run(num_slots=2, verbose=False, skip_memory_check=True)
    assert float(res.cell_tbs.sum()) > 0.0


def test_rank1_state_is_sized_for_one_layer() -> None:
    p = _sim(1).build_params()
    assert p.max_ue_rank == 1
    assert p.phy is not None
    assert p.phy.tbs is not None
    assert p.phy.tbs.shape[1] == 1


@pytest.mark.parametrize(("max_rank", "want"), [(1, 1), (2, None)])
def test_warmup_select_clamps_to_max_rank(max_rank: int, want: int | None) -> None:
    """The warmup decision must not exceed the configured rank."""

    torch.manual_seed(0)
    n_alloc, nsub, n_rx, n_tx, ncols = 3, 4, 4, 8, 5
    cir = torch.randn(n_alloc, nsub, n_rx, n_tx, dtype=COMPLEX)
    r_alloc = torch.eye(n_rx, dtype=COMPLEX).expand(n_alloc, nsub, n_rx, n_rx).clone()
    wc1 = torch.randn(n_tx, ncols, dtype=COMPLEX)
    wc2 = torch.randn(n_tx, 2, ncols, dtype=COMPLEX)
    rnk, ww, sinr = _csirs_warmup_select(cir, r_alloc, wc1, wc2, 1.0, mmse_irc, max_rank)
    assert rnk <= max_rank
    assert ww.shape[-1] == rnk and sinr.shape[-1] == rnk
    if want is not None:
        assert rnk == want


def test_rank_above_two_is_rejected() -> None:
    """Only rank-1/rank-2 codebooks exist, so rank 4 would inflate throughput."""
    with pytest.raises(NotImplementedError, match=r"only rank-1 and rank-2 codebooks"):
        _sim(4).build_params()


def test_rank_rejected_even_without_phy_tables() -> None:
    """build_phy=False skips build_phy_params, so _validate_config must catch it too."""

    with pytest.raises(NotImplementedError, match=r"only rank-1 and rank-2 codebooks"):
        build_params(
            scene=Scene(),
            channel=sls.Channel(),
            csi=Csi(max_rank=4),
            harq=sls.Harq(),
            traffic=sls.Traffic(),
            scheduler=sls.Scheduler(),
            phy=sls.Phy(),
            build_codebook=False,
            build_phy=False,
        )


def test_warmup_select_rejects_rank_above_two() -> None:
    with pytest.raises(NotImplementedError, match=r"only rank-1/2 codebooks"):
        _csirs_warmup_select(None, None, None, None, 1.0, None, 4)  # ty: ignore[invalid-argument-type] - Rank validation precedes tensor use.
