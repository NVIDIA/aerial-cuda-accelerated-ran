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

"""Characterization tests for feedback generation: warmup rank/CSI population
and SINR consistency (``feedback/csirs.py``, ``feedback/warmup.py``).

Uses real simulation parameters and passive feedback reports.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.channel.model import ChannelDrop
from aerial_sls.feedback.codebook import flatten_for_search
from aerial_sls.feedback.csirs import generate_user_feedback_prbg, warmup_feedback
from aerial_sls.feedback.warmup import warmup_all
from aerial_sls.receiver.mmse import mmse_irc
from aerial_sls.shared.math import argmax_first_dim
from aerial_sls.sim_params import SimParams

COMPLEX = torch.complex64
REAL = torch.float32

# ---------------------------------------------------------------------------
# Shared tiny-config parameters
#   num_tiers=0 → 3 cells (1 central + 2-tier neighbours omitted)
#   num_ues_cell=2        → tiny state; only UE 0 is exercised
#   bw_dl_mhz=100         → subcarrier_inds length == n_alloc * nsub (required)
#   build_codebook=True   → p.codebooks populated (required for CSI-RS path)
#
# NOTE: bw_dl_mhz=10 does NOT work — it produces len(subcarrier_inds) != n_alloc*nsub,
# which causes generate_user_feedback_prbg to raise a reshape error.  bw_dl_mhz=100
# gives the correct alignment (3072 == 16 * 192).
# ---------------------------------------------------------------------------
_P_CSIRS = sim_params(
    num_tiers=0,
    num_ues_cell=2,
    bw_dl_mhz=100,
    srs_or_csirs_based_dl_bf=2,
    max_ue_rank=2,
    build_codebook=True,
    build_phy=False,
)

# A deterministic channel (numCells, sizeFFT, numRx, numTx) — same pattern
# as test_feedback.py's _deterministic_h() but sized to _P_CSIRS.
# Copied verbatim from tests/test_feedback.py with a comment citing the source.


def _deterministic_h(p: SimParams) -> torch.Tensor:
    """Return a deterministic channel (numCells, sizeFFT, numRx, numTx).

    Pattern copied from ``tests/test_feedback.py::_deterministic_h``.
    """
    num_cells = p.num_cells
    size_fft = p.size_fft
    num_rx = p.num_rx
    num_tx = p.num_tx
    r = torch.arange(num_rx).view(1, 1, num_rx, 1)
    t = torch.arange(num_tx).view(1, 1, 1, num_tx)
    f = torch.arange(size_fft).view(1, size_fft, 1, 1)
    c = torch.arange(num_cells).view(num_cells, 1, 1, 1)
    idx = ((r + 1) + num_rx * t + num_rx * num_tx * f + num_rx * num_tx * size_fft * c).to(REAL)
    return torch.complex(torch.cos(0.1 * idx), torch.sin(0.07 * idx))


# ---------------------------------------------------------------------------
# Test 1: warmup populates csi_rs_rank, beamforming report, and (rank-1)
#         the beam column is unit-norm.
# ---------------------------------------------------------------------------


def test_warmup_populates_bf_and_sets_rank() -> None:
    """Characterize: warmup_feedback sets csi_rs_rank in {1,2} and writes a
    non-zero beamforming column that is unit-norm when rank == 1."""
    p = _P_CSIRS
    h = _deterministic_h(p)
    n_alloc = p.num_prbgs
    range_loss = torch.zeros(p.num_cells, dtype=REAL)  # 0 dB → scale = 1.0

    report = warmup_feedback(p, range_loss, h, serving_cell=0)

    rnk = int(report.reported_rank)
    assert rnk in (1, 2), f"csi_rs_rank={rnk} not in {{1, 2}}"

    for ialloc in range(n_alloc):
        assert report.reported_precoder is not None
        bf = report.reported_precoder[:, 0:rnk, ialloc, rnk - 1]
        assert bf.abs().sum() > 0.0, f"report_bf_serv is zero at ialloc={ialloc}"

    if rnk == 1:
        for ialloc in range(n_alloc):
            assert report.reported_precoder is not None
            col = report.reported_precoder[:, 0, ialloc, 0]
            norm = float(col.norm())
            assert abs(norm - 1.0) < 1e-9, f"rank-1 beam not unit-norm: ‖·‖={norm}"


# Frequency samples contribute received power independently to beam selection.


def test_periodic_feedback_sinr_matches_beamformed_mmse() -> None:
    """Characterize: report_sinr_serv for rank-1 equals hand-computed MMSE-IRC SINR."""

    p = _P_CSIRS
    h = _deterministic_h(p)
    n_alloc = p.num_prbgs
    nsub = p.scheduler_allocation_size_rbs * 12
    serving = 0

    range_loss = torch.tensor([-3.0] * p.num_cells, dtype=REAL)
    r_cov_ue = torch.tensor([0.5] * n_alloc, dtype=REAL)

    report = generate_user_feedback_prbg(
        0, p, range_loss, h, r_cov_ue, serving_cell=serving, previous_rank=1
    )

    # --- reconstruct expected SINR ---
    sinr_gap = 10.0 ** (0.1 * p.sinr_gap_cqi_db)
    scale = (10.0 ** (0.05 * range_loss[serving])).to(COMPLEX)
    serv_ch = h[serving]  # (sizeFFT, numRx, numTx)
    eye = torch.eye(p.num_rx, dtype=COMPLEX)

    cir_allocs = (scale * serv_ch[p.subcarrier_inds]).reshape(n_alloc, nsub, p.num_rx, p.num_tx)
    r_alloc = (r_cov_ue[:, None, None] * eye).unsqueeze(1)  # (A, 1, numRx, numRx)

    assert p.codebooks is not None
    wc1 = flatten_for_search(p.codebooks.rank1, 1)  # (numTx, ncols)
    # Replicate _beam_rank1: argmax of mean beamformed power over subcarriers.
    h_ch = cir_allocs @ wc1  # (A, frequency, numRx, ncols)
    powers = h_ch.abs().square().mean(dim=1).sum(dim=1)  # (A, ncols)
    maxi = argmax_first_dim(powers, dim=-1)  # (A,)
    ww1 = wc1[:, maxi].transpose(0, 1).unsqueeze(-1)  # (A, numTx, 1)

    sinr_expected = (mmse_irc(cir_allocs @ ww1.unsqueeze(1), r_alloc) / sinr_gap).mean(
        dim=1
    )  # (A, 1)

    assert report.reported_sinr is not None
    reported = report.reported_sinr[0, :, 0]

    for ialloc in range(n_alloc):
        exp_val = float(sinr_expected[ialloc, 0])
        rep_val = float(reported[ialloc])
        assert rep_val > 0.0, f"reported SINR non-positive at ialloc={ialloc}"
        assert rep_val == pytest.approx(exp_val, rel=1e-4), (
            f"ialloc={ialloc}: reported={rep_val:.6g}, expected={exp_val:.6g}"
        )


# ---------------------------------------------------------------------------
# Test 3: warmup_all calls feedback_fn exactly p.num_ues times.
# ---------------------------------------------------------------------------


def test_warmup_all_passes_matching_ue_channel_loss_and_attachment() -> None:
    """Every callback receives the channel row and loss column of the same UE."""
    p = SimpleNamespace(num_ues=4)
    channels = [torch.full((3, 2, 2, 2), ue + 1j * ue, dtype=COMPLEX) for ue in range(4)]
    loss = torch.arange(12, dtype=REAL).reshape(3, 4)
    cells = torch.tensor([2, 0, 2, 1])
    drop = SimpleNamespace(H=channels, range_loss=loss, serving_cell=cells)
    calls = []

    def capture(
        params: SimParams,
        ue: int,
        range_loss_ue: torch.Tensor,
        h_ue: torch.Tensor,
        serving_cell: int,
    ) -> None:
        calls.append((params, ue, range_loss_ue.clone(), h_ue, serving_cell))

    warmup_all(cast(SimParams, p), cast(ChannelDrop, drop), feedback_fn=capture)

    assert [call[1] for call in calls] == [0, 1, 2, 3]
    for ue, (params, actual_ue, actual_loss, actual_channel, cell) in enumerate(calls):
        assert params is p
        assert actual_ue == ue
        torch.testing.assert_close(actual_loss, loss[:, ue])
        assert actual_channel is channels[ue]
        assert cell == [2, 0, 2, 1][ue]
