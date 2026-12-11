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

"""Unit test for the UE-batched Pass-1 CFR gather (CUDA fast path).

The reference loop below IS the per-UE ``_ue_cfr`` prb/prbg math; matching it
proves the batched implementation is equivalent.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import pytest
import torch

from aerial_sls.receiver import receive
from aerial_sls.receiver.pass1_batch import gather_cfr_batched
from aerial_sls.receiver.receive import _inter_cell_cov, inter_cell_cov_ue_batched

cu3 = importlib.util.find_spec("gpu3gppchan") is not None
gpu = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not gpu, reason="needs CUDA")  # batched path is CUDA fast path


def _ref_cfr(
    h_all: torch.Tensor, rl: torch.Tensor, serving_idx: torch.Tensor, strong_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    E, C, F, Rx, Tx = h_all.shape
    cs = torch.zeros(E, F, Rx, Tx, dtype=h_all.dtype, device=h_all.device)
    ci = torch.zeros(E, C, F, Rx, Tx, dtype=h_all.dtype, device=h_all.device)
    for e in range(E):
        sv = int(serving_idx[e])
        cs[e] = (10.0 ** (0.05 * rl[e, sv])).to(h_all.dtype) * h_all[e, sv]
        for c in range(C):
            if bool(strong_mask[e, c]):
                ci[e, c] = (10.0 ** (0.05 * rl[e, c])).to(h_all.dtype) * h_all[e, c]
    return cs, ci


def test_gather_cfr_matches_per_ue() -> None:
    torch.manual_seed(0)
    E, C, F, Rx, Tx = 5, 21, 16, 4, 64
    dev = "cuda"
    h = torch.randn(E, C, F, Rx, Tx, dtype=torch.complex64, device=dev)
    rl = torch.randn(E, C, dtype=torch.float32, device=dev) * 10 - 100
    serving = torch.randint(0, C, (E,), device=dev)
    mask = torch.rand(E, C, device=dev) > 0.5
    cs_ref, ci_ref = _ref_cfr(h, rl, serving, mask)
    cs, ci = gather_cfr_batched(h, rl, serving, mask)
    assert torch.allclose(cs, cs_ref, rtol=1e-5, atol=1e-6)
    assert torch.allclose(ci, ci_ref, rtol=1e-5, atol=1e-6)


def _make_cov_inputs(
    E: int, C: int, n_alloc: int, nsub: int, Rx: int, Tx: int, maxr: int, dev: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    total_res = n_alloc * nsub
    cfr = torch.randn(E, C, total_res, Rx, Tx, dtype=torch.complex64, device=dev)
    bf = torch.randn(C, Tx, maxr, n_alloc, dtype=torch.complex64, device=dev)
    # random ranks in [0, maxr] per (cell, alloc); rnk_h sums layers -> totrnk
    rnk_h = torch.zeros(C, 1, maxr, n_alloc, device=dev)
    rk = torch.randint(0, maxr + 1, (C, n_alloc), device=dev)
    for c in range(C):
        for a in range(n_alloc):
            rnk_h[c, 0, : int(rk[c, a]), a] = 1.0  # totrnk = sum = rk[c,a]
    mask = torch.rand(E, C, device=dev) > 0.5
    return cfr, bf, rnk_h, mask, total_res


def _cov_per_ue_ref(
    mask: torch.Tensor,
    n_alloc: int,
    nsub: int,
    total_res: int,
    Rx: int,
    Tx: int,
    rnk_h: torch.Tensor,
    bf: torch.Tensor,
    cfr: torch.Tensor,
) -> torch.Tensor:
    E, C = mask.shape
    ref = []
    for e in range(E):
        strong_e = {int(c) for c in range(C) if bool(mask[e, c])}
        ref.append(_inter_cell_cov(strong_e, n_alloc, nsub, total_res, Rx, Tx, rnk_h, bf, cfr[e]))
    return torch.stack(ref)


def test_covariance_groups_avoid_python_term_enumeration(monkeypatch: pytest.MonkeyPatch) -> None:
    mask = torch.tensor([[True, True, False], [False, True, True]], device="cuda")
    ranks = torch.zeros(3, 1, 2, 2, device="cuda")
    ranks[0, 0, 0, 0] = 1
    ranks[1, 0, :, 0] = 1
    ranks[1, 0, 0, 1] = 1
    ranks[2, 0, :, 1] = 1

    def reject_python_loop(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("covariance terms were enumerated in Python")

    monkeypatch.setattr(receive, "_cov_group_terms_ue", reject_python_loop)

    groups = receive._build_cov_groups_ue(mask, 2, ranks, mask.device)

    assert list(groups) == [1, 2]
    assert torch.equal(
        torch.stack(groups[1], dim=1).cpu(),
        torch.tensor([[0, 0, 0], [0, 1, 1], [1, 1, 1]]),
    )
    assert torch.equal(
        torch.stack(groups[2], dim=1).cpu(),
        torch.tensor([[0, 1, 0], [1, 1, 0], [1, 2, 1]]),
    )


def test_ue_batched_cov_matches_per_ue() -> None:
    torch.manual_seed(1)
    E, C, n_alloc, nsub, Rx, Tx, maxr = 5, 21, 16, 1, 4, 64, 4  # prbg-like (nsub=1)
    dev = "cuda"
    cfr, bf, rnk_h, mask, total_res = _make_cov_inputs(E, C, n_alloc, nsub, Rx, Tx, maxr, dev)
    ref = _cov_per_ue_ref(mask, n_alloc, nsub, total_res, Rx, Tx, rnk_h, bf, cfr)
    out = inter_cell_cov_ue_batched(mask, n_alloc, nsub, total_res, Rx, Tx, rnk_h, bf, cfr)
    assert torch.allclose(out, ref, rtol=1e-4, atol=1e-5)


def test_ue_batched_cov_matches_per_ue_subcarrier() -> None:
    torch.manual_seed(2)
    E, C, n_alloc, nsub, Rx, Tx, maxr = 4, 21, 8, 12, 4, 64, 4  # subcarrier-like (nsub>1)
    dev = "cuda"
    cfr, bf, rnk_h, mask, total_res = _make_cov_inputs(E, C, n_alloc, nsub, Rx, Tx, maxr, dev)
    ref = _cov_per_ue_ref(mask, n_alloc, nsub, total_res, Rx, Tx, rnk_h, bf, cfr)
    out = inter_cell_cov_ue_batched(mask, n_alloc, nsub, total_res, Rx, Tx, rnk_h, bf, cfr)
    assert torch.allclose(out, ref, rtol=1e-4, atol=1e-5)
