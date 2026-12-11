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

"""Receiver SINR->BLER pipeline + batched MMSE paging — characterization tests."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.phy.eesm import eesm_rx
from aerial_sls.phy.mmse import _mmse_irc_torch as owned_private
from aerial_sls.phy.mmse import mmse_irc as owned
from aerial_sls.receiver import mmse_irc as package_export
from aerial_sls.receiver.mmse import _mmse_irc_torch as compatible_private
from aerial_sls.receiver.mmse import mmse_irc
from aerial_sls.receiver.mmse import mmse_irc as compatible
from aerial_sls.receiver.receive_batch import _mmse_one_ue

COMPLEX = torch.complex64


def _eye(nsub: int, nrx: int, scale: float = 1.0) -> torch.Tensor:
    return (scale * torch.eye(nrx, dtype=COMPLEX)).unsqueeze(0).expand(nsub, -1, -1).contiguous()


def test_mmse_owner_and_receiver_compatibility_are_identical() -> None:
    assert compatible is package_export is owned
    assert compatible_private is owned_private


def test_mmse_irc_shape_and_snr_ordering() -> None:
    nsub, nrx, ns = 12, 2, 1
    h_hi = torch.full((nsub, nrx, ns), 5.0 + 0.1j, dtype=COMPLEX)
    h_lo = torch.full((nsub, nrx, ns), 0.1 + 0.01j, dtype=COMPLEX)
    sinr_hi = mmse_irc(h_hi, _eye(nsub, nrx, 0.01))
    sinr_lo = mmse_irc(h_lo, _eye(nsub, nrx, 1.0))
    assert sinr_hi.shape == (nsub, ns)
    assert (sinr_hi > 0).all()
    assert float(sinr_hi.mean()) > float(sinr_lo.mean())


def test_eesm_bler_in_range_and_monotone() -> None:
    # Only bw_dl_mhz=100 is supported by build_phy_params (see parameters.py:321)
    p = sim_params(num_tiers=0, num_ues_cell=1, bw_dl_mhz=100, build_codebook=False, build_phy=True)

    # p.phy.eesm_tables confirmed at src/aerial_sls/phy/parameters.py:242
    assert p.phy is not None
    tables = p.phy.eesm_tables
    nsub, nrx = 12, 2
    # sinr shape must be 2D (num_samples, numStreams * n_rx_tx); mmse_irc returns (nsub, ns)
    sinr_hi = mmse_irc(torch.full((nsub, nrx, 1), 5.0 + 0.1j, dtype=COMPLEX), _eye(nsub, nrx, 0.01))
    sinr_lo = mmse_irc(torch.full((nsub, nrx, 1), 0.2 + 0.01j, dtype=COMPLEX), _eye(nsub, nrx, 1.0))
    # n_rx_tx=1 → num_streams = sinr.shape[1] // 1 = 1 (valid for rank-1 allocation)
    bler_hi = float(eesm_rx(sinr_hi, tables, 1, mcs=10, num_allocations=1))
    bler_lo = float(eesm_rx(sinr_lo, tables, 1, mcs=10, num_allocations=1))
    assert 0.0 <= bler_hi <= 1.0 and 0.0 <= bler_lo <= 1.0
    assert bler_hi <= bler_lo


def test_mmse_irc_upcasts_only_small_complex64_covariances(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[tuple[int, ...], object]] = []
    original = torch.Tensor.to

    def spy(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        target = args[0] if args else kwargs.get("dtype")
        if target is torch.complex128:
            seen.append((tuple(self.shape), self.dtype))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy)

    small_h = torch.full((4, 2, 1), 1.0 + 0.1j, dtype=torch.complex64)
    small_r = torch.eye(2, dtype=torch.complex64).unsqueeze(0).expand(4, -1, -1).contiguous()
    g = torch.Generator().manual_seed(3)
    large_h = torch.complex(
        torch.randn(16, 64, 2, generator=g),
        torch.randn(16, 64, 2, generator=g),
    ).to(torch.complex64)
    large_r = torch.eye(64, dtype=torch.complex64).unsqueeze(0).expand(
        16, -1, -1
    ).contiguous() + 1e-3 * torch.eye(64, dtype=torch.complex64)

    mmse_irc(small_h, small_r)
    before = len(seen)
    mmse_irc(large_h, large_r)

    assert any(shape[-1] == 2 for shape, _ in seen[:before])
    assert not any(shape[-1] == 64 for shape, _ in seen[before:])


def test_mmse_irc_large_complex64_matches_upcast_reference() -> None:
    g = torch.Generator().manual_seed(7)
    h = torch.complex(
        torch.randn(16, 64, 2, generator=g),
        torch.randn(16, 64, 2, generator=g),
    ).to(torch.complex64)
    r = torch.eye(64, dtype=torch.complex64).unsqueeze(0).expand(16, -1, -1).contiguous()
    native = mmse_irc(h, r)
    ref_h = h.to(torch.complex128)
    ref_r = r.to(torch.complex128)
    ir = torch.linalg.inv(ref_r)
    hrh = ref_h.conj().transpose(-2, -1) @ ir @ ref_h
    eye = torch.eye(2, dtype=hrh.dtype, device=hrh.device)
    ref = (1.0 / torch.linalg.inv(hrh + eye).diagonal(dim1=-2, dim2=-1).real - 1.0).to(
        torch.float32
    )
    assert torch.isfinite(native).all()
    assert torch.allclose(native, ref, rtol=1e-4, atol=1e-5)


def test_mmse_irc_small_near_singular_complex64_stays_finite() -> None:
    h = torch.full((8, 2, 1), 1e-4 + 1e-5j, dtype=torch.complex64)
    r = 1e-8 * torch.eye(2, dtype=torch.complex64).unsqueeze(0).expand(8, -1, -1).contiguous()
    sinr = mmse_irc(h, r)
    assert torch.isfinite(sinr).all()
    assert (sinr >= -1e-3).all()


def test_mmse_irc_preserves_supplied_covariance_precision_for_larger_receivers() -> None:
    """Retain supplied double-precision covariance above the small-matrix cutoff."""
    channel = torch.tensor([1, -1] * 8, dtype=torch.complex64).reshape(1, 16, 1)
    noise = 1e-10
    covariance = torch.ones(1, 16, 16, dtype=torch.complex128)
    covariance += noise * torch.eye(16, dtype=torch.complex128)

    sinr = mmse_irc(channel, covariance)

    torch.testing.assert_close(sinr, torch.full_like(sinr, 16 / noise), rtol=2e-5, atol=0)
    assert sinr.dtype == torch.float32


@pytest.mark.parametrize("counts", [(12, 12, 12), (8, 16, 8)])
def test_mmse_one_ue_rank_padding_matches_independent(counts: tuple[int, int, int]) -> None:
    nrx = 2
    ranks = [1, 2, 1]
    g = torch.Generator().manual_seed(123)
    bf, rcov, expected = [], [], []
    for rnk, nsub in zip(ranks, counts, strict=True):
        h = torch.complex(
            torch.randn(nsub, nrx, rnk, generator=g),
            torch.randn(nsub, nrx, rnk, generator=g),
        ).to(COMPLEX)
        r = _eye(nsub, nrx, 1.0)
        bf.append(h)
        rcov.append(r)
        expected.append(mmse_irc(h, r))
    out = _mmse_one_ue(bf, rcov, nrx)
    assert len(out) == len(ranks)
    for got, exp, rnk, nsub in zip(out, expected, ranks, counts, strict=True):
        assert got.shape == (nsub, rnk)
        assert torch.allclose(got, exp, rtol=1e-5, atol=1e-6)
