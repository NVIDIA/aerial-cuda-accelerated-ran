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

"""Cross-cutting mathematical invariants that need no external oracle."""

from __future__ import annotations

import math

import torch

from aerial_sls import RuntimeContext
from aerial_sls.channel.native._linalg import sqrtm_sym
from aerial_sls.feedback.codebook import build_codebooks, type1_codebook
from aerial_sls.phy import default_phy_params
from aerial_sls.phy.eesm import eesm_tx
from aerial_sls.receiver import mmse_irc
from aerial_sls.shared.math import interp1_linear, make_generator, rcond


def _rand_psd(n: int, g: torch.Generator, *, jitter: float = 1e-3) -> torch.Tensor:
    """Random Hermitian positive-definite ``(n, n)`` covariance ``A A^H + jitter*I``."""
    a = torch.complex(
        torch.randn(n, n, generator=g, dtype=torch.float32),
        torch.randn(n, n, generator=g, dtype=torch.float32),
    )
    return a @ a.conj().transpose(-2, -1) + jitter * torch.eye(n, dtype=torch.complex64)


def _rand_unitary(n: int, g: torch.Generator) -> torch.Tensor:
    """Random unitary ``(n, n)`` via QR of a complex Gaussian matrix."""
    a = torch.complex(
        torch.randn(n, n, generator=g, dtype=torch.float32),
        torch.randn(n, n, generator=g, dtype=torch.float32),
    )
    q, _ = torch.linalg.qr(a)
    return q


# --------------------------------------------------------------------------- #
# 1. interp1_linear
# --------------------------------------------------------------------------- #
def test_interp1_returns_node_values_exactly() -> None:
    xp = torch.tensor([-1.0, 0.5, 2.0, 5.5], dtype=torch.float32)
    fp = torch.tensor([3.0, -7.0, 11.0, 4.0], dtype=torch.float32)
    out = interp1_linear(xp, fp, xp.clone())
    assert torch.allclose(out, fp, atol=1e-12, rtol=0)


def test_interp1_nonuniform_grid_handcomputed() -> None:
    # non-uniform breakpoints; verify against an explicit linear blend.
    xp = torch.tensor([0.0, 1.0, 4.0], dtype=torch.float32)
    fp = torch.tensor([0.0, 2.0, 8.0], dtype=torch.float32)  # slope 2 on [0,1], slope 2 on [1,4]
    x = torch.tensor([0.25, 2.5], dtype=torch.float32)
    out = interp1_linear(xp, fp, x)
    # seg1: 0 + 2*0.25 = 0.5 ; seg2: 2 + (2.5-1)/3*6 = 2 + 3 = 5
    assert torch.allclose(out, torch.tensor([0.5, 5.0], dtype=torch.float32), atol=1e-12, rtol=0)


def test_interp1_midpoint_is_average() -> None:
    xp = torch.tensor([0.0, 10.0], dtype=torch.float32)
    fp = torch.tensor([4.0, 20.0], dtype=torch.float32)
    out = interp1_linear(xp, fp, torch.tensor([5.0], dtype=torch.float32))
    assert torch.allclose(out, torch.tensor([12.0], dtype=torch.float32), atol=1e-12)


def test_interp1_extrapolates_below_first_segment() -> None:
    """Without caller clamping, an out-of-range query extends the end segment."""
    xp = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)
    fp = torch.tensor([0.0, 10.0, 30.0], dtype=torch.float32)
    # below range -> first-segment slope 10 ; above range -> last-segment slope 20.
    out = interp1_linear(xp, fp, torch.tensor([-1.0, 3.0], dtype=torch.float32))
    assert torch.allclose(out, torch.tensor([-10.0, 50.0], dtype=torch.float32), atol=1e-12)


def test_interp1_preserves_query_shape() -> None:
    xp = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
    fp = torch.tensor([0.0, 1.0, 4.0, 9.0], dtype=torch.float32)
    x = torch.tensor([[0.5, 1.5], [2.5, 0.0]], dtype=torch.float32)
    out = interp1_linear(xp, fp, x)
    assert tuple(out.shape) == (2, 2)


# --------------------------------------------------------------------------- #
# 2. rcond
# --------------------------------------------------------------------------- #
def test_rcond_identity_is_one() -> None:
    for n in (1, 2, 4, 8):
        assert math.isclose(float(rcond(torch.eye(n, dtype=torch.float32))), 1.0, abs_tol=1e-12)


def test_rcond_diagonal_value() -> None:
    a = torch.diag(torch.tensor([1.0, 1000.0], dtype=torch.float32))
    # cond_1(diag) = max/min -> rcond = min/max = 1e-3.
    # rel_tol is float32-sized: rcond computes cond in float64 but returns a
    # float32 scalar, whose storage caps the relative accuracy at ~1e-7.
    assert math.isclose(float(rcond(a)), 1e-3, rel_tol=1e-6)


def test_rcond_scale_invariant() -> None:
    g = torch.Generator().manual_seed(4)
    a = torch.randn(5, 5, generator=g, dtype=torch.float32)
    a = a @ a.t() + torch.eye(5, dtype=torch.float32)  # SPD, well-conditioned
    base = float(rcond(a))
    for c in (1e-6, 3.0, 1e6):
        # float32-sized rel_tol — see test_rcond_diagonal_value (the float64
        # internal cond is scale-invariant; the float32 result storage is not).
        assert math.isclose(float(rcond(c * a)), base, rel_tol=1e-6)


def test_rcond_singular_goes_to_zero() -> None:
    sing = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)  # rank-deficient
    assert float(rcond(sing)) < 1e-12
    near = torch.diag(torch.tensor([1.0, 1e-14], dtype=torch.float32))
    assert float(rcond(near)) < 1e-10


# --------------------------------------------------------------------------- #
# 3. MMSE-IRC SINR invariants
# --------------------------------------------------------------------------- #
def test_mmse_sinr_finite_and_nonnegative_random() -> None:
    g = make_generator(123)
    n_rx, n_streams, n_sc = 4, 2, 6
    for _ in range(25):
        r = torch.stack([_rand_psd(n_rx, g) for _ in range(n_sc)])  # (P, rx, rx)
        h = torch.complex(
            torch.randn(n_sc, n_rx, n_streams, generator=g, dtype=torch.float32),
            torch.randn(n_sc, n_rx, n_streams, generator=g, dtype=torch.float32),
        )
        sinr = mmse_irc(h, r)
        assert tuple(sinr.shape) == (n_sc, n_streams)
        assert bool(torch.isfinite(sinr).all())
        assert float(sinr.min()) >= -1e-9  # M = HRH+I >= I -> inv diag <= 1


def test_mmse_sinr_monotone_decreasing_in_noise() -> None:
    g = make_generator(55)
    n_rx, n_streams = 3, 2
    r = _rand_psd(n_rx, g).unsqueeze(0)  # (1, rx, rx)
    h = torch.complex(
        torch.randn(1, n_rx, n_streams, generator=g, dtype=torch.float32),
        torch.randn(1, n_rx, n_streams, generator=g, dtype=torch.float32),
    )
    prev = None
    for scale in (0.25, 1.0, 4.0, 16.0):
        sinr = mmse_irc(h, scale * r)
        if prev is not None:
            assert bool((sinr <= prev + 1e-9).all())
        prev = sinr


def test_mmse_sinr_invariant_to_unitary_rx_rotation() -> None:
    g = make_generator(99)
    n_rx, n_streams = 4, 2
    r = _rand_psd(n_rx, g).unsqueeze(0)
    h = torch.complex(
        torch.randn(1, n_rx, n_streams, generator=g, dtype=torch.float32),
        torch.randn(1, n_rx, n_streams, generator=g, dtype=torch.float32),
    )
    u = _rand_unitary(n_rx, g)
    h_rot = u @ h
    r_rot = u @ r @ u.conj().transpose(-2, -1)
    assert torch.allclose(mmse_irc(h, r), mmse_irc(h_rot, r_rot), atol=1e-9)


def test_mmse_sinr_deterministic() -> None:
    g1, g2 = make_generator(3), make_generator(3)
    r1 = _rand_psd(3, g1).unsqueeze(0)
    r2 = _rand_psd(3, g2).unsqueeze(0)
    h = torch.complex(
        torch.ones(1, 3, 2, dtype=torch.float32), torch.zeros(1, 3, 2, dtype=torch.float32)
    )
    assert torch.equal(mmse_irc(h, r1), mmse_irc(h, r2))


# --------------------------------------------------------------------------- #
# 4. EESM effective SINR
# --------------------------------------------------------------------------- #
def test_phy_bler_always_in_unit_interval() -> None:
    p = default_phy_params(runtime=RuntimeContext(device="cpu"))
    g = torch.Generator().manual_seed(31)
    for _ in range(10):
        ri = int(torch.randint(1, 3, (), generator=g))
        sinr = 0.001 + 100.0 * torch.rand(ri, 1, generator=g, dtype=torch.float32)
        num_allocations = int(torch.randint(1, 17, (), generator=g))
        bler = eesm_tx(sinr, p.eesm_tables, num_allocations)
        assert tuple(bler.shape) == (28,)
        assert bool((bler >= 0.0).all()) and bool((bler <= 1.0).all())


# --------------------------------------------------------------------------- #
# 5. sqrtm_sym
# --------------------------------------------------------------------------- #
def test_sqrtm_sym_reconstructs_random_spd() -> None:
    g = torch.Generator().manual_seed(8)
    for n in (2, 3, 5):
        a = torch.randn(n, n, generator=g, dtype=torch.float32)
        spd = a @ a.t() + n * torch.eye(n, dtype=torch.float32)
        s = sqrtm_sym(spd)
        assert not s.is_complex()
        # sqrtm_sym does the eigh in float64, but the result is cast back to the
        # package dtype (float32), so S·S reconstructs spd only to float32 round-
        # off (~1e-6 on these O(n)-scaled entries); the f64 path is ~1e-12.
        assert torch.allclose(s @ s, spd, atol=1e-5, rtol=0)
        assert torch.allclose(s, s.t(), atol=1e-10, rtol=0)


def test_sqrtm_sym_scaled_identity() -> None:
    s = sqrtm_sym(9.0 * torch.eye(4, dtype=torch.float32))
    assert torch.allclose(s, 3.0 * torch.eye(4, dtype=torch.float32), atol=1e-12)


# --------------------------------------------------------------------------- #
# 6. Type-I codebook precoder invariants
# --------------------------------------------------------------------------- #
def test_codebook_rank1_columns_unit_norm_and_entry_magnitude() -> None:
    cb = build_codebooks()
    num_tx = cb.rank1.shape[0]  # 64
    flat = cb.rank1.reshape(num_tx, -1)
    norms = flat.abs().pow(2).sum(0).sqrt()
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-12)
    # every entry is a unit-modulus DFT phase scaled by 1/sqrt(numTx).
    assert torch.allclose(
        flat.abs(), torch.full_like(flat.abs(), 1.0 / math.sqrt(num_tx)), atol=1e-12
    )


def test_codebook_rank2_pairs_orthonormal_over_grid() -> None:
    cb = build_codebooks()
    d11, d12, num_i2 = cb.array_size_rank2
    g = torch.Generator().manual_seed(2)
    half_i2 = 0.5 * torch.eye(2, dtype=torch.complex64)
    for _ in range(30):
        i11 = int(torch.randint(0, d11, (), generator=g))
        i12 = int(torch.randint(0, d12, (), generator=g))
        i2 = int(torch.randint(0, num_i2, (), generator=g))
        w = cb.rank2[:, :, i11, i12, i2]  # (numTx, 2)
        gram = w.conj().transpose(0, 1) @ w
        # the two layer columns are orthogonal and each has squared-norm 0.5.
        assert torch.allclose(gram, half_i2, atol=1e-12)


def test_codebook_rank1_cophasing_quadrature() -> None:
    """Rank-1 ``i2`` cycles QPSK co-phasing [1, j, -1, -j] on the second pol half."""
    w0 = type1_codebook(8, 4, 4, 4, 1, 3, 2, 0, 0)[:, 0]
    w1 = type1_codebook(8, 4, 4, 4, 1, 3, 2, 0, 1)[:, 0]
    # second polarization half (even rows) is rotated by j between i2=0 and i2=1.
    pol2_0 = w0[1::2]
    pol2_1 = w1[1::2]
    assert torch.allclose(pol2_1, 1j * pol2_0, atol=1e-12)
    # first polarization half (odd rows) is unchanged by the co-phasing index.
    assert torch.allclose(w0[0::2], w1[0::2], atol=1e-12)
