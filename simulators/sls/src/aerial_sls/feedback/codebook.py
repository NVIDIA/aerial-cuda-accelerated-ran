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

"""5G NR Type-I single-panel codebook (CodebookMode = 1).

Builds the ``W_cb`` codebook tensors and the array-size metadata.

Rank-2 storage retains ``i13 = 3`` for each ``(i11, i12, i2)`` cell, giving
a beam offset of ``3*O1`` rather than the table's ``2*O1``.

:func:`flatten_for_search` flattens the trailing ``(N1*O1, N2*O2, num_i2)``
dimensions in column-major order, with ``i11`` varying fastest.
:func:`unravel_beam_index` maps a linear index back to ``(i11, i12, i2)``.

Beam convention: ``numTx = 2*N1*N2`` rows, with the two polarizations
interleaved (odd rows = +pol, even rows = -pol).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch

from ..runtime import RuntimeContext

__all__ = [
    "Codebooks",
    "build_codebooks",
    "flatten_for_search",
    "type1_codebook",
    "unravel_beam_index",
]


@dataclass(frozen=True)
class Codebooks:
    """Type-I codebooks for ranks 1 and 2.

    ``rank1`` is ``(numTx, N1*O1, N2*O2, num_i2)`` and ``rank2`` is
    ``(numTx, 2, N1*O1, N2*O2, num_i2)`` complex tensors.
    ``array_size_*`` give the trailing beam-grid dims ``[N1*O1, N2*O2, num_i2]``.

    Args:
        rank1: Complex rank-one precoders shaped ``(numTx, N1*O1, N2*O2, 4)``.
        rank2: Complex rank-two precoders shaped ``(numTx, 2, N1*O1, N2*O2, 2)``,
            on the same device and in the same complex dtype as ``rank1``.
        array_size_rank1: Rank-one beam-grid dimensions ``(N1*O1, N2*O2, 4)``.
        array_size_rank2: Rank-two beam-grid dimensions ``(N1*O1, N2*O2, 2)``.
    """

    rank1: torch.Tensor
    rank2: torch.Tensor
    array_size_rank1: tuple[int, int, int]
    array_size_rank2: tuple[int, int, int]


def type1_codebook(
    n1: int,
    n2: int,
    o1: int,
    o2: int,
    n_layer: int,
    i11: int,
    i12: int,
    i13: int,
    i2: int,
    *,
    runtime: RuntimeContext | None = None,
) -> torch.Tensor:
    """One Type-I precoder ``W_f`` of shape ``(2*N1*N2, n_layer)``.

    ``i11/i12`` select the 2-D DFT beam (``k1=i11``, ``k2=i12``); the horizontal
    beam offset applied is ``k1 + i13*O1`` (note: ``i13`` enters the *phase*).
    ``i2`` selects the co-phasing (rank 1: ``[1,1j,-1,-1j]``; rank 2:
    ``[1,-1]``).

    Args:
        n1: Number of elements along the first panel axis.
        n2: Number of elements along the second panel axis.
        o1: DFT oversampling factor along the first axis.
        o2: DFT oversampling factor along the second axis.
        n_layer: Number of spatial layers, either one or two.
        i11: First-axis beam index.
        i12: Second-axis beam index.
        i13: First-axis beam-offset index.
        i2: Polarization co-phasing index.
        runtime: Tensor device and precision; defaults to CPU float32.

    Returns:
        Complex precoder shaped ``(2*n1*n2, n_layer)`` in the runtime precision.

    Raises:
        ValueError: The requested layer count is unsupported.
    """
    runtime = RuntimeContext(device="cpu") if runtime is None else runtime
    np_pol = 2
    nt = np_pol * n1 * n2
    k1, k2 = i11, i12

    # beam[a, b] over the 2-D DFT grid (a = m1 = 0..N1-1, b = m2 = 0..N2-1).
    a = torch.arange(n1, dtype=runtime.real_dtype, device=runtime.device).reshape(n1, 1)
    b = torch.arange(n2, dtype=runtime.real_dtype, device=runtime.device).reshape(1, n2)
    phase = 2 * math.pi * (a * (k1 + i13 * o1) / (n1 * o1) + b * k2 / (n2 * o2))
    beam = (1.0 / math.sqrt(np_pol * n1 * n2)) * torch.polar(torch.ones_like(phase), phase)

    # reshape(beam, N1*N2, 1) is column-major (a varies fastest).
    u = beam.transpose(0, 1).reshape(n1 * n2)
    zeros = torch.zeros_like(u)
    u_plus = torch.cat([u, zeros])
    u_minus = torch.cat([zeros, u])

    if n_layer == 1:
        phi = torch.tensor([1, 1j, -1, -1j], dtype=runtime.complex_dtype, device=runtime.device)
        c = phi[i2]
        w = (u_plus + c * u_minus).reshape(nt, 1)
    elif n_layer == 2:
        phi = torch.tensor([1, -1], dtype=runtime.complex_dtype, device=runtime.device)
        c = phi[i2]
        top = torch.stack([u, u], dim=1)
        bot = torch.stack([c * u, -c * u], dim=1)
        w = (1.0 / math.sqrt(2)) * torch.cat([top, bot], dim=0)
    else:
        raise ValueError("This codebook only supports 1 or 2 layers.")

    # W_f: interleave the two polarization halves (odd rows = first half).
    w_f = torch.empty_like(w)
    w_f[0::2, :] = w[: nt // 2, :]
    w_f[1::2, :] = w[nt // 2 :, :]
    return w_f


@functools.lru_cache(maxsize=8)
def _build_codebooks_cached(
    n1: int, n2: int, o1: int, o2: int, runtime: RuntimeContext
) -> Codebooks:
    """Device/dtype-keyed memo for :func:`build_codebooks`.

    The codebook is a pure function of ``(n1, n2, o1, o2)`` and the active
    device/complex dtype, but assembling it is ~6k :func:`type1_codebook` calls
    (~1.4 s for the 64-TXRU default). ``build_params`` is invoked on every
    ``drop_ues`` / ``gen_drop`` / ``run`` call, so without this memo each
    ``.run()`` pays the full rebuild before the slot loop even starts. The
    returned :class:`Codebooks` is a frozen dataclass whose tensors are only
    ever read (feedback uses non-mutating ``permute``/``reshape`` views), so the
    cached instance is safe to share across callers.
    """
    return _build_codebooks_impl(n1, n2, o1, o2, runtime=runtime)


def build_codebooks(
    n1: int = 8,
    n2: int = 4,
    o1: int = 4,
    o2: int = 4,
    *,
    runtime: RuntimeContext | None = None,
) -> Codebooks:
    """Assemble rank-1 and rank-2 codebooks (cached per device/dtype).

    Defaults ``N1=8, N2=4, O1=O2=4`` are the in-scope 5G config
    (``numTx = 2*N1*N2 = 64``). The result is memoized on
    ``(n1, n2, o1, o2, runtime)`` — see :func:`_build_codebooks_cached`.

    Args:
        n1: Number of elements along the first panel axis.
        n2: Number of elements along the second panel axis.
        o1: DFT oversampling factor along the first axis.
        o2: DFT oversampling factor along the second axis.
        runtime: Tensor device and precision; defaults to CPU float32.

    Returns:
        Cached rank-one and rank-two complex codebooks in the runtime precision,
        including the trailing beam-grid dimensions.
    """
    runtime = RuntimeContext(device="cpu") if runtime is None else runtime
    return _build_codebooks_cached(n1, n2, o1, o2, runtime)


def _build_rank1(n1: int, n2: int, o1: int, o2: int, *, runtime: RuntimeContext) -> torch.Tensor:
    """Rank-1 codebook ``(numTx, N1*O1, N2*O2, 4)`` (4 co-phasing values)."""
    num_tx = 2 * n1 * n2
    d11, d12 = n1 * o1, n2 * o2
    rank1 = torch.zeros(num_tx, d11, d12, 4, dtype=runtime.complex_dtype, device=runtime.device)
    for i11 in range(d11):
        for i12 in range(d12):
            for i2 in range(4):
                rank1[:, i11, i12, i2] = type1_codebook(
                    n1, n2, o1, o2, 1, i11, i12, 0, i2, runtime=runtime
                )[:, 0]
    return rank1


def _build_rank2(n1: int, n2: int, o1: int, o2: int, *, runtime: RuntimeContext) -> torch.Tensor:
    """Rank-2 codebook ``(numTx, 2, N1*O1, N2*O2, 2)`` (2 co-phasing values).

    Only ``i13 = 3`` is retained per ``(i11, i12, i2)`` cell.
    """
    num_tx = 2 * n1 * n2
    d11, d12 = n1 * o1, n2 * o2
    rank2 = torch.zeros(num_tx, 2, d11, d12, 2, dtype=runtime.complex_dtype, device=runtime.device)
    for i11 in range(d11):
        for i12 in range(d12):
            # Rank-2 storage retains i13=3 and two co-phasing values for each beam.
            for i13 in range(4):
                for i2 in range(2):
                    rank2[:, :, i11, i12, i2] = type1_codebook(
                        n1, n2, o1, o2, 2, i11, i12, i13, i2, runtime=runtime
                    )
    return rank2


def _build_codebooks_impl(
    n1: int, n2: int, o1: int, o2: int, *, runtime: RuntimeContext
) -> Codebooks:
    """Assemble rank-1 and rank-2 codebooks.

    Rank-2 storage retains ``i13 = 3`` per ``(i11, i12, i2)`` cell.
    """
    host_runtime = RuntimeContext(device="cpu", dtype=runtime.real_dtype)
    d11, d12 = n1 * o1, n2 * o2
    return Codebooks(
        rank1=_build_rank1(n1, n2, o1, o2, runtime=host_runtime).to(runtime.device),
        rank2=_build_rank2(n1, n2, o1, o2, runtime=host_runtime).to(runtime.device),
        array_size_rank1=(d11, d12, 4),
        array_size_rank2=(d11, d12, 2),
    )


def flatten_for_search(w_cb: torch.Tensor, n_layer: int) -> torch.Tensor:
    """Flatten codebook beam axes in column-major order.

    Rank 1: ``(numTx, d11, d12, num_i2)`` → ``(numTx, d11*d12*num_i2)``.
    Rank 2: ``(numTx, 2, d11, d12, num_i2)`` → ``(numTx, 2, d11*d12*num_i2)``.
    The flattened axis runs with ``i11`` fastest, then ``i12``, then ``i2`` —
    a column-major reshape (achieved by reversing the trailing dims before a
    row-major reshape).

    Args:
        w_cb: Complex codebook tensor shaped ``(numTx, d11, d12, num_i2)``
            for rank one or ``(numTx, 2, d11, d12, num_i2)`` for rank two.
        n_layer: Number of spatial layers, either one or two.

    Returns:
        Complex tensor shaped ``(numTx, d11*d12*num_i2)`` for rank one or
        ``(numTx, 2, d11*d12*num_i2)`` for rank two, with the input dtype and
        device. The flattened beam index varies fastest along ``i11``.

    Raises:
        ValueError: ``n_layer`` is neither one nor two.
    """
    if n_layer == 1:
        num_tx = w_cb.shape[0]
        return w_cb.permute(0, 3, 2, 1).reshape(num_tx, -1)
    if n_layer == 2:
        num_tx = w_cb.shape[0]
        return w_cb.permute(0, 1, 4, 3, 2).reshape(num_tx, 2, -1)
    raise ValueError("n_layer must be 1 or 2")


def unravel_beam_index(linear_idx: int, array_size: tuple[int, int, int]) -> tuple[int, int, int]:
    """Map a 0-based linear index from :func:`flatten_for_search` to ``(i11, i12, i2)``.

    Inverse of the column-major collapse over ``(N1*O1, N2*O2, num_i2)``.
    """
    d11, d12, _ = array_size
    i11 = linear_idx % d11
    i12 = (linear_idx // d11) % d12
    i2 = linear_idx // (d11 * d12)
    return i11, i12, i2
