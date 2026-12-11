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

"""Small numeric helpers private to the pathloss, LSP, and SSP models.

These helpers implement the shared matrix operations used by the 3GPP
large-scale-parameter models:

* :func:`sqrtm_sym` — the **principal matrix square root** of a real symmetric
  matrix, used for the (symmetric, positive-definite) 3GPP cross-correlation
  matrices. For a symmetric matrix the principal square root is the
  eigendecomposition form ``V·diag(sqrt(λ))·Vᵀ`` (a unique matrix function,
  independent of the algorithm). All the UMa cross-correlation matrices are
  positive-definite (smallest eigenvalue ≈ 2.6e-3), so the result is real; the
  complex branch is kept only to handle an indefinite input.

* :func:`colmajor_gather` / :func:`colmajor_scatter` — **column-major logical
  indexing**. ``A(mask) = v`` fills the ``true`` entries of ``mask`` (a 2-D
  logical) in column-major linear-index order with the vector ``v``;
  ``A(mask)`` reads them in the same order. torch is row-major, so we emulate
  the column-major linear index via ``A.t().reshape(-1)`` (transpose then
  row-major flatten ≡ original column-major flatten).
"""

from __future__ import annotations

import torch

__all__ = ["colmajor_gather", "colmajor_scatter", "sqrtm_sym"]


def sqrtm_sym(a: torch.Tensor) -> torch.Tensor:
    """Principal square root of a real **symmetric** matrix.

    Returns a real matrix when ``a`` is positive-semidefinite (the 3GPP case),
    or a complex matrix when ``a`` has negative eigenvalues.

    The eigendecomposition is taken in ``float64`` regardless of the package
    dtype: a ``float32`` ``eigh`` of these small correlation matrices is only
    accurate to ~1e-3 in the reconstruction ``S·S``, enough to bias the imposed
    LSP correlation. The matrices are tiny (≤7×7) and constant per scenario, so
    the upcast is free; the result is cast back to the input precision (a no-op
    for ``float64`` inputs).
    """
    out_dtype = a.dtype
    w, v = torch.linalg.eigh(a.to(torch.float64))
    if bool((w < 0).any()):
        cdtype = torch.complex128
        vc = v.to(cdtype)
        s = (vc * torch.sqrt(w.to(cdtype))) @ vc.conj().transpose(-2, -1)
        return s.to(torch.complex128 if out_dtype == torch.float64 else torch.complex64)
    s = (v * torch.sqrt(w)) @ v.transpose(-2, -1)
    return s.to(out_dtype)


def colmajor_gather(a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``a(mask)`` — read the masked entries of ``a`` in column-major order.

    ``a`` and ``mask`` are 2-D with the same shape; returns a 1-D tensor of the
    ``nnz(mask)`` selected values ordered by column-major linear index.
    """
    return a.t().reshape(-1)[mask.t().reshape(-1)]


def colmajor_scatter(base: torch.Tensor, mask: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """``base(mask) = values`` (column-major), returned as a new tensor.

    ``values`` is 1-D of length ``nnz(mask)``, ordered to match the column-major
    traversal of ``mask``.
    """
    n_rows, n_cols = mask.shape
    flat = base.t().reshape(-1).clone()
    flat[mask.t().reshape(-1)] = values.to(flat.dtype)
    return flat.reshape(n_cols, n_rows).t()
