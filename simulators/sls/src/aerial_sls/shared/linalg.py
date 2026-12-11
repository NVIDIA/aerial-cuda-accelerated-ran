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

"""Small numeric / linear-algebra helpers used across the codebase.

Most linalg maps directly to torch and is called inline:
``A @ B`` (batched matmul), ``x.conj().transpose(-2, -1)`` (Hermitian),
``torch.linalg.inv`` (batched inverse), ``torch.linalg.svd`` (batched SVD).
Only ``interp1_linear`` and ``rcond`` need their own small implementations;
:func:`hermitian_outer` names the one matrix idiom (``X·Xᴴ``) that recurs across
subsystems (interference / Rx spatial covariance), kept here as the single
source of truth rather than wrapping the plain Hermitian transpose.
"""

from __future__ import annotations

import torch

__all__ = ["extend_inv", "hermitian_outer", "interp1_linear", "rcond"]


def interp1_linear(xp: torch.Tensor, fp: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """1-D linear interpolation with endpoint-segment extrapolation.

    ``xp`` must be sorted ascending and contain at least two points. Queries below
    or above the sample range use the first or last segment respectively. Callers
    that require endpoint clamping must clamp the query before calling.

    The query is flattened to at least 1-D before gathering: a 0-dim ``x`` would
    make ``xp[idx]`` a *scalar* index, which forces a host sync
    (``aten._local_scalar_dense``) and breaks the ``torch.compile`` graph. The
    caller's original shape is restored on the way out, so the result is
    bit-identical to indexing ``x`` directly for any query shape.
    """
    xp = xp.flatten()
    fp = fp.flatten()
    xq = x.reshape(-1)
    idx = torch.searchsorted(xp, xq.contiguous(), right=True)
    idx = idx.clamp(1, xp.numel() - 1)
    x0 = xp[idx - 1]
    x1 = xp[idx]
    y0 = fp[idx - 1]
    y1 = fp[idx]
    denom = x1 - x0
    t = torch.where(denom != 0, (xq - x0) / denom, torch.zeros_like(xq))
    return (y0 + t * (y1 - y0)).reshape(x.shape)


def rcond(x: torch.Tensor) -> torch.Tensor:
    """Reciprocal 1-norm condition estimate — ``rcond(A)``.

    Implemented as ``1 / cond_1(A)``. Used by the scheduler to gate
    ill-conditioned effective-channel matrices.

    The condition number requires a matrix inverse (``cond_1`` solves against the
    identity), which at ``float32`` accumulates enough round-off to drift the
    estimate by ~2e-7 relative — visible as a non-scale-invariant ``rcond``. The
    matrices are small, so we evaluate the condition number in ``float64`` and
    cast back; this halves the estimate's drift and is a no-op on the ``float64``
    path (the remaining ~6e-8 is just ``float32`` storage of the scalar result).
    Note: upcasting to float64/complex128 is also faster on AMD EPYC (MKL dgetrf
    outperforms cgetrf for small matrices on this architecture).
    """
    upcast = torch.float64 if x.is_floating_point() else torch.complex128
    return torch.reciprocal(torch.linalg.cond(x.to(upcast), p=1)).to(x.real.dtype)


def extend_inv(h_eff_g: torch.Tensor, reg: float, inv_base: torch.Tensor) -> torch.Tensor:
    """``inv(h_eff_g.H @ h_eff_g + reg·I)`` using the **Schur complement**.

    The Schur complement (block matrix inversion) formula avoids factorizing
    the full ``(L+R)×(L+R)`` Gram when the top-left ``L×L`` inverse is
    already known.  Only an ``(R×R)`` sub-problem is solved:

    .. code-block:: text

        # Standard call — factorizes an (L+R)×(L+R) matrix:
        inv = torch.linalg.inv(h_eff_g.H @ h_eff_g + reg * I)   # O((L+R)³)

        # This function — only factorizes R×R when inv_base is cached:
        inv = extend_inv(h_eff_g, reg, inv_base)                 # O(L²R)

    The two are numerically equivalent (machine-ε difference); the speedup
    grows with L.  **The crossover point is roughly L≥20**: for smaller L,
    LAPACK's highly optimized small-matrix ``dgetrf`` beats the Python
    overhead of assembling the block inverse (≈8 batched matmuls + cat),
    so direct ``linalg.inv`` is faster in practice for the scheduler's
    L≤8 regime.

    The function infers L from ``inv_base.shape[-1]`` and R from
    ``h_eff_g.shape[-1] - L``.  The caller is responsible for keeping
    ``inv_base`` consistent (same ``reg``, same base channel).

    Args:
        h_eff_g:  ``(*B, n_ports, L+R)`` — extended effective-channel matrix,
                  where the first L columns match the base used for ``inv_base``.
        reg:      MMSE regularization scalar; must match the value used to
                  build ``inv_base``.
        inv_base: ``(L, L)`` — cached ``inv(h_base.H @ h_base + reg·I)``.
                  Broadcasts over the leading batch dims of ``h_eff_g``.

    Returns:
        ``(*B, L+R, L+R)`` Hermitian inverse, identical to
        ``torch.linalg.inv(h_eff_g.H @ h_eff_g + reg·I)``.
    """
    L = inv_base.shape[-1]
    h_base = h_eff_g[..., :L]  # (*B, n_ports, L)
    add = h_eff_g[..., L:]  # (*B, n_ports, R)

    Q = h_base.conj().transpose(-2, -1) @ add  # (*B, L, R)
    V = add.conj().transpose(-2, -1) @ add  # (*B, R, R)
    tmp = inv_base @ Q  # (*B, L, R)  — inv_base broadcast

    R = add.shape[-1]
    eye_r = torch.eye(R, dtype=add.dtype, device=add.device)
    SC = V + reg * eye_r - Q.conj().transpose(-2, -1) @ tmp  # (*B, R, R)
    SC_inv = torch.linalg.inv(SC)  # (*B, R, R)

    # Block inverse: [[UL, UR], [UR.H, LR]]
    ur = -(tmp @ SC_inv)  # (*B, L, R)
    ul = inv_base + tmp @ SC_inv @ tmp.conj().transpose(-2, -1)  # (*B, L, L)
    top = torch.cat([ul, ur], dim=-1)  # (*B, L, L+R)
    bot = torch.cat([ur.conj().transpose(-2, -1), SC_inv], dim=-1)  # (*B, R, L+R)
    return torch.cat([top, bot], dim=-2)  # (*B, L+R, L+R)


def hermitian_outer(x: torch.Tensor) -> torch.Tensor:
    """Hermitian outer product ``X · Xᴴ`` (the unnormalized spatial covariance).

    Equal to ``x @ x.conj().transpose(-2, -1)`` and batched over any leading
    axes (the matrix axes are the last two). This is the per-stream/per-beam
    interference- and Rx-covariance contribution accumulated by the receiver,
    the warmup feedback, and the attach's weak-interferer power — a single named
    idiom for those sites. Note this is the *outer* form ``X·Xᴴ`` (``(…, m, m)``
    for ``x`` of ``(…, m, n)``); the Gram form ``Xᴴ·X`` used by the scheduler's
    MMSE solve is left inline there.

    Args:
        x: complex tensor ``(*B, m, n)``.

    Returns:
        ``(*B, m, m)`` complex Hermitian tensor.
    """
    return x @ x.conj().transpose(-2, -1)
