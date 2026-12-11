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

"""Regularized zero-forcing precoding and post-RZF SINR.

The single source of truth for both schedulers. `greedy/algorithm.py` imports
these names into its own globals so `benchmarks/` can rebind them there; the
RAT 1 phases call them directly, Phase 1 for one UE at a time and Phase 2b
jointly across co-scheduled layers.

Layers, not UEs, are the unit. A dual-layer UE contributes two columns, so a
caller stacking one group's beams gets one matrix and one SINR vector.

The regularization is a required argument with no default. Unregularized ZF is
not a supported mode, and regularization — not a condition-number reject rule
— is how the RAT 1 scheduler controls spatial closeness.

Both schedulers supply a positive, finite dimensionless coefficient that
multiplies the channel Gram matrix's real trace.
The optional SINR weight scales the desired signal power for link adaptation.
"""

from __future__ import annotations

import math

import torch

__all__ = ["post_rzf_sinr", "rzf_precoder", "rzf_sinr"]


def rzf_precoder(
    h_eff: torch.Tensor,
    regularization: float,
    gram: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-column normalized regularized-ZF precoder.

    ``W = H (Hᴴ H + reg·real(trace(Hᴴ H))·I)⁻¹``, each column then scaled by
    ``1/sqrt(real(colᴴ col)) * 1/sqrt(L)``, so the result carries unit total
    power split equally across layers.

    With ``L == 1`` the normalization cancels the regularization exactly and
    this returns ``h / ‖h‖`` — the max-ratio beamformer — for any positive
    value. Phase 1 relies on that: it evaluates one UE at a time, so its
    choice of regularization cannot change the ranking.

    Accepts a single ``(n_ports, L)`` matrix or a batched ``(*B, n_ports, L)``
    stack; the matrix axes are the last two and any leading axes are batched.
    Each matrix in a batch uses its own trace. Zero channel columns produce
    zero precoder columns instead of invalid normalization values.

    Args:
        h_eff: ``(*B, n_ports, L)`` complex effective channel, one column per
            co-scheduled layer. Expected noise-normalized, so that unit noise
            power is implicit in :func:`post_rzf_sinr`.
        regularization: Positive, finite, dimensionless coefficient multiplying
            the total channel power, ``real(trace(Hᴴ H))``; it is not an
            absolute diagonal increment or a mean over layers.
        gram: optional precomputed ``h_eff.conj().transpose(-2,-1) @ h_eff``,
            for callers that already built it (greedy's pairing loop computes
            it for the `rcond` gate). Never modified in place.

    Returns:
        ``(*B, n_ports, L)`` complex precoder with the input dtype and device.
        Each nonzero column has power ``1/L``; all-zero channels return zeros.

    Raises:
        ValueError: if ``regularization`` is nonpositive or nonfinite.
    """
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError(
            f"rzf regularization must be positive and finite, got {regularization!r}; "
            "unregularized ZF is not a supported mode"
        )
    n_layers = h_eff.shape[-1]
    if gram is None:
        gram = h_eff.conj().transpose(-2, -1) @ h_eff
    channel_power = gram.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1)
    # An all-zero channel needs an invertible matrix but transmits no power.
    channel_power = torch.where(channel_power > 0, channel_power, 1.0)
    p_mat = gram.clone()  # preserve caller's gram when passed in
    p_mat.diagonal(dim1=-2, dim2=-1).add_((regularization * channel_power).unsqueeze(-1))
    bf = h_eff @ torch.linalg.inv(p_mat)
    col_pow = (bf.conj() * bf).real.sum(dim=-2)  # real(col' col) per column
    scale = torch.where(col_pow > 0, col_pow.rsqrt(), 0.0) / math.sqrt(n_layers)
    return bf * scale.unsqueeze(-2)


def post_rzf_sinr(
    h_eff: torch.Tensor,
    precoder: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Post-RZF per-layer SINR against the channel the precoder was built for.

    ``diag(corr) .* weight ./ (1 + sum_offdiag(corr))`` for
    ``corr = |Hᴴ W|²``. Noise power is the ``1`` in the denominator, which is
    why ``h_eff`` must be noise-normalized. Residual cross-talk after
    regularized inversion is the leakage sum, so collinear layers self-limit
    rather than needing to be rejected.

    Score RAT 1 pairing on the **estimated** channel, from stored SRS beams,
    not on the realized channel the receiver later sees.

    Args:
        h_eff: ``(*B, n_ports, L)`` complex effective channel.
        precoder: ``(*B, n_ports, L)``, normally from :func:`rzf_precoder`
            with the same ``h_eff``.
        weight: optional ``(*B, L)`` real multiplier on the desired term,
            broadcastable. Greedy passes its OLLA offsets; Phase 1 passes the
            single-UE OLLA weight, which it only *reads* — that offset is
            still updated after receive. Omit for an unweighted SINR.

    Returns:
        ``(*B, L)`` real linear SINR per layer.
    """
    corr = (h_eff.conj().transpose(-2, -1) @ precoder).abs() ** 2  # (*B, L, L) real
    diag = corr.diagonal(dim1=-2, dim2=-1)
    off = corr.sum(dim=-1) - diag
    if weight is None:
        return diag / (1.0 + off)
    return diag * weight / (1.0 + off)


def rzf_sinr(
    h_eff: torch.Tensor,
    *,
    regularization: float,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(precoder, sinr)`` for one stack of co-scheduled layers.

    Convenience for the usual pairing call, which needs the precoder it scored
    with in order to commit an accepted group.

    Args:
        h_eff: ``(*B, n_ports, L)`` complex effective channel.
        regularization: Positive, finite, dimensionless trace multiplier, as in
            :func:`rzf_precoder`.
        weight: optional ``(*B, L)`` real multiplier, as in
            :func:`post_rzf_sinr`.

    Returns:
        ``(*B, n_ports, L)`` precoder and ``(*B, L)`` linear SINR.
    """
    precoder = rzf_precoder(h_eff, regularization)
    return precoder, post_rzf_sinr(h_eff, precoder, weight)
