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

"""EESM-based PHY abstraction (``phy_abs_method = 2``).

Provides the tx-side (:func:`eesm_tx`) and rx-side (:func:`eesm_rx`) EESM kernels.

Effective SINR (dB):  ``sinr_eff = 10*log10(-beta * log(mean(exp(-sinr/beta))))``
then curve lookup for the derived MCS/layers/base-graph/CBS key. The cuPHY
model uses logit interpolation and actual code-block composition:
``bler = 1 - (1 - code_bler)^num_code_blocks``.

Both functions are real-valued and pure-tensor. ``sinr`` is the *linear*
post-processing SINR; the curves' x-axis is in dB.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence

import torch

from .parameters import EesmTables, PhyParams

__all__ = [
    "eesm_bler",
    "eesm_bler_grouped",
    "eesm_bler_prefixes",
    "eesm_rx",
    "eesm_rx_batched",
    "eesm_tx",
]


def _physical_prb_index(count: int | torch.Tensor, maximum: int) -> int | torch.Tensor:
    """Validate physical PRB counts and return their zero-based table indices."""
    if isinstance(count, torch.Tensor):
        if count.dtype == torch.bool or count.is_floating_point() or count.is_complex():
            raise TypeError("num_physical_prbs must contain non-boolean integers")
        valid = bool(((count >= 1) & (count <= maximum)).all())
    else:
        if isinstance(count, bool):
            raise TypeError("num_physical_prbs must be a non-boolean integer")
        try:
            count = operator.index(count)
        except TypeError as exc:
            raise TypeError("num_physical_prbs must be a non-boolean integer") from exc
        valid = 1 <= count <= maximum
    if not valid:
        raise ValueError(f"num_physical_prbs must be in 1..{maximum}, got {count}")
    return count - 1


def _bler_from_curves_batched(
    tables: EesmTables | PhyParams,
    sinr_eff: torch.Tensor,
    curve_indices: torch.Tensor,
) -> torch.Tensor:
    """Evaluate selected ragged curves over a matching effective-SINR tensor.

    Each index selects one padded curve, using its true length for brackets
    and endpoints, with logit interpolation and BLER=1 below support.
    """
    indices = curve_indices.to(device=sinr_eff.device, dtype=torch.long)
    xs = tables.bler_sinr_x[indices]
    ys = tables.bler_sinr_y[indices]
    lengths = tables.bler_sinr_len[indices].to(sinr_eff.device)
    leading = sinr_eff.ndim - indices.ndim
    if leading < 0:
        raise ValueError("curve-index rank cannot exceed effective-SINR rank")
    shape = (1,) * leading + xs.shape
    xs = xs.reshape(shape).expand(*sinr_eff.shape, xs.shape[-1])
    ys = ys.reshape(shape).expand(*sinr_eff.shape, ys.shape[-1])
    lengths = lengths.reshape((1,) * leading + lengths.shape).expand(sinr_eff.shape)
    x_first = xs[..., 0]
    last = (lengths - 1).unsqueeze(-1)
    x_last = xs.gather(-1, last).squeeze(-1)
    q = sinr_eff.clamp(min=x_first, max=x_last)

    # right-side bin index = count of nodes <= q (== searchsorted right=True),
    # then clamp to [1, len-1] so the bracket [idx-1, idx] is a real segment.
    idx = (xs <= q.unsqueeze(-1)).sum(dim=-1)  # (*B, M)
    idx = idx.clamp(min=1).minimum(lengths - 1)  # (*B, M)

    lo = (idx - 1).unsqueeze(-1)
    hi = idx.unsqueeze(-1)
    x0 = xs.gather(-1, lo).squeeze(-1)
    x1 = xs.gather(-1, hi).squeeze(-1)
    y0 = ys.gather(-1, lo).squeeze(-1)
    y1 = ys.gather(-1, hi).squeeze(-1)
    y0 = torch.logit(y0)
    y1 = torch.logit(y1)
    denom = x1 - x0
    t = torch.where(denom != 0, (q - x0) / denom, torch.zeros_like(q))
    result = y0 + t * (y1 - y0)
    result = torch.sigmoid(result)
    return torch.where(sinr_eff < x_first, torch.ones_like(result), result)


def _physical_width_index(
    tables: EesmTables | PhyParams,
    num_allocations: int | torch.Tensor,
    num_physical_prbs: int | torch.Tensor | None,
) -> int | torch.Tensor:
    """Return the zero-based physical-width index for a PHY query."""
    width = (
        num_allocations * tables.allocation_size_rbs
        if num_physical_prbs is None
        else num_physical_prbs
    )
    return _physical_prb_index(width, tables.code_block_count_by_prb_count.shape[-1])


def _compose_transport_bler(code_bler: torch.Tensor, code_blocks: torch.Tensor) -> torch.Tensor:
    """Compose equal-code-block error probabilities into transport-block BLER."""
    finite = -torch.expm1(code_blocks * torch.log1p(-code_bler))
    return torch.where(code_bler >= 1, torch.ones_like(finite), finite).clamp(0, 1)


def _effective_sinr(sinr_pooled: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
    """Pool each unpadded linear-SINR row into one effective dB value per MCS."""
    num_vals = sinr_pooled.shape[-1]
    s = sinr_pooled.to(betas.dtype)
    sum_exp = torch.exp(-s.unsqueeze(-2) / betas.unsqueeze(-1)).sum(dim=-1)
    return 10.0 * torch.log10(-betas * torch.log(sum_exp / num_vals))


def eesm_bler_grouped(
    groups: Sequence[tuple[torch.Tensor, int, int]], tables: EesmTables | PhyParams
) -> torch.Tensor:
    """Pool unequal histories separately and decode their BLER curves together.

    Args:
        groups: Nonempty sequence of ``(samples, rank, num_allocations)`` tuples.
            ``samples`` is ``(batch, sample_count)`` linear SINR, without padding;
            each group may have a different sample count, layer rank, and nominal
            allocation count. Samples and tables must share a device.
        tables: EESM calibration and physical-width code-block/curve tables.

    Returns:
        ``(sum(batch), num_mcs)`` transport-block BLER in input group/row order,
        on the samples' device with the PHY table dtype.

    Raises:
        ValueError: If groups are empty or a rank or allocation width is out of range.
        TypeError: If a rank or allocation count is not a non-boolean integer.
    """
    if not groups:
        raise ValueError("at least one SINR group is required")
    effective, ranks, counts = [], [], []
    for samples, rank, count in groups:
        if isinstance(rank, bool) or isinstance(count, bool):
            raise TypeError("rank and allocation count must be non-boolean integers")
        layer_count, allocation_count = operator.index(rank), operator.index(count)
        if not 1 <= layer_count <= tables.code_block_count_by_prb_count.shape[1]:
            raise ValueError("rank is outside the EESM table range")
        effective.append(_effective_sinr(samples, tables.beta_values))
        ranks.extend([layer_count - 1] * samples.shape[0])
        counts.extend([allocation_count] * samples.shape[0])
    sinr_eff = torch.cat(effective)
    stream_indices = torch.tensor(ranks, device=sinr_eff.device, dtype=torch.long)
    allocations = torch.tensor(counts, device=sinr_eff.device)
    widths = _physical_width_index(tables, allocations, None)
    code_blocks = tables.code_block_count_by_prb_count[:, stream_indices, widths].T
    curves = tables.curve_index_by_prb_count[:, stream_indices, widths].T
    code_bler = _bler_from_curves_batched(tables, sinr_eff, curves)
    return _compose_transport_bler(code_bler, code_blocks)


def eesm_bler(
    sinr_pooled: torch.Tensor,
    tables: EesmTables | PhyParams,
    num_streams: int,
    num_allocations: int,
    *,
    num_physical_prbs: int | None = None,
) -> torch.Tensor:
    """Batched tx-side EESM BLER — one value per MCS, per pooled SINR set.

    The effective-SINR pooling is over the **last** axis (``num_vals`` post-BF
    SINR samples per evaluation); any leading axes are an independent batch, so
    the per-MCS ragged-curve lookup is amortised across the whole batch (the
    scheduler evaluates all per-PRBG allocations of a UE in one call). With a
    trivial batch this is bit-identical to the scalar
    :func:`eesm_tx`.

    ``num_allocations`` counts nominal allocations; ``num_physical_prbs`` overrides
    it with the physical width used for curve and code-block-count selection.

    Args:
        sinr_pooled: ``(*B, num_vals)`` linear SINR; pooled over ``num_vals``.
        tables: :class:`EesmTables` with code-block counts and BLER curves.
        num_streams: Spatial layer count for the code-block-count table column,
            within its supported rank range and constant across the batch.
        num_allocations: Number of nominal allocations, used unless a physical width is given.
        num_physical_prbs: Physical transmission width, overriding ``num_allocations``
            for curve and code-block sizing.

    Returns:
        ``(*B, numMcs)`` transport-block BLER in ``[0, 1]``, one per
        candidate MCS, on the input device with the PHY table dtype.

    Raises:
        TypeError: If the resolved physical width is not a non-boolean integer.
        ValueError: If the resolved physical width falls outside the table range.
    """
    sinr_eff = _effective_sinr(sinr_pooled, tables.beta_values)

    index = _physical_width_index(tables, num_allocations, num_physical_prbs)
    stream_index = num_streams - 1
    code_blocks = tables.code_block_count_by_prb_count[:, stream_index, index]
    curve_indices = tables.curve_index_by_prb_count[:, stream_index, index]
    bler_curve = _bler_from_curves_batched(tables, sinr_eff, curve_indices)
    return _compose_transport_bler(bler_curve, code_blocks)


def eesm_bler_prefixes(
    sinr: torch.Tensor, tables: EesmTables | PhyParams, *, decision_threshold: float
) -> torch.Tensor:
    """Evaluate all physical PRB prefixes with shared EESM exponential sums.

    Prefix sums replace repeated reductions over overlapping frequency ranges.
    Width-specific curves and code-block counts are evaluated together. Widths
    whose BLER threshold decisions may depend on reduction rounding are checked
    again with :func:`eesm_bler` and its original summation order.

    Args:
        sinr: Nonnegative linear SINR, shaped ``(PRB, layer)``, with one sample
            per physical PRB and layer; samples and tables must share a device.
        tables: EESM calibration and physical-width code-block/curve tables.
        decision_threshold: Strict BLER threshold used by the caller to decide
            whether an MCS is supported.

    Returns:
        ``(PRB, num_mcs)`` transport-block BLER in the table dtype and device;
        row ``w - 1`` evaluates the first ``w`` PRBs at their exact width.
        Values away from the decision boundary may differ from separate
        reductions by floating-point rounding.

    Raises:
        ValueError: The SINR shape, layer count or PRB count is outside the tables.
    """
    max_rank, max_width = tables.code_block_count_by_prb_count.shape[1:]
    if sinr.ndim != 2 or not 1 <= sinr.shape[1] <= max_rank:
        raise ValueError(f"sinr must have shape (PRB, layer) with 1..{max_rank} layers")
    width, rank = sinr.shape
    if not 1 <= width <= max_width:
        raise ValueError(f"PRB count must be in 1..{max_width}, got {width}")
    beta = tables.beta_values
    samples = sinr.to(beta.dtype).reshape(-1)
    sums = torch.exp(-samples[:, None] / beta).cumsum(dim=0)[rank - 1 :: rank]
    counts = torch.arange(1, width + 1, device=sinr.device, dtype=beta.dtype)[:, None] * rank
    mean = sums / counts
    # Enclose both positive-sum reduction orders before checking the strict BLER decision.
    error = 4 * torch.finfo(beta.dtype).eps * (counts + 2)
    means = torch.stack((mean * (1 - error), mean, mean * (1 + error)), dim=1)
    effective = 10.0 * torch.log10(-beta * torch.log(means.clamp(max=1)))
    curves = tables.curve_index_by_prb_count[:, rank - 1, :width].T[:, None, :]
    blocks = tables.code_block_count_by_prb_count[:, rank - 1, :width].T[:, None, :]
    bler = _compose_transport_bler(_bler_from_curves_batched(tables, effective, curves), blocks)
    decisions = bler < decision_threshold
    uncertain = (decisions[:, 0] != decisions[:, 2]).any(dim=-1)
    result = bler[:, 1].clone()
    for index in uncertain.nonzero().flatten().tolist():
        result[index] = eesm_bler(
            sinr[: index + 1].reshape(-1), tables, rank, 1, num_physical_prbs=index + 1
        )
    return result


def eesm_tx(
    sinr: torch.Tensor,
    tables: EesmTables | PhyParams,
    num_allocations: int,
    *,
    num_physical_prbs: int | None = None,
) -> torch.Tensor:
    """TX-side EESM BLER, one per candidate MCS.

    Pools all SINR samples into one effective-SINR evaluation and returns one
    BLER per candidate MCS.  Called by the scheduler for MCS selection (all-MCS
    sweep against the target BLER).

    Args:
        sinr: Linear SINR samples of shape ``(num_samples, num_streams)``;
            all samples are pooled and the last dimension selects the rank.
        tables: :class:`EesmTables` with code-block counts and BLER curves.
        num_allocations: Number of nominal allocations, used unless a physical width is given.
        num_physical_prbs: Optional physical width for curve and code-block selection.

    Returns:
        ``(numMcs,)`` transport-block BLER in ``[0, 1]``, one per candidate
        MCS, on the input device with the PHY table dtype.

    Raises:
        TypeError: If the resolved physical width is not a non-boolean integer.
        ValueError: If the resolved physical width falls outside the table range.
    """
    return eesm_bler(
        sinr.reshape(-1),
        tables,
        sinr.shape[-1],
        num_allocations,
        num_physical_prbs=num_physical_prbs,
    )


def eesm_rx(
    sinr: torch.Tensor,
    tables: EesmTables | PhyParams,
    n_rx_tx: int,
    mcs: int,
    num_allocations: int,
    *,
    num_physical_prbs: int | None = None,
) -> torch.Tensor:
    """RX-side EESM BLER for a single MCS.

    The per-``nRxTx`` partitioned sum equals a sum over all SINR samples, so the
    effective SINR is the single-MCS form of the TX side; ``nRxTx`` only sets the
    per-block stream count used to index the code-block table.

    Called by the receiver to compute the BLER of the actual transmission at the
    scheduled MCS.  Independently implemented — does not call :func:`eesm_tx`.

    Args:
        sinr: linear SINR, ``(num_samples, numStreams * nRxTx)``.
        tables: :class:`EesmTables` with code-block counts and BLER curves.
        n_rx_tx: number of Rx-Tx blocks (``size(sinr,2) = numStreams * nRxTx``).
        mcs: Standard MCS index in 0..27; -1 is not a transmission.
        num_allocations: Number of nominal allocations, used unless a physical width is given.
        num_physical_prbs: Optional physical width for curve and code-block selection.

    Returns:
        Scalar transport-block BLER tensor in ``[0, 1]``, on the input device
        with the PHY table dtype.

    Raises:
        TypeError: If the resolved physical width is not a non-boolean integer.
        ValueError: If MCS or the resolved physical width falls outside the table range.
    """
    n_rx_tx = int(n_rx_tx)
    num_streams = sinr.shape[1] // n_rx_tx
    if not 0 <= mcs < tables.beta_values.numel():
        raise ValueError(f"mcs must be in 0..{tables.beta_values.numel() - 1}, got {mcs}")
    beta = tables.beta_values[mcs]

    index = _physical_width_index(tables, num_allocations, num_physical_prbs)
    mcs_index = mcs
    stream_index = num_streams - 1
    code_blocks = tables.code_block_count_by_prb_count[mcs_index, stream_index, index]
    sinr_flat = sinr.reshape(-1).to(tables.beta_values.dtype)
    total = sinr_flat.numel()
    sinr_eff = 10.0 * torch.log10(-beta * torch.log(torch.exp(-sinr_flat / beta).sum() / total))
    curve_index = tables.curve_index_by_prb_count[mcs_index, stream_index, index]
    bler_curve = _bler_from_curves_batched(tables, sinr_eff, curve_index)
    return _compose_transport_bler(bler_curve, code_blocks)


def eesm_rx_batched(
    sinr: torch.Tensor,
    num_samples: torch.Tensor,
    tables: EesmTables | PhyParams,
    *,
    num_streams: torch.Tensor,
    mcs: torch.Tensor,
    num_allocations: torch.Tensor,
    num_physical_prbs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate heterogeneous receiver processes in one padded batch.

    Width tensors contain one count per process; ``num_physical_prbs``
    overrides nominal allocation counts for curve and code-block selection.
    All input tensors and tables must reside on the same configured device.

    Args:
        sinr: Linear SINR samples of shape ``(num_processes, max_samples)``.
            Valid samples occupy the start of each row; padding must be finite.
            Samples are converted to the PHY table dtype for pooling.
        num_samples: Integer tensor of shape ``(num_processes,)`` giving the
            positive valid sample count in each row, at most ``max_samples``.
        tables: EESM beta values, curve indices, code-block counts, and padded
            BLER curves for the cuPHY abstraction.
        num_streams: Integer tensor of shape ``(num_processes,)`` with each
            transmission's layer count, within the table's supported rank range.
        mcs: Integer tensor of shape ``(num_processes,)`` with standard MCS
            indices in ``0..numMcs-1``; -1 is not a transmission.
        num_allocations: Integer tensor of shape ``(num_processes,)`` with
            nominal allocation counts used when physical widths are omitted.
        num_physical_prbs: Optional non-boolean integer tensor of shape
            ``(num_processes,)`` containing physical PRB widths in the table's
            supported range; otherwise width is allocation count times
            ``tables.allocation_size_rbs``.

    Returns:
        Transport-block BLER tensor of shape ``(num_processes,)``, in ``[0, 1]``,
        on the input device with the PHY table dtype. Each row pools
        only valid samples and uses its own MCS, rank, and transmission width.

    Raises:
        TypeError: If resolved physical widths have a non-integer or boolean dtype.
        ValueError: If any MCS or resolved physical width falls outside the table range.
    """
    if not bool(((mcs >= 0) & (mcs < tables.beta_values.numel())).all()):
        raise ValueError(f"mcs must be in 0..{tables.beta_values.numel() - 1}, got {mcs}")
    mcs_idx = mcs
    stream_idx = num_streams - 1
    beta = tables.beta_values[mcs_idx]

    mask = torch.arange(sinr.shape[1], device=sinr.device)[None] < num_samples[:, None]
    sum_exp = (torch.exp(-sinr.to(tables.beta_values.dtype) / beta[:, None]) * mask).sum(dim=-1)
    sinr_eff = 10.0 * torch.log10(-beta * torch.log(sum_exp / num_samples))

    index = _physical_width_index(tables, num_allocations, num_physical_prbs)
    code_blocks = tables.code_block_count_by_prb_count[mcs_idx, stream_idx, index]
    curve_indices = tables.curve_index_by_prb_count[mcs_idx, stream_idx, index]
    bler_curve = _bler_from_curves_batched(tables, sinr_eff, curve_indices)
    return _compose_transport_bler(bler_curve, code_blocks)
