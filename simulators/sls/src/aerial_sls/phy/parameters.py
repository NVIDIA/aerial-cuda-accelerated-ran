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

"""Rank-1/2 EESM parameters for the NVIDIA cuPHY abstraction.

The shared ``MCS_TABLE`` supplies the modulation and coding rows from
[TS 38.214 V17.2.0, Table 5.1.3.1-2](
https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/17.02.00_60/ts_138214v170200p.pdf#page=35).
TBS quantization follows section 5.1.3.2 of that specification; transport-block
CRC, base-graph selection, and code-block segmentation follow
[TS 38.212 V17.2.0, sections 5.2.2 and 7.2.1-7.2.3](
https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/17.02.00_60/ts_138212v170200p.pdf#page=113).
The sizing implementation lives in ``segmentation.py``.

``_tbs_tables`` uses ``N_info = rank * n_re * allocations * Q_m * R``;
``n_re`` is the data-RE budget per allocation, not a bandwidth in MHz.
Sizing uses plain Python arithmetic; results use the configured PyTorch device
and dtype. The reconstructed curve bank and default parameters are built lazily
and cached, not constructed at module import.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch

from ..runtime import RuntimeContext
from .awgn_curves import reconstruct_raw_curve, resolve_curve_key
from .mcs_tables import MCS_TABLE
from .segmentation import SMALL_TBS_TABLE, segment_transport_block
from .segmentation import transport_block_size as _tbs_from_ninfo
from .table_loader import AwgnCurveKey, PhyAbstractionBundle, load_phy_abstraction_bundle

__all__ = [
    "MCS_TABLE",
    "TABLE_BG2",
    "EesmTables",
    "PhyParams",
    "build_phy_params",
    "default_phy_params",
]

# TS 38.214 Table 5.1.3.2-1 (TBS for N_info <= 3824).
TABLE_BG2: list[int] = list(SMALL_TBS_TABLE)


# Tables are indexed by MCS, rank minus one, and allocation count minus one.
type _McsRankAllocationTable = list[list[list[int]]]
type _TbsTables = tuple[
    _McsRankAllocationTable,
    _McsRankAllocationTable,
    _McsRankAllocationTable,
    _McsRankAllocationTable,
]
type _CuphyCurveBank = tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]
type _CuphyCurveTables = tuple[
    tuple[AwgnCurveKey, ...],
    list[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


@dataclass(frozen=True)
class EesmTables:
    """Tensors consumed by the EESM math — the only inputs eesm_bler/eesm_tx/eesm_rx need.

    Extracted from PhyParams so that the EESM functions take only what they use and
    do not carry scheduling tables (tbs, mcs_table, base_graph) as implicit baggage.
    Access via ``p.phy.eesm_tables``.

    ``code_block_count_by_prb_count[..., n - 1]`` counts code blocks
    for exactly ``n`` physical PRBs.
    """

    allocation_size_rbs: int
    beta_values: torch.Tensor  # (numMcs,)
    code_block_count_by_prb_count: torch.Tensor  # (numMcs, maxRank, maxRbs)
    curve_index_by_prb_count: torch.Tensor  # (numMcs, maxRank, maxRbs)
    bler_sinr_x: torch.Tensor  # (numCurves, maxLen) SINR-dB grid, right-padded
    bler_sinr_y: torch.Tensor  # (numCurves, maxLen) BLER values, right-padded
    bler_sinr_len: torch.Tensor  # (numCurves,) true curve length (long)


@dataclass(frozen=True)
class PhyParams:
    """Method-2 PHY-abstraction tables consumed by the EESM functions.

    Tables use the configured real dtype. ``code_block_count``, ``tbs``, and
    ``base_graph`` are shaped ``(numMcs, maxRank, maxAllocs)``. ``bler_sinr``
    contains read-only views of the 4,807 cuPHY runtime curves, sharing storage
    with the dense curve bank.
    Tables ending in ``by_prb_count`` use physical widths: entry ``n - 1``
    describes a transport block spanning exactly ``n`` PRBs.
    """

    allocation_size_rbs: int
    beta_values: torch.Tensor  # (numMcs,)
    beta_profile: str
    code_block_count: torch.Tensor  # (numMcs, maxRank, maxAllocs)
    tbs: torch.Tensor  # (numMcs, maxRank, maxAllocs)
    base_graph: torch.Tensor  # (numMcs, maxRank, maxAllocs)
    tbs_by_prb_count: torch.Tensor  # (numMcs, maxRank, maxRbs), bits
    code_block_count_by_prb_count: torch.Tensor  # (numMcs, maxRank, maxRbs)
    curve_keys: tuple[object, ...]
    curve_index_by_prb_count: torch.Tensor  # (numMcs, maxRank, maxRbs)
    curve_exact_by_prb_count: torch.Tensor  # (numMcs, maxRank, maxRbs)
    bler_sinr: list[torch.Tensor]  # numCurves × (2, n_i)
    mcs_table: torch.Tensor  # (numMcs, 4)
    # Right-padded dense view of the selected ragged curves.
    bler_sinr_x: torch.Tensor  # (numCurves, maxLen) SINR-dB grid
    bler_sinr_y: torch.Tensor  # (numCurves, maxLen) BLER values
    bler_sinr_len: torch.Tensor  # (numCurves,) true curve length (long)

    @property
    def eesm_tables(self) -> EesmTables:
        """Return a view containing the tensors required by the EESM kernels.

        Returns:
            ``EesmTables`` sharing this object's tensors, device, and dtype without
            copying data or including scheduler-only TBS and MCS tables.
        """
        return EesmTables(
            allocation_size_rbs=self.allocation_size_rbs,
            beta_values=self.beta_values,
            code_block_count_by_prb_count=self.code_block_count_by_prb_count,
            curve_index_by_prb_count=self.curve_index_by_prb_count,
            bler_sinr_x=self.bler_sinr_x,
            bler_sinr_y=self.bler_sinr_y,
            bler_sinr_len=self.bler_sinr_len,
        )


@functools.lru_cache(maxsize=64)
def _tbs_tables(num_mcs: int, max_rank: int, max_allocs: int, n_re: int) -> _TbsTables:
    """Build TBS and LDPC segmentation tables from the data-RE budget.

    Args:
        num_mcs: Number of rows from the shared MCS table.
        max_rank: Maximum number of spatial layers.
        max_allocs: Maximum allocation count, including every count from one.
        n_re: Data REs per allocation: 142 for a physical PRB, or
            142 times the PRBG width for a nominal scheduler allocation.

    Returns:
        TBS in bits, base graph, code-block count, and segmented code-block size
        in bits, each indexed ``[mcs][rank - 1][allocation_count - 1]``.
        TBS and segmentation are derived by ``segmentation.py`` using
        TS 38.214 section 5.1.3.2 and TS 38.212 sections 5.2.2 and 7.2.1-7.2.3.
        Returned lists are cached and must be treated as read-only.
    """
    tbs = [[[0] * max_allocs for _ in range(max_rank)] for _ in range(num_mcs)]
    bg = [[[0] * max_allocs for _ in range(max_rank)] for _ in range(num_mcs)]
    code_block_counts = [[[1] * max_allocs for _ in range(max_rank)] for _ in range(num_mcs)]
    code_block_sizes = [[[0] * max_allocs for _ in range(max_rank)] for _ in range(num_mcs)]
    for aa in range(1, max_allocs + 1):
        for vv in range(1, max_rank + 1):
            for nn in range(num_mcs):
                mod_order = MCS_TABLE[nn][1]
                coderate = MCS_TABLE[nn][2] / 1024
                ninfo = vv * n_re * aa * mod_order * coderate
                t = _tbs_from_ninfo(ninfo, coderate)
                segmentation = segment_transport_block(t, coderate)
                graph = segmentation.base_graph
                blocks = segmentation.num_code_blocks
                cbs = segmentation.cbs_bits
                tbs[nn][vv - 1][aa - 1] = t
                bg[nn][vv - 1][aa - 1] = graph
                code_block_counts[nn][vv - 1][aa - 1] = blocks
                code_block_sizes[nn][vv - 1][aa - 1] = cbs
    return tbs, bg, code_block_counts, code_block_sizes


def _cuphy_curve_bank(
    bundle: PhyAbstractionBundle,
    selected: list[tuple[AwgnCurveKey, int]],
    runtime: RuntimeContext,
) -> _CuphyCurveBank:
    """Build ragged views and padded SNR-dB/BLER tensors in source order."""
    supports, probabilities = [], []
    for _, raw_index in selected:
        raw = bundle.curves[raw_index]
        supports.append(raw.snr_db)
        probabilities.append(reconstruct_raw_curve(raw))
    lengths = [len(support) for support in supports]
    max_len = max(lengths)
    padded = [
        [list(row) + [row[-1]] * (max_len - len(row)) for row in rows]
        for rows in (supports, probabilities)
    ]
    bank = torch.tensor(padded, dtype=runtime.real_dtype, device=runtime.device)
    curve_x, curve_y = bank.unbind(0)
    curves = [bank[:, index, :length] for index, length in enumerate(lengths)]
    curve_len = torch.tensor(lengths, dtype=torch.long, device=runtime.device)
    return curves, curve_x, curve_y, curve_len


def _resolve_cuphy_curve_index(
    requested: AwgnCurveKey,
    bundle: PhyAbstractionBundle,
    key_to_compact: dict[AwgnCurveKey, int],
) -> tuple[int, bool]:
    """Require a supported curve and return its compact index and exact flag."""
    resolution = resolve_curve_key(requested, bundle)
    if resolution.selected is None:
        raise ValueError(f"no cuPHY curve can resolve scheduling key {requested}")
    return key_to_compact[resolution.selected], resolution.policy == "exact"


def _cuphy_curve_lookup(
    bundle: PhyAbstractionBundle,
    key_to_compact: dict[AwgnCurveKey, int],
    runtime: RuntimeContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve long curve indices and bool exact flags for (MCS, rank, PRBs)."""
    _, base_graph, _, code_block_sizes = _tbs_tables(len(MCS_TABLE), 2, 273, 142)
    indices = [[[0] * 273 for _ in range(2)] for _ in MCS_TABLE]
    exact = [[[False] * 273 for _ in range(2)] for _ in MCS_TABLE]
    for mcs in range(len(MCS_TABLE)):
        for rank in range(2):
            for prb in range(273):
                requested = AwgnCurveKey(
                    2,
                    mcs,
                    rank + 1,
                    base_graph[mcs][rank][prb],
                    code_block_sizes[mcs][rank][prb],
                )
                indices[mcs][rank][prb], exact[mcs][rank][prb] = _resolve_cuphy_curve_index(
                    requested, bundle, key_to_compact
                )
    curve_index = torch.tensor(indices, dtype=torch.long, device=runtime.device)
    curve_exact = torch.tensor(exact, dtype=torch.bool, device=runtime.device)
    return curve_index, curve_exact


@functools.lru_cache(maxsize=4)
def _cuphy_curve_tables(
    runtime: RuntimeContext,
) -> _CuphyCurveTables:
    """Reconstruct and densely index the immutable cuPHY runtime curves once.

    Args:
        runtime: Immutable tensor placement and precision, also the cache key.

    Returns:
        Curve keys in source order, ragged ``(2, num_points)`` SNR-dB/BLER
        tensors, padded SNR and BLER tensors, true curve lengths, and dense
        curve indices and exact-match flags. Dense lookup tensors have shape
        ``(28, 2, 273)``, indexed by standard MCS, rank minus one, and PRB
        count minus one. Indices and lengths are long; exact flags are bool.

    Raises:
        OSError: If packaged measurement resources cannot be read.
        TypeError: If packaged measurement records have invalid structures.
        ValueError: If measurements fail validation or a scheduling key
            cannot resolve to a supported curve.
    """
    bundle = load_phy_abstraction_bundle()
    selected = sorted(bundle.runtime_curve_indices, key=lambda item: item[1])
    curve_keys = tuple(key for key, _ in selected)
    raw_to_compact = {raw_index: compact for compact, (_, raw_index) in enumerate(selected)}
    key_to_compact = {
        key: raw_to_compact[raw_index] for key, raw_index in bundle.runtime_curve_indices
    }
    curves, curve_x, curve_y, curve_len = _cuphy_curve_bank(bundle, selected, runtime)
    curve_index, curve_exact = _cuphy_curve_lookup(bundle, key_to_compact, runtime)
    return curve_keys, curves, curve_x, curve_y, curve_len, curve_index, curve_exact


def build_phy_params(
    *,
    bw_dl_mhz: int = 100,
    max_ue_rank: int = 2,
    scheduler_allocation_size_rbs: int = 16,
    max_rbs_scheduled: int = 272,
    beta_profile: str | None = None,
    runtime: RuntimeContext | None = None,
) -> PhyParams:
    """Build method-2 PHY tables on the configured device and real dtype.

    Defaults describe FDD downlink, rank 2, 16-PRB nominal allocations, and
    272 scheduled PRBs (17 allocations). The cuPHY curve bank is cached per
    configured device/dtype; sizing calculations are cached by dimensions and
    data-RE budget, while scheduling tensors are built per call.

    Args:
        bw_dl_mhz: Downlink bandwidth in MHz, retained for provenance only;
            table dimensions are determined by PRB and allocation counts.
        max_ue_rank: Maximum spatial layer count, either 1 or 2.
        scheduler_allocation_size_rbs: Positive nominal allocation width in PRBs.
        max_rbs_scheduled: Positive maximum physical transmission width in PRBs;
            cuPHY supports at most 273.
        beta_profile: ``"tdl_a"`` or ``"uma"`` beta vector; ``None`` selects TDL-A.
        runtime: Tensor placement and precision; defaults to CPU float32.

    Returns:
        PHY parameters with linear beta values, TBS in bits, base graphs,
        code-block counts, and BLER curves with SNR support in dB. Nominal
        sizing tables have shape ``(28, max_ue_rank, max_allocations)``, where
        ``max_allocations = max(3, max_rbs_scheduled // scheduler_allocation_size_rbs)``.
        Physical sizing and curve-index tables have shape
        ``(28, max_ue_rank, max_rbs_scheduled)``. MCS, rank, and width are
        indexed from zero, representing standard MCS, rank minus one, and
        PRB/allocation count minus one. Floating tensors use the configured
        real dtype; curve indices and lengths are long, and exact flags are bool.

    Raises:
        NotImplementedError: If the maximum UE rank is not 1 or 2.
        ValueError: If the beta profile is unknown,
            physical width is nonpositive or exceeds cuPHY coverage, or
            packaged measurements fail validation.
        TypeError: If packaged measurement records have invalid structures.
        OSError: If a packaged measurement resource cannot be read.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    if max_ue_rank not in (1, 2):
        raise NotImplementedError(
            f"csi.max_rank={max_ue_rank} unsupported: only rank-1 and rank-2 "
            "codebooks exist, so higher ranks inflate throughput."
        )
    if max_rbs_scheduled < 1:
        raise ValueError("max_rbs_scheduled must be positive")
    if max_rbs_scheduled > 273:
        raise ValueError("cuphy supports physical PRB widths from 1 through 273")
    # N_RE_prime = floor(14*12 - 1*12 - 6*2 - 1.2 - 0.35) = 142; N_RE = 142 * allocRbs.
    n_re_prime = math.floor(14 * 12 - 1 * 12 - 6 * 2 - 1.2 - 0.35)
    n_re = min(156, n_re_prime) * scheduler_allocation_size_rbs
    max_allocs = max(3, max_rbs_scheduled // scheduler_allocation_size_rbs)
    num_mcs = len(MCS_TABLE)
    max_rank = max_ue_rank  # maxAllowableUeRank = maxUeRank

    if beta_profile is None:
        beta_profile = "tdl_a"
    beta_values = tuple(
        record.beta_linear
        for record in load_phy_abstraction_bundle().beta_table(beta_profile).records
    )

    tbs, bg, code_block_counts, _ = _tbs_tables(num_mcs, max_rank, max_allocs, n_re)
    physical_tbs, _, physical_code_block_counts, _ = _tbs_tables(
        num_mcs,
        max_rank,
        max_rbs_scheduled,
        min(156, n_re_prime),
    )
    (
        curve_keys,
        bler_sinr,
        bler_sinr_x,
        bler_sinr_y,
        bler_sinr_len,
        full_curve_index,
        full_curve_exact,
    ) = _cuphy_curve_tables(runtime)
    curve_index = full_curve_index[:, :max_rank, :max_rbs_scheduled]
    curve_exact = full_curve_exact[:, :max_rank, :max_rbs_scheduled]
    return PhyParams(
        allocation_size_rbs=scheduler_allocation_size_rbs,
        beta_values=torch.tensor(beta_values, dtype=runtime.real_dtype, device=runtime.device),
        beta_profile=beta_profile,
        code_block_count=torch.tensor(
            code_block_counts, dtype=runtime.real_dtype, device=runtime.device
        ),
        tbs=torch.tensor(tbs, dtype=runtime.real_dtype, device=runtime.device),
        base_graph=torch.tensor(bg, dtype=runtime.real_dtype, device=runtime.device),
        tbs_by_prb_count=torch.tensor(
            physical_tbs, dtype=runtime.real_dtype, device=runtime.device
        ),
        code_block_count_by_prb_count=torch.tensor(
            physical_code_block_counts, dtype=runtime.real_dtype, device=runtime.device
        ),
        curve_keys=curve_keys,
        curve_index_by_prb_count=curve_index,
        curve_exact_by_prb_count=curve_exact,
        bler_sinr=bler_sinr,
        mcs_table=torch.tensor(MCS_TABLE, dtype=runtime.real_dtype, device=runtime.device),
        bler_sinr_x=bler_sinr_x,
        bler_sinr_y=bler_sinr_y,
        bler_sinr_len=bler_sinr_len,
    )


@functools.lru_cache(maxsize=4)
def _default_phy_params_cached(runtime: RuntimeContext) -> PhyParams:
    return build_phy_params(runtime=runtime)


def default_phy_params(runtime: RuntimeContext | None = None) -> PhyParams:
    """Return cached default cuPHY parameters for the configured device and dtype.

    Args:
        runtime: Tensor placement and precision; defaults to CPU float32.

    Returns:
        The same ``PhyParams`` object on repeated calls for a device/dtype pair,
        with rank-1/2 tables, 16-PRB nominal allocations, 272 physical PRBs,
        and TDL-A beta values. Treat the cached tensors as read-only.

    Raises:
        OSError: If a packaged measurement resource cannot be read.
        TypeError: If packaged measurement records have invalid structures.
        ValueError: If packaged measurements fail validation.
    """
    return _default_phy_params_cached(runtime or RuntimeContext(device="cpu"))
