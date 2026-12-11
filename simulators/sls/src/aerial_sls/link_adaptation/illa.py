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

"""Inner-loop link adaptation from predicted BLER to MCS and TBS."""

from __future__ import annotations

import torch

from ..phy.eesm import eesm_bler, eesm_bler_prefixes
from ..phy.parameters import PhyParams

__all__ = ["ILLA"]


class ILLA:
    """Select supported rates from EESM BLER predictions."""

    @staticmethod
    def select_mcs(bler: torch.Tensor, target: float) -> int:
        """Return the highest standard MCS below ``target``, or -1 if none."""
        sat = (bler < target).nonzero(as_tuple=True)[0]
        return int(sat[-1]) if sat.numel() else -1

    @staticmethod
    def select_mcs_batched(bler: torch.Tensor, target: float) -> torch.Tensor:
        """Vectorize :meth:`select_mcs` over leading batch dimensions."""
        num_mcs = bler.shape[-1]
        idx = torch.arange(num_mcs, dtype=bler.dtype, device=bler.device)
        return torch.where(bler < target, idx, -1).amax(dim=-1)

    @staticmethod
    def batched_pooled_sinr_to_mcs_to_tbs(
        sinr_lin: torch.Tensor,
        rank: int,
        phy: PhyParams,
        *,
        target_bler: float,
        num_allocations: int = 1,
        num_physical_prbs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``(*B, samples, rank)`` SINR into batched MCS and TBS tensors.

        Args:
            sinr_lin: Linear SINR samples with shape ``(*B, samples, rank)``.
            rank: Number of spatial layers.
            phy: Shared PHY abstraction tables.
            target_bler: Strict upper bound on the predicted transport-block BLER.
            num_allocations: Number of nominal allocations, defaulting to one.
            num_physical_prbs: Exact physical PRB count, overriding ``num_allocations``
                for curve selection, TBS, and code-block sizing.

        Returns:
            Standard MCS indices and TBS values in bits, shaped ``(*B,)``;
            no selection returns MCS -1 and TBS zero.
        """
        max_rank = min(phy.code_block_count.shape[1], phy.tbs.shape[1])
        if not 1 <= rank <= max_rank:
            raise ValueError(f"rank must be in 1..{max_rank}, got {rank}")
        max_num_allocations = min(phy.code_block_count.shape[2], phy.tbs.shape[2])
        if num_physical_prbs is None and not 1 <= num_allocations <= max_num_allocations:
            raise ValueError(
                f"num_allocations must be in 1..{max_num_allocations}, got {num_allocations}"
            )
        if sinr_lin.ndim < 2 or sinr_lin.shape[-1] != rank:
            raise ValueError(f"sinr_lin must end in (samples, {rank}), got {tuple(sinr_lin.shape)}")

        pooled = sinr_lin.reshape(*sinr_lin.shape[:-2], -1)
        bler = eesm_bler(pooled, phy, rank, num_allocations, num_physical_prbs=num_physical_prbs)
        mcs = ILLA.select_mcs_batched(bler, target_bler).to(torch.long)
        valid = (mcs >= 0) & (mcs < phy.mcs_table.shape[0])
        tbs_column = (
            phy.tbs[:, rank - 1, num_allocations - 1]
            if num_physical_prbs is None
            else phy.tbs_by_prb_count[:, rank - 1, num_physical_prbs - 1]
        )
        tbs = torch.where(
            valid,
            tbs_column[mcs.clamp(min=0, max=tbs_column.numel() - 1)],
            torch.zeros_like(mcs, dtype=sinr_lin.dtype),
        )
        return torch.where(valid, mcs, -1), tbs

    def prefix_sinr_to_mcs_to_tbs(
        self, sinr_lin: torch.Tensor, phy: PhyParams, *, target_bler: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select MCS and TBS for every prefix of a physical PRB interval.

        Custom pooled evaluators retain their behavior through separate width
        queries; the built-in evaluator shares the EESM prefix calculation.

        Args:
            sinr_lin: Nonnegative linear SINR shaped ``(PRB, layer)``, with one
                sample per physical PRB and layer, on the PHY tables' device.
            phy: Shared PHY abstraction tables, covering all supplied PRB widths.
            target_bler: Strict upper bound on predicted transport-block BLER.

        Returns:
            Long MCS indices and TBS values in bits, both shaped ``(PRB,)`` on
            the input device; TBS uses the PHY table dtype. Entry ``w - 1``
            describes the first ``w`` PRBs. Unsupported widths have MCS -1 and
            TBS zero. No monotonicity across widths is assumed.

        Raises:
            ValueError: The SINR shape, layer count or PRB count is outside the tables.
        """
        select = self.batched_pooled_sinr_to_mcs_to_tbs
        if select is not ILLA.batched_pooled_sinr_to_mcs_to_tbs:
            selections = [
                select(
                    sinr_lin[:width],
                    sinr_lin.shape[-1],
                    phy,
                    target_bler=target_bler,
                    num_physical_prbs=width,
                )
                for width in range(1, len(sinr_lin) + 1)
            ]
            mcs, tbs = zip(*selections, strict=True)
            return torch.stack(mcs), torch.stack(tbs)
        bler = eesm_bler_prefixes(sinr_lin, phy, decision_threshold=target_bler)
        mcs = ILLA.select_mcs_batched(bler, target_bler).long()
        width, rank = sinr_lin.shape
        tbs = phy.tbs_by_prb_count[:, rank - 1, :width].T.gather(1, mcs.clamp(min=0)[:, None])
        return mcs, torch.where(mcs >= 0, tbs[:, 0], 0)

    @staticmethod
    def bler_to_mcs_to_tbs(
        sinr_db: torch.Tensor,
        rank: torch.Tensor,
        phy: PhyParams,
        *,
        target_bler: float,
        max_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map per-element SINR in dB and rank to batched MCS and TBS tensors.

        Batched over arbitrary leading dimensions ``*B``. For each candidate
        rank ``r`` in ``1..max_rank``, EESM runs once over the batch and the
        result is selected where ``rank == r``.

        Args:
            sinr_db: ``(*B,)`` post-precoding SINR in dB.
            rank: ``(*B,)`` long layer count in ``1..max_rank``.
            phy: Shared EESM, BLER-curve, and TBS tables.
            target_bler: Strict BLER threshold for a supported MCS.
            max_rank: Maximum layer count to consider.

        Returns:
            ``(mcs, tbs)`` with shape ``(*B,)`` and standard long MCS indices;
            no selection returns MCS -1 and TBS zero.
        """
        sinr_lin = (10.0 ** (sinr_db / 10.0)).unsqueeze(-1)
        zero = torch.zeros((), dtype=sinr_db.dtype, device=sinr_db.device)
        mcs = torch.full_like(sinr_db, -1, dtype=torch.long)
        tbs = torch.zeros_like(sinr_db)
        for r in range(1, max_rank + 1):
            bler_r = eesm_bler(sinr_lin, phy, r, 1)
            mcs_r = ILLA.select_mcs_batched(bler_r, target_bler).to(torch.long)
            col = phy.tbs[:, r - 1, 0]
            tbs_r = torch.where(mcs_r >= 0, col[mcs_r.clamp(min=0)], zero)
            is_r = rank == r
            mcs = torch.where(is_r, mcs_r, mcs)
            tbs = torch.where(is_r, tbs_r, tbs)
        return mcs, tbs

    @staticmethod
    def pooled_sinr_to_mcs_to_tbs(
        sinr_lin: torch.Tensor,
        rank: int,
        phy: PhyParams,
        *,
        target_bler: float,
    ) -> tuple[int, float]:
        """Pool a linear SINR array through EESM at one rank to MCS and TBS.

        The frequency-selective ``(num_samples, rank)`` profile reaches EESM
        intact. The returned MCS is standard zero-based; no selection returns
        MCS -1 and TBS zero.
        """
        bler = eesm_bler(sinr_lin.reshape(1, -1), phy, rank, 1)
        mcs = int(ILLA.select_mcs_batched(bler, target_bler)[0])
        if not 0 <= mcs < phy.mcs_table.shape[0]:
            return -1, 0.0
        return mcs, float(phy.tbs[mcs, rank - 1, 0])
