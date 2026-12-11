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

"""Outer-loop link adaptation from ACK/NACK feedback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..sim_params import OllaParams

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..sim_params import SimParams

__all__ = ["OLLA", "OllaFeedback", "olla_from_target_bler"]

_OLLA_MIN = 10.0 ** (-0.1 * 6)
_OLLA_MAX = 10.0 ** (0.1 * 6)


def olla_from_target_bler(target_bler: float) -> OllaParams:
    """Derive OLLA step sizes from the target BLER."""
    step_dn_db = 0.25
    step_up_db = step_dn_db * target_bler / (1 - target_bler)
    return OllaParams(
        step_dn_db=step_dn_db,
        step_up_db=step_up_db,
        step_dn=10 ** (-0.1 * step_dn_db),
        step_up=10 ** (0.1 * step_up_db),
    )


@dataclass(frozen=True)
class OllaFeedback:
    """Fresh-transmission receiver outcome consumed by OLLA."""

    ue: int
    mu_orders: tuple[int, ...]
    nack: bool
    mcs: int


class OLLA:
    """Update per-UE SINR offsets from fresh-transmission outcomes."""

    @staticmethod
    def update(
        p: SimParams,
        offsets: torch.Tensor,
        *,
        ue: int,
        n_mu: int,
        nack: bool,
        mcs: int,
    ) -> None:
        """Update one OLLA value from an ACK or NACK.

        ``n_mu`` is 1-based and ``mcs`` is standard zero-based; offsets mutate in place.
        """
        assert p.phy is not None
        max_mcs = int(p.phy.mcs_table[:, 0].max())
        olla = float(offsets[ue, n_mu - 1])
        if nack:
            olla_tmp = olla * p.olla.step_dn
            if olla_tmp > _OLLA_MIN:
                olla = olla_tmp
        elif mcs < max_mcs:
            olla_tmp = olla * p.olla.step_up
            if olla_tmp < _OLLA_MAX:
                olla = olla_tmp
        offsets[ue, n_mu - 1] = olla

    @staticmethod
    def apply_feedback(p: SimParams, offsets: torch.Tensor, feedback: OllaFeedback) -> None:
        """Apply one receiver outcome to every MU order it used."""
        OLLA.apply_feedback_batch(p, offsets, (feedback,))

    @staticmethod
    def apply_feedback_batch(
        p: SimParams,
        offsets: torch.Tensor,
        feedback: Iterable[OllaFeedback],
    ) -> None:
        """Apply one slot's receiver outcomes without per-update device syncs."""
        updates = {
            (outcome.ue, n_mu): (outcome.nack, outcome.mcs)
            for outcome in feedback
            for n_mu in outcome.mu_orders
        }
        if not updates:
            return

        ordered = sorted(updates.items())
        if offsets.device.type == "cpu":
            for (ue, n_mu), (nack, mcs) in ordered:
                OLLA.update(p, offsets, ue=ue, n_mu=n_mu, nack=nack, mcs=mcs)
            return

        device = offsets.device
        OLLA.update_batch(
            p,
            offsets,
            ue_ids=torch.tensor([key[0] for key, _ in ordered], device=device),
            n_mu_ids=torch.tensor([key[1] for key, _ in ordered], device=device),
            nack=torch.tensor([value[0] for _, value in ordered], dtype=torch.bool, device=device),
            mcs=torch.tensor([value[1] for _, value in ordered], device=device),
        )

    @staticmethod
    def update_batch(
        p: SimParams,
        offsets: torch.Tensor,
        ue_ids: torch.Tensor,
        n_mu_ids: torch.Tensor,
        nack: torch.Tensor,
        mcs: torch.Tensor,
    ) -> None:
        """Vectorize :meth:`update` over ``(UE, MU-order)`` pairs.

        All input tensors have shape ``(N,)``; ``n_mu_ids`` is 1-based,
        ``mcs`` is standard zero-based, and ``nack`` is boolean or integer.
        """
        assert p.phy is not None
        max_mcs = p.phy.mcs_table[:, 0].max()
        idx = (ue_ids, n_mu_ids - 1)
        olla = offsets[idx].to(torch.float64)

        nack_mask = nack.bool()
        ack_mask = (~nack_mask) & (mcs < max_mcs)

        olla_down = olla * p.olla.step_dn
        olla_up = olla * p.olla.step_up
        nack_value = torch.where(olla_down > _OLLA_MIN, olla_down, olla)
        ack_value = torch.where(ack_mask & (olla_up < _OLLA_MAX), olla_up, olla)

        offsets[idx] = torch.where(nack_mask, nack_value, ack_value).to(offsets.dtype)
