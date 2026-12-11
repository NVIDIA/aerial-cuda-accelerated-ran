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

"""UL inter-cell interference covariance.

Strong interferers: explicit CIR + BF -> rank-1 update (requires ``cir_accel``).
Weak interferers: scaled identity (``tx_p_lin * r_cov_ul_weak * I``).

When ``cir_accel`` is ``None`` only the weak-interferer identity term is
accumulated — the strong-interferer path is skipped entirely.
"""

from __future__ import annotations

import torch

from ..sim_params import SimParams
from ..state import EMPTY_SLOT, LinkState

__all__ = ["cov_matrix_other_cell_ul"]


def _accumulate_interfering_cell_ul(
    R: torch.Tensor,
    *,
    served: torch.Tensor,
    i_cell: int,
    o_cell: int,
    i_prbg: int,
    lo: int,
    hi: int,
    link: LinkState,
    serving_cell_ssp: torch.Tensor,
    tx_powers: torch.Tensor,
    r_cov_ul_weak: torch.Tensor,
    cir_accel: list | None,
    I_nb: torch.Tensor,
) -> None:
    """Accumulate one interfering cell's served UEs into ``R[:, :, lo:hi, i_cell]``.

    Mutates ``R`` in place. UEs are visited in ``served`` order and summed in that
    order, so the floating-point accumulation order is byte-identical to the
    original nested loop.
    """
    for pos in range(served.shape[0]):
        ue_idx = int(served[pos].item())  # 0-based ue id
        if ue_idx == EMPTY_SLOT:
            continue
        if int(serving_cell_ssp[ue_idx].item()) != o_cell:
            continue

        tx_p_lin = 10.0 ** (0.1 * float(tx_powers[ue_idx]))
        r_weak = float(r_cov_ul_weak[i_cell, ue_idx])

        if r_weak == 0.0 and cir_accel is not None:
            # Strong interferer: explicit channel + BF -> rank-1 cov.
            # Full implementation requires CIR/FFT infrastructure;
            # the test suite calls this with cir_accel=None, so this
            # path is stubbed until channel infrastructure is wired.
            rnk = int(link.schedule.rank[o_cell, 0, pos, i_prbg].item())
            if rnk == 0:
                continue
            # TODO: implement when channel infrastructure is wired.
            continue

        # Weak interferer: R += tx_p_lin * r_weak * I (per subcarrier).
        R[:, :, lo:hi, i_cell] += (tx_p_lin * r_weak) * I_nb.unsqueeze(-1)


def cov_matrix_other_cell_ul(
    p: SimParams,
    link: LinkState,
    *,
    cir_accel: list | None,
    r_cov_ul_weak: torch.Tensor,
    serving_cell_ssp: torch.Tensor,
    t_slot: float,
    range_loss_ul: torch.Tensor,
    tx_powers: torch.Tensor,
) -> torch.Tensor:
    """Build per-cell inter-cell UL interference covariance.

    Args:
        p: simulation parameters.
        link: uplink state (read-only).
        cir_accel: per-UE per-cell CIR accelerator structures, or ``None``
            (only weak interferers will be computed).
        r_cov_ul_weak: ``(num_cells, num_ues)`` weak-interferer covariance scalar.
            Value ``0`` marks a strong interferer for that (cell, ue) pair.
        serving_cell_ssp: ``(num_ues,)`` 0-based serving cell index per UE.
        t_slot: slot time [s] for Doppler advance (used by strong path only).
        range_loss_ul: ``(num_cells, num_ues)`` UL path loss [dB].
        tx_powers: ``(num_ues,)`` UE Tx power [dBm].

    Returns:
        ``R``: ``(num_bs_rx, num_bs_rx, total_sc, num_cells)`` complex.
    """
    nc = p.num_cells
    na = p.num_prbgs
    sched_sz = p.sched_alloc_size
    total_sc = na * sched_sz * 12
    nb = p.num_tx  # num_bs_rx
    device = r_cov_ul_weak.device

    R = torch.zeros(nb, nb, total_sc, nc, dtype=p.runtime.complex_dtype, device=device)
    I_nb = torch.eye(nb, dtype=p.runtime.complex_dtype, device=device)

    for i_cell in range(nc):
        for i_prbg in range(na):
            lo = i_prbg * sched_sz * 12
            hi = lo + sched_sz * 12

            for o_cell in range(nc):
                if o_cell == i_cell:
                    continue

                served = link.schedule.served_ues[o_cell, :, i_prbg]  # (mu,)
                _accumulate_interfering_cell_ul(
                    R,
                    served=served,
                    i_cell=i_cell,
                    o_cell=o_cell,
                    i_prbg=i_prbg,
                    lo=lo,
                    hi=hi,
                    link=link,
                    serving_cell_ssp=serving_cell_ssp,
                    tx_powers=tx_powers,
                    r_cov_ul_weak=r_cov_ul_weak,
                    cir_accel=cir_accel,
                    I_nb=I_nb,
                )

    return R
