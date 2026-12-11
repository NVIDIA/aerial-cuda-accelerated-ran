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

"""Line-by-line translation of ``nr_matlab/pxsch/chan_estimation.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.common.pxsch.dmrs_sequence import (
    cached_gen_dmrs_sym_torch,
    gen_dmrs_sym,
)
from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pusch.gen_dmrs_dftsofdm import (
    cached_gen_dmrs_dftsofdm_torch,
    gen_dmrs_dftsofdm,
)
from aerial_lls.pusch.legacy_ChEst_kernel import legacy_ChEst_kernel
from aerial_lls.runtime.numerical_policy import active_dtype_policy


def chan_estimation(
    Y,
    table,
    slotNumber,
    Nf,
    Nt,
    N_dmrs_id,
    nl,
    portIdx,
    n_scid,
    symIdx_dmrs,
    Nt_dmrs,
    nPrb,
    startPrb,
    delta_f,
    numDmrsCdmGrpsNoData,
    enableTfPrcd,
    N_slot_frame,
    N_symb_slot,
    puschIdentity,
    groupOrSequenceHopping,
):
    if isinstance(Y, torch.Tensor):
        return chan_estimation_torch(
            Y=Y,
            table=table,
            slotNumber=slotNumber,
            Nf=Nf,
            Nt=Nt,
            N_dmrs_id=N_dmrs_id,
            nl=nl,
            portIdx=portIdx,
            n_scid=n_scid,
            symIdx_dmrs=symIdx_dmrs,
            Nt_dmrs=Nt_dmrs,
            nPrb=nPrb,
            startPrb=startPrb,
            delta_f=delta_f,
            numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
            enableTfPrcd=enableTfPrcd,
            N_slot_frame=N_slot_frame,
            N_symb_slot=N_symb_slot,
            puschIdentity=puschIdentity,
            groupOrSequenceHopping=groupOrSequenceHopping,
        )
    if enableTfPrcd == 0:
        r_dmrs = np.conj(
            gen_dmrs_sym(slotNumber=slotNumber, Nf=Nf, Nt=Nt, N_dmrs_id=N_dmrs_id)[0]
        )
    else:
        r_dmrs = np.conj(
            gen_dmrs_dftsofdm(
                Nf=Nf,
                startPrb=startPrb,
                nPrb=nPrb,
                N_slot_frame=N_slot_frame,
                N_symb_slot=N_symb_slot,
                idxSym_dmrs=symIdx_dmrs,
                idxSlotInFrame=slotNumber,
                puschIdentity=puschIdentity,
                groupOrSequenceHopping=groupOrSequenceHopping,
            )[0]
        )

    SimCtrl = getattr(table, "SimCtrl", struct())
    tau = (2.0e-6 - 2.0e-6 / 10) / 2
    if float(getattr(SimCtrl, "delaySpread", 0)) > 0:
        delay_spread = float(SimCtrl.delaySpread)
        tau = (delay_spread - delay_spread / 8) / 2
    f = np.arange(Nf + 1, dtype=np.float64) * delta_f
    f_dmrs = np.arange(1, Nf, 2, dtype=np.float64) * delta_f
    s = np.exp(-2j * np.pi * tau * f)
    s_grid = np.exp(2j * np.pi * tau * f_dmrs)
    fp16_algo = int(getattr(SimCtrl, "fp16AlgoSel", 2))
    s = fp16nv(s.real, fp16_algo) + 1j * fp16nv(s.imag, fp16_algo)
    s_grid = fp16nv(s_grid.real, fp16_algo) + 1j * fp16nv(s_grid.imag, fp16_algo)

    Y = np.asarray(Y, dtype=np.complex128)
    H_est = np.zeros((Nf, nl, Y.shape[2]), dtype=np.complex128)

    def apply_filter(W, nPrb_dmrs, startPrb_dmrs, nPrb_est, startPrb_est) -> None:
        nonlocal H_est
        params = struct(
            W=W,
            nPrb_dmrs=nPrb_dmrs,
            startPrb_dmrs=startPrb_dmrs,
            nPrb_est=nPrb_est,
            startPrb_est=startPrb_est,
        )
        for bs in range(Y.shape[2]):
            H_est[:, :, bs] = legacy_ChEst_kernel(
                H_est=H_est[:, :, bs],
                Y=Y[:, :, bs],
                table=table,
                r_dmrs=r_dmrs,
                ChEst_par=params,
                nl=nl,
                portIdx=portIdx,
                n_scid=n_scid,
                symIdx_dmrs=symIdx_dmrs,
                Nt_dmrs=Nt_dmrs,
                nPrb=nPrb,
                startPrb=startPrb,
                s=s,
                s_grid=s_grid,
            )

    apply_filter(
        W=table.W_lower,
        nPrb_dmrs=8,
        startPrb_dmrs=startPrb,
        nPrb_est=4,
        startPrb_est=startPrb,
    )
    num_middle_cluster = (nPrb - 8) // 4
    for idx_cluster in range(1, num_middle_cluster + 1):
        apply_filter(
            W=table.W_middle,
            nPrb_dmrs=8,
            startPrb_dmrs=startPrb + idx_cluster * 4 - 2,
            nPrb_est=4,
            startPrb_est=startPrb + idx_cluster * 4,
        )
    apply_filter(
        W=table.W_upper,
        nPrb_dmrs=8,
        startPrb_dmrs=startPrb + nPrb - 8,
        nPrb_est=4,
        startPrb_est=startPrb + nPrb - 4,
    )

    H_est = np.transpose(H_est, (2, 1, 0))
    if numDmrsCdmGrpsNoData == 1:
        H_est *= np.sqrt(2)
    return H_est


def chan_estimation_torch(
    Y,
    table,
    slotNumber,
    Nf,
    Nt,
    N_dmrs_id,
    nl,
    portIdx,
    n_scid,
    symIdx_dmrs,
    Nt_dmrs,
    nPrb,
    startPrb,
    delta_f,
    numDmrsCdmGrpsNoData,
    enableTfPrcd,
    N_slot_frame,
    N_symb_slot,
    puschIdentity,
    groupOrSequenceHopping,
):
    """Torch translation of the legacy selector-0 channel estimator."""

    del Nt_dmrs
    device, dtype = Y.device, Y.dtype
    if int(enableTfPrcd):
        r_dmrs = torch.conj(
            cached_gen_dmrs_dftsofdm_torch(
                Nf=Nf,
                startPrb=startPrb,
                nPrb=nPrb,
                N_slot_frame=N_slot_frame,
                N_symb_slot=N_symb_slot,
                idxSym_dmrs=symIdx_dmrs,
                idxSlotInFrame=slotNumber,
                puschIdentity=puschIdentity,
                groupOrSequenceHopping=groupOrSequenceHopping,
                device=device,
            )[0]
        )
    else:
        r_dmrs = torch.conj(
            cached_gen_dmrs_sym_torch(
                slotNumber=slotNumber,
                Nf=Nf,
                Nt=Nt,
                N_dmrs_id=N_dmrs_id,
                device=device,
            )[0]
        )
    sim = getattr(table, "SimCtrl", struct())
    tau = (2.0e-6 - 2.0e-6 / 10) / 2
    if float(getattr(sim, "delaySpread", 0)) > 0:
        spread = float(sim.delaySpread)
        tau = (spread - spread / 8) / 2
    real_dtype = active_dtype_policy().real
    frequency = torch.arange(int(Nf) + 1, dtype=real_dtype, device=device) * float(
        delta_f
    )
    dmrs_frequency = torch.arange(
        1, int(Nf), 2, dtype=real_dtype, device=device
    ) * float(delta_f)
    shift = _quantize_complex_half(torch.exp(-2j * torch.pi * tau * frequency)).to(
        dtype
    )
    grid_shift = _quantize_complex_half(
        torch.exp(2j * torch.pi * tau * dmrs_frequency)
    ).to(dtype)
    estimate = torch.zeros((int(Nf), int(nl), Y.shape[2]), dtype=dtype, device=device)

    def apply(weights, dmrs_prbs, dmrs_start, estimate_prbs, estimate_start) -> None:
        for antenna in range(Y.shape[2]):
            estimate[:, :, antenna] = _legacy_kernel_torch(
                estimate=estimate[:, :, antenna],
                received=Y[:, :, antenna],
                weights=weights,
                r_dmrs=r_dmrs,
                nl=int(nl),
                port_idx=portIdx,
                scids=n_scid,
                dmrs_symbols=symIdx_dmrs,
                dmrs_prbs=dmrs_prbs,
                dmrs_start=dmrs_start,
                estimate_prbs=estimate_prbs,
                estimate_start=estimate_start,
                shift=shift,
                grid_shift=grid_shift,
            )

    apply(
        weights=table.W_lower,
        dmrs_prbs=8,
        dmrs_start=startPrb,
        estimate_prbs=4,
        estimate_start=startPrb,
    )
    for cluster in range(1, (int(nPrb) - 8) // 4 + 1):
        apply(
            weights=table.W_middle,
            dmrs_prbs=8,
            dmrs_start=int(startPrb) + cluster * 4 - 2,
            estimate_prbs=4,
            estimate_start=int(startPrb) + cluster * 4,
        )
    apply(
        weights=table.W_upper,
        dmrs_prbs=8,
        dmrs_start=int(startPrb) + int(nPrb) - 8,
        estimate_prbs=4,
        estimate_start=int(startPrb) + int(nPrb) - 4,
    )
    output = estimate.permute(2, 1, 0)
    return output * (2.0**0.5) if int(numDmrsCdmGrpsNoData) == 1 else output


def _legacy_kernel_torch(
    estimate,
    received,
    weights,
    r_dmrs,
    nl,
    port_idx,
    scids,
    dmrs_symbols,
    dmrs_prbs,
    dmrs_start,
    estimate_prbs,
    estimate_start,
    shift,
    grid_shift,
):
    device, dtype = received.device, received.dtype
    ports = (
        torch.as_tensor(
            np.asarray(port_idx).reshape(-1), dtype=torch.int64, device=device
        )
        - 1
    )
    symbols = (
        torch.as_tensor(
            np.asarray(dmrs_symbols).reshape(-1), dtype=torch.long, device=device
        )
        - 1
    )
    count = int(dmrs_prbs) * 6
    dmrs_re = 12 * (int(dmrs_start) - 1) + 2 * torch.arange(count, device=device)
    estimate_re = torch.arange(
        12 * (int(estimate_start) - 1),
        12 * (int(estimate_start) + int(estimate_prbs) - 1),
        device=device,
    )
    scrambling = 6 * (int(dmrs_start) - 1) + torch.arange(count, device=device)
    shift_indices = torch.arange(
        12 * (int(estimate_start) - 1),
        12 * (int(estimate_start) + int(estimate_prbs) - 1) + 1,
        device=device,
    )
    grids = torch.arange(int(nl), device=device)
    local = torch.stack(
        [
            received[(dmrs_re + grids[index]).long()][:, symbols]
            for index in range(int(nl))
        ],
        dim=2,
    )
    scid_values = np.asarray(scids).reshape(-1)
    for grid in range(int(nl)):
        scid = int(scid_values[min(grid, scid_values.size - 1)])
        if r_dmrs.ndim == 3:
            reference = r_dmrs[scrambling[:, None], symbols[None, :], scid]
        else:
            reference = r_dmrs[scrambling[:, None], symbols[None, :]]
        local[:, :, grid] *= grid_shift[scrambling, None] * reference
    f_occ = torch.ones(count, dtype=dtype, device=device)
    f_occ[1::2] = -1
    despread = torch.zeros((count, int(nl)), dtype=dtype, device=device)
    for layer in range(int(nl)):
        grid = int(((ports[layer] & 2) >> 1).item()) % int(nl)
        if symbols.numel() == 1:
            value = local[:, 0, grid]
        elif int(((ports[layer] & 4) >> 2).item()) == 0:
            value = (local[:, 0, grid] + local[:, 1, grid]) / 2
        else:
            value = (local[:, 0, grid] - local[:, 1, grid]) / 2
        despread[:, layer] = value * f_occ if int((ports[layer] & 1).item()) else value
    filtered = torch.as_tensor(weights, dtype=dtype, device=device) @ despread
    filtered *= shift[shift_indices, None]
    for layer in range(int(nl)):
        estimate[estimate_re, layer] = filtered[
            1 if int(((ports[layer] & 2) >> 1).item()) == 0 else 0 : None
            if int(((ports[layer] & 2) >> 1).item()) == 0
            else -1,
            layer,
        ]
    return estimate


def _quantize_complex_half(values):
    return torch.complex(
        values.real.to(torch.float16).to(values.real.dtype),
        values.imag.to(torch.float16).to(values.real.dtype),
    )
