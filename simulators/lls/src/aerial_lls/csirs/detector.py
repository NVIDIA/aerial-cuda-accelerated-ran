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

"""Complete structural translation of ``csirs/detCsirs.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.csirs.mapping import (
    compile_csirs_plan,
    csirs_reference_values,
    csirs_reference_values_numpy,
    torch_csirs_plan,
)
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import request_artifact
from aerial_lls.runtime.small_channels import resolve_small_channel_backend


def detCsirs(pduList, table, carrier, Xtf):
    params = []
    for pdu in pduList:
        params.append(
            struct(
                StartRB=pdu.StartRB,
                NrOfRBs=pdu.NrOfRBs,
                CSIType=pdu.CSIType,
                Row=pdu.Row,
                FreqDomain=pdu.FreqDomain,
                SymbL0=pdu.SymbL0,
                SymbL1=pdu.SymbL1,
                CDMType=pdu.CDMType,
                FreqDensity=pdu.FreqDensity,
                ScrambId=pdu.ScrambId,
                beta=10 ** (((pdu.powerControlOffsetSS - 1) * 3) / 20),
                idxSlotInFrame=carrier.idxSlotInFrame % carrier.N_slot_frame_mu,
                N_symb_slot=carrier.N_symb_slot,
                enablePrcdBf=pdu.enablePrcdBf,
                PM_W=pdu.PM_W,
            )
        )
    remap0 = (
        torch.zeros(Xtf.shape[:2], dtype=torch.uint8, device=Xtf.device)
        if isinstance(Xtf, torch.Tensor)
        else np.zeros(np.asarray(Xtf).shape[:2])
    )
    outputs, remap = detCsirs_cuphy(
        Xtf=Xtf, CsirsParamsList=params, csirsTable=table, Xtf_remap=remap0
    )
    SimCtrl = _sim_ctrl()
    if (
        params
        and SimCtrl.genTV.enableUE
        and SimCtrl.genTV.enable
        and SimCtrl.genTV.cuPHY
        and carrier.idxSlotInFrame in SimCtrl.genTV.slotIdx
    ):
        name = f"{SimCtrl.genTV.TVname}_CSIRS_UE_CUPHY_s{carrier.idxSlotInFrame}p{pduList[-1].csirsPduIdx - 1}"
        # The accepted LLS writer intentionally emits no UE artifact for a
        # group containing only zero-power CSI-RS (CSIType 2).  Do not publish
        # a deferred request that the post-commit renderer will discard: the
        # fail-closed inventory must describe files, not attempted no-op
        # writer calls.  Keep the legacy index advance below for naming/RNG
        # compatibility with subsequent requests.
        if any(value.CSIType < 2 for value in params):
            if not request_artifact(
                "csirs.ue", SimCtrl.genTV.tvDirName, name, params, Xtf, remap, outputs
            ):
                raise RuntimeError(
                    "CSI-RS GenTV requires a post-commit artifact collector"
                )
        SimCtrl.genTV.idx += 1
    return outputs, remap


def detCsirs_cuphy(Xtf, CsirsParamsList, csirsTable, Xtf_remap):
    if (
        isinstance(Xtf, torch.Tensor)
        and resolve_small_channel_backend("csirs", Xtf) == "numpy"
    ):
        outputs, host_remap = _detCsirs_cuphy_impl(
            Xtf=Xtf.detach().cpu().numpy(),
            CsirsParamsList=CsirsParamsList,
            csirsTable=csirsTable,
            Xtf_remap=_to_numpy(Xtf_remap).copy(),
        )
        for output in outputs:
            output.Hest = torch.as_tensor(
                output.Hest, dtype=Xtf.dtype, device=Xtf.device
            )
        remap = torch.as_tensor(host_remap, device=Xtf.device)
        if isinstance(Xtf_remap, torch.Tensor):
            Xtf_remap.copy_(remap.to(dtype=Xtf_remap.dtype))
            remap = Xtf_remap
        return outputs, remap
    return _detCsirs_cuphy_impl(
        Xtf=Xtf,
        CsirsParamsList=CsirsParamsList,
        csirsTable=csirsTable,
        Xtf_remap=Xtf_remap,
    )


def _detCsirs_cuphy_impl(Xtf, CsirsParamsList, csirsTable, Xtf_remap):
    tensor_path = isinstance(Xtf, torch.Tensor)
    grid = Xtf if tensor_path else np.asarray(Xtf)
    remap = (
        (
            Xtf_remap.to(device=grid.device)
            if isinstance(Xtf_remap, torch.Tensor)
            else torch.as_tensor(Xtf_remap, dtype=torch.uint8, device=grid.device)
        )
        if tensor_path
        else np.asarray(Xtf_remap)
    )
    outputs = []
    for prm in CsirsParamsList:
        plan = compile_csirs_plan(prm, csirsTable)
        beta = 0 if int(prm.CSIType) == 2 else float(prm.beta)
        if tensor_path:
            tensor_plan = torch_csirs_plan(plan, grid.device, grid.dtype)
            remap[tensor_plan.remap_k, tensor_plan.remap_l] = 1
            h = _detect_tensor(
                grid=grid, prm=prm, plan=plan, tensor_plan=tensor_plan, beta=beta
            )
        else:
            remap[plan.remap_k, plan.remap_l] = 1
            h = _detect_numpy(grid=grid, prm=prm, plan=plan, beta=beta)
        outputs.append(struct(Hest=h))
    return outputs, remap


def _detect_tensor(grid, prm, plan, tensor_plan, beta):
    if beta <= 0 or tensor_plan.k.numel() == 0:
        return torch.empty(0, dtype=grid.dtype, device=grid.device)
    reference = csirs_reference_values(
        prm, plan, device=grid.device, real_dtype=grid.real.dtype
    )
    weighted = (
        grid[tensor_plan.k, tensor_plan.symbol, :]
        * torch.conj(reference / beta)[:, None]
    )
    target_count = 3 if plan.row == 1 else plan.ports
    flat = torch.zeros(
        (plan.group_count * target_count, grid.shape[2]),
        dtype=grid.dtype,
        device=grid.device,
    )
    flat.index_add_(0, tensor_plan.group * target_count + tensor_plan.target, weighted)
    if plan.row == 1:
        return flat.reshape(plan.group_count * 3, 1, grid.shape[2])
    flat = flat / (plan.kp_count * plan.lp_count)
    return flat.reshape(plan.group_count, plan.ports, grid.shape[2])


def _detect_numpy(grid, prm, plan, beta):
    if beta <= 0 or plan.k.size == 0:
        return np.empty(0, dtype=grid.dtype)
    reference = csirs_reference_values_numpy(prm, plan)
    weighted = grid[plan.k, plan.symbol, :] * np.conj(reference / beta)[:, None]
    target_count = 3 if plan.row == 1 else plan.ports
    flat = np.zeros((plan.group_count * target_count, grid.shape[2]), dtype=grid.dtype)
    np.add.at(flat, plan.group * target_count + plan.target, weighted)
    if plan.row == 1:
        return flat.reshape(plan.group_count * 3, 1, grid.shape[2])
    flat /= plan.kp_count * plan.lp_count
    return flat.reshape(plan.group_count, plan.ports, grid.shape[2])


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl


def _to_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
