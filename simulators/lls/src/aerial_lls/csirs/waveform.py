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

"""Complete structural translation of ``csirs/genCsirs.m``."""

from __future__ import annotations

from collections.abc import Iterable as _Iterable
from typing import Any as _Any

import numpy as np
import torch

from aerial_lls.common.gold import build_Gold_sequence as build_Gold_sequence
from aerial_lls.common.gold import (
    build_Gold_sequence_torch as build_Gold_sequence_torch,
)
from aerial_lls.csirs.configuration_tables import getCsirsConfig
from aerial_lls.csirs.mapping import (
    compile_csirs_plan,
    csirs_reference_values,
    csirs_reference_values_numpy,
    torch_csirs_plan,
)
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import request_artifact
from aerial_lls.runtime.channel_graph_cache import (
    execute_channel_graph,
    prepared_channel_value,
)
from aerial_lls.runtime.numerical_policy import active_optimization_backend
from aerial_lls.runtime.small_channels import resolve_small_channel_backend


def _prepare_csirs_waveform_inputs(
    pdus: _Iterable[_Any],
    grid: np.ndarray | torch.Tensor,
    control: _Any,
    carrier: _Any,
    tensor_grid: bool,
    row_port_counts: list[int],
) -> tuple[np.ndarray | torch.Tensor, list[_Any]]:
    """Expand the CSI-RS port grid and collect eligible waveform parameters."""
    parameters = []
    for pdu in pdus:
        if control.nPort_enable_csirs_compression > pdu.digBFInterfaces > grid.shape[2]:
            additional_ports = int(pdu.digBFInterfaces - grid.shape[2])
            if tensor_grid:
                grid = torch.cat(
                    (
                        grid,
                        torch.zeros(
                            (*grid.shape[:2], additional_ports),
                            dtype=grid.dtype,
                            device=grid.device,
                        ),
                    ),
                    dim=2,
                )
            else:
                grid = np.pad(grid, ((0, 0), (0, 0), (0, additional_ports)))
        if pdu.CSIType < 2:
            parameters.append(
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
                    beta=10 ** ((pdu.powerControlOffsetSS - 1) * 3 / 20),
                    idxSlotInFrame=carrier.idxSlotInFrame % carrier.N_slot_frame_mu,
                    N_symb_slot=carrier.N_symb_slot,
                    enablePrcdBf=pdu.enablePrcdBf,
                    PM_W=pdu.PM_W,
                    enable_csirs_compression=int(
                        row_port_counts[pdu.Row - 1]
                        >= control.nPort_enable_csirs_compression
                    ),
                )
            )
    return grid, parameters


def _request_csirs_waveform_artifact(
    control: _Any,
    carrier: _Any,
    parameters: list[_Any],
    delta: np.ndarray | torch.Tensor | None,
    remap: np.ndarray | torch.Tensor,
) -> None:
    """Request the generated CSI-RS artifact and advance its TV index."""
    artifact_name = (
        f"{control.genTV.TVname}_CSIRS_gNB_CUPHY_s"
        f"{carrier.idxSlotInFrame}p{len(parameters) - 1}"
    )
    if not request_artifact(
        "csirs.gnb", control.genTV.tvDirName, artifact_name, parameters, delta, remap
    ):
        raise RuntimeError("CSI-RS GenTV requires a post-commit artifact collector")
    control.genTV.idx += 1


def _apply_tensor_csirs_plan(
    parameter: _Any,
    plan: _Any,
    grid: torch.Tensor,
    remap: torch.Tensor,
    amplitude: float,
    antenna_count: int,
    delta: torch.Tensor | None,
) -> None:
    """Mark and scatter one CSI-RS plan into its Torch grids."""
    tensor_plan = torch_csirs_plan(plan, grid.device, grid.dtype)
    remap[tensor_plan.remap_k, tensor_plan.remap_l] = 1
    if amplitude <= 0 or tensor_plan.k.numel() == 0:
        return
    values = amplitude * csirs_reference_values(
        parameter, plan, device=grid.device, real_dtype=grid.real.dtype
    )
    weights = None
    if parameter.enablePrcdBf:
        weights = torch.as_tensor(parameter.PM_W, dtype=grid.dtype, device=grid.device)[
            :antenna_count, :
        ]
    _scatter_tensor(
        grid=grid, plan=tensor_plan, values=values, weights=weights, n_ant=antenna_count
    )
    if delta is not None:
        _scatter_tensor(
            grid=delta,
            plan=tensor_plan,
            values=values,
            weights=weights,
            n_ant=antenna_count,
        )


def _apply_numpy_csirs_plan(
    parameter: _Any,
    plan: _Any,
    grid: np.ndarray,
    remap: np.ndarray,
    amplitude: float,
    antenna_count: int,
    delta: np.ndarray | None,
) -> None:
    """Mark and scatter one CSI-RS plan into its NumPy grids."""
    remap[plan.remap_k, plan.remap_l] = 1
    if amplitude <= 0 or plan.k.size == 0:
        return
    values = amplitude * csirs_reference_values_numpy(parameter, plan)
    weights = (
        np.asarray(parameter.PM_W)[:antenna_count, :]
        if parameter.enablePrcdBf
        else None
    )
    _scatter_numpy(
        grid=grid, plan=plan, values=values, weights=weights, n_ant=antenna_count
    )
    if delta is not None:
        _scatter_numpy(
            grid=delta, plan=plan, values=values, weights=weights, n_ant=antenna_count
        )


def genCsirs(pduList, table, carrier, Xtf):
    SimCtrl = _sim_ctrl()
    row_ports, _ = getCsirsConfig()
    tensor_path = isinstance(Xtf, torch.Tensor)
    grid = Xtf if tensor_path else np.asarray(Xtf)
    if tensor_path:
        remap = torch.zeros(grid.shape[:2], dtype=torch.uint8, device=grid.device)
        trsnzp = torch.zeros_like(remap)
    else:
        remap = np.zeros(grid.shape[:2])
        trsnzp = np.zeros(grid.shape[:2])
    from aerial_lls.csirs.remapping import gen_csirs_remap

    remap, trsnzp = gen_csirs_remap(
        csirs_list=pduList, Xtf_remap=remap, Xtf_remap_trsnzp=trsnzp, csirsTable=table
    )
    grid, params = _prepare_csirs_waveform_inputs(
        pdus=pduList,
        grid=grid,
        control=SimCtrl,
        carrier=carrier,
        tensor_grid=tensor_path,
        row_port_counts=row_ports,
    )
    if params:
        save_tv = bool(
            SimCtrl.genTV.enable
            and SimCtrl.genTV.cuPHY
            and carrier.idxSlotInFrame in SimCtrl.genTV.slotIdx
        )
        if tensor_path:
            backend = active_optimization_backend()
            if backend != "original":
                cache_key = (
                    int(carrier.idxSlotInFrame),
                    tuple(grid.shape),
                    str(grid.dtype),
                )

                def prepare():
                    generated = genCsirs_cuphy(
                        Xtf=torch.zeros_like(grid),
                        CsirsParamsList=params,
                        csirsTable=table,
                        Xtf_remap=remap.clone(),
                        return_delta=True,
                    )
                    delta = generated[2].detach()
                    flat = delta.reshape(-1)
                    indices = torch.nonzero(flat != 0, as_tuple=False).reshape(-1)
                    return (
                        indices.detach(),
                        flat[indices].detach(),
                        generated[1].detach(),
                        delta,
                    )

                indices, values, remap_static, delta_static = prepared_channel_value(
                    carrier, ("csirs", cache_key), prepare
                )

                def scatter_prepared(inputs):
                    inputs["grid"].reshape(-1).index_copy_(0, indices, values)
                    inputs["remap"].copy_(remap_static)
                    return inputs["grid"], inputs["remap"]

                grid, remap = execute_channel_graph(
                    carrier,
                    ("csirs", cache_key),
                    scatter_prepared,
                    {"grid": grid, "remap": remap},
                    accepted_auto=True,
                )
                generated = (grid, remap, delta_static) if save_tv else (grid, remap)
            else:
                generated = genCsirs_cuphy(
                    Xtf=grid,
                    CsirsParamsList=params,
                    csirsTable=table,
                    Xtf_remap=remap,
                    return_delta=save_tv,
                )
        else:
            generated = genCsirs_cuphy(
                Xtf=grid,
                CsirsParamsList=params,
                csirsTable=table,
                Xtf_remap=remap,
                return_delta=save_tv,
            )
        if save_tv:
            grid, remap, delta = generated
            _request_csirs_waveform_artifact(
                control=SimCtrl,
                carrier=carrier,
                parameters=params,
                delta=delta,
                remap=remap,
            )
        else:
            grid, remap = generated
    return grid, remap, trsnzp


def genCsirs_cuphy(Xtf, CsirsParamsList, csirsTable, Xtf_remap, *, return_delta=False):
    if (
        isinstance(Xtf, torch.Tensor)
        and resolve_small_channel_backend("csirs", Xtf) == "numpy"
    ):
        host_grid = Xtf.detach().cpu().numpy().copy()
        host_remap = _to_numpy(Xtf_remap).copy()
        generated = _genCsirs_cuphy_impl(
            Xtf=host_grid,
            CsirsParamsList=CsirsParamsList,
            csirsTable=csirsTable,
            Xtf_remap=host_remap,
            return_delta=return_delta,
        )
        Xtf.copy_(torch.as_tensor(generated[0], dtype=Xtf.dtype, device=Xtf.device))
        remap = torch.as_tensor(generated[1], device=Xtf.device)
        if isinstance(Xtf_remap, torch.Tensor):
            Xtf_remap.copy_(remap.to(dtype=Xtf_remap.dtype))
            remap = Xtf_remap
        if return_delta:
            delta = torch.as_tensor(generated[2], dtype=Xtf.dtype, device=Xtf.device)
            return Xtf, remap, delta
        return Xtf, remap
    return _genCsirs_cuphy_impl(
        Xtf=Xtf,
        CsirsParamsList=CsirsParamsList,
        csirsTable=csirsTable,
        Xtf_remap=Xtf_remap,
        return_delta=return_delta,
    )


def _genCsirs_cuphy_impl(
    Xtf, CsirsParamsList, csirsTable, Xtf_remap, *, return_delta=False
):
    tensor_path = isinstance(Xtf, torch.Tensor)
    grid = Xtf if tensor_path else np.asarray(Xtf)
    remap = Xtf_remap if tensor_path else np.asarray(Xtf_remap)
    n_ant = grid.shape[2]
    delta = (
        torch.zeros_like(grid)
        if tensor_path and return_delta
        else (np.zeros_like(grid) if return_delta else None)
    )
    for prm in CsirsParamsList:
        plan = compile_csirs_plan(prm, csirsTable)
        beta = 0 if int(prm.CSIType) == 2 else float(prm.beta)
        if tensor_path:
            _apply_tensor_csirs_plan(
                parameter=prm,
                plan=plan,
                grid=grid,
                remap=remap,
                amplitude=beta,
                antenna_count=n_ant,
                delta=delta,
            )
        else:
            _apply_numpy_csirs_plan(
                parameter=prm,
                plan=plan,
                grid=grid,
                remap=remap,
                amplitude=beta,
                antenna_count=n_ant,
                delta=delta,
            )
    if return_delta:
        return grid, remap, delta
    return grid, remap


def _scatter_tensor(grid, plan, values, weights, n_ant) -> None:
    if weights is None:
        grid[plan.k, plan.symbol, torch.remainder(plan.port, n_ant)] = values
        return
    contribution = values[:, None] * weights[:, plan.port].transpose(0, 1)
    grid.index_put_((plan.k, plan.symbol), contribution, accumulate=True)


def _scatter_numpy(grid, plan, values, weights, n_ant) -> None:
    if weights is None:
        grid[plan.k, plan.symbol, np.remainder(plan.port, n_ant)] = values
        return
    contribution = values[:, None] * weights[:, plan.port].T
    np.add.at(
        grid,
        (plan.k[:, None], plan.symbol[:, None], np.arange(n_ant)[None, :]),
        contribution,
    )


def _to_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl
