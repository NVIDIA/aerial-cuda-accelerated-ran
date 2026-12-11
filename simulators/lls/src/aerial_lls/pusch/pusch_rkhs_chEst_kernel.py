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

"""Translation of ``nr_matlab/pxsch/pusch_rkhs_chEst_kernel.m``."""

from __future__ import annotations

import math
from dataclasses import dataclass as _dataclass

import numpy as np
import torch


@_dataclass(frozen=True, slots=True)
class _PuschRkhsBlockParameters:
    """Resolved sample sizes, projection controls, and output slice for one RKHS block."""

    n_sc: int
    n_dmrs_sc: int
    n_ant: int
    n_eigs: int
    n_zp: int
    n_cp: int
    num_cdm: int
    n_dmrs_symbols: int
    hamming_flag: int
    noise_method: int
    rolloff: int
    grid_mask: int
    start_input_sc: int
    start_group_sc: int
    start_output_sc: int
    n_output_sc: int
    output_offset: int


def _project_pusch_rkhs_dmrs_numpy(
    gridPrms,
    r_dmrs,
    block: _PuschRkhsBlockParameters,
    Y_dmrs,
    eigenvectors,
    proj_coeffs,
    total_noise,
):
    """Project grid and cover-code DMRS samples and accumulate noise in the existing numpy operation order."""
    for grid_index in range(2):
        grid_sc = np.arange(grid_index, block.n_sc, 2)
        if block.grid_mask >> grid_index & 1:
            grid = gridPrms[grid_index]
            for tocc_index in range(block.n_dmrs_symbols):
                removed = np.zeros((block.n_dmrs_sc, block.n_ant), dtype=np.complex128)
                tocc = (-1.0) ** (
                    tocc_index * np.arange(block.n_dmrs_symbols)
                ) / block.n_dmrs_symbols
                scrambling_start = (block.start_input_sc - block.start_group_sc) // 2
                scrambling = np.arange(
                    scrambling_start, scrambling_start + block.n_dmrs_sc
                )
                for dmrs_index in range(block.n_dmrs_symbols):
                    removed += (
                        tocc[dmrs_index]
                        * np.conj(np.asarray(r_dmrs)[scrambling, dmrs_index])[:, None]
                        * Y_dmrs[grid_sc, dmrs_index, :]
                    )
                if not int(grid.toccBitmask) >> tocc_index & 1:
                    continue
                total_noise = _project_pusch_rkhs_cover_code_numpy(
                    block=block,
                    total_noise=total_noise,
                    eigenvectors=eigenvectors,
                    proj_coeffs=proj_coeffs,
                    grid=grid,
                    tocc_index=tocc_index,
                    removed=removed,
                )
        elif block.num_cdm == 2:
            total_noise += float(np.sum(np.abs(Y_dmrs[grid_sc, :, :]) ** 2))
    return total_noise


def _select_pusch_rkhs_intervals_numpy(
    proj_coeffs,
    layer_slice,
    block: _PuschRkhsBlockParameters,
    ue_layers,
    eigenvalues,
    sum_eigenvalues,
    noise,
    corr,
):
    """Select per-UE delay intervals and update residual coefficients with the existing greedy stopping policy."""
    residual = proj_coeffs[:, :, layer_slice, :].copy()
    interval_indices = np.zeros((block.n_cp,), dtype=int)
    eq_coeffs = np.zeros(
        (block.n_eigs, block.n_ant, ue_layers, block.n_cp), dtype=np.complex128
    )
    n_intervals = 0
    eigen_rep = eigenvalues[:, None, None, None]
    for _ in range(block.n_cp):
        psd = np.sum(eigen_rep * np.abs(residual) ** 2, axis=0)
        psd = np.maximum(
            psd / (block.n_dmrs_sc * sum_eigenvalues) - noise / block.n_dmrs_sc, 0
        )
        correlation = (
            np.sum(eigen_rep * np.abs(residual) ** 2, axis=(0, 1, 2)) / sum_eigenvalues
        )
        if n_intervals:
            correlation[interval_indices[:n_intervals]] = 0
        update = int(np.argmax(correlation))
        maximum = float(correlation[update])
        if maximum <= 3.0 * noise * ue_layers * block.n_ant:
            break
        psd_update = psd[:, :, update][None, :, :]
        projection = residual[:, :, :, update]
        eigs = eigenvalues[:, None, None]
        new_coeff = eigs * psd_update / (eigs * psd_update + noise) * projection
        interval_indices[n_intervals] = update
        eq_coeffs[:, :, :, n_intervals] = new_coeff
        n_intervals += 1
        covariance = np.zeros(
            (block.n_eigs, block.n_eigs, block.n_cp), dtype=np.complex128
        )
        for interval in range(block.n_cp):
            distance = abs(interval - update)
            value = corr[:, :, distance]
            covariance[:, :, interval] = np.conj(value) if interval < update else value
        for layer in range(ue_layers):
            for antenna in range(block.n_ant):
                residual[:, antenna, layer, :] -= np.einsum(
                    "abi,b->ai", covariance, new_coeff[:, antenna, layer]
                )
    return (interval_indices, eq_coeffs, n_intervals)


def _write_pusch_rkhs_channel_estimates_numpy(
    H_est,
    ue_layers,
    layer_start,
    grid_indices,
    block: _PuschRkhsBlockParameters,
    n_intervals,
    interval_indices,
    interp_cob,
    eq_coeffs,
    zp_interp,
) -> None:
    """Interpolate each selected layer and write only its existing output subcarrier slice."""
    for ue_layer in range(ue_layers):
        layer = layer_start + ue_layer
        grid_index = int(grid_indices[layer])
        H_layer = np.zeros((block.n_sc, block.n_ant), dtype=np.complex128)
        for antenna in range(block.n_ant):
            for index in range(n_intervals):
                interval = int(interval_indices[index])
                frequency = (
                    np.arange(-grid_index, block.n_sc - grid_index, dtype=float) / 2
                )
                wave = np.exp(-2j * np.pi * frequency * interval / block.n_zp)
                interpolation = interp_cob @ eq_coeffs[:, antenna, ue_layer, index]
                rows = np.arange(1 - grid_index, block.n_sc + 1 - grid_index)
                H_layer[:, antenna] += wave * (zp_interp[rows, :] @ interpolation)
        source = np.arange(
            block.start_output_sc, block.start_output_sc + block.n_output_sc
        )
        target = np.arange(block.output_offset, block.output_offset + block.n_output_sc)
        H_est[layer][:, target] = H_layer[source, :].T / np.sqrt(
            2 ** (block.num_cdm - 1)
        )


def _project_pusch_rkhs_dmrs_torch(
    gridPrms,
    r_dmrs,
    block: _PuschRkhsBlockParameters,
    device,
    dtype,
    Y_dmrs,
    real_dtype,
    eigenvectors,
    proj_coeffs,
    total_noise,
):
    """Project grid and cover-code DMRS samples and accumulate noise in the existing torch operation order."""
    for grid_index in range(2):
        grid_sc = torch.arange(grid_index, block.n_sc, 2, device=device)
        if block.grid_mask >> grid_index & 1:
            grid = gridPrms[grid_index]
            for tocc_index in range(block.n_dmrs_symbols):
                removed = torch.zeros(
                    (block.n_dmrs_sc, block.n_ant), dtype=dtype, device=device
                )
                tocc = (-1.0) ** (
                    tocc_index * torch.arange(block.n_dmrs_symbols, device=device)
                ) / block.n_dmrs_symbols
                scrambling_start = (block.start_input_sc - block.start_group_sc) // 2
                scrambling = torch.arange(
                    scrambling_start, scrambling_start + block.n_dmrs_sc, device=device
                )
                reference = torch.as_tensor(r_dmrs, dtype=dtype, device=device)
                for dmrs_index in range(block.n_dmrs_symbols):
                    removed += (
                        tocc[dmrs_index]
                        * torch.conj(reference[scrambling, dmrs_index])[:, None]
                        * Y_dmrs[grid_sc, dmrs_index, :]
                    )
                if not int(grid.toccBitmask) >> tocc_index & 1:
                    continue
                total_noise = _project_pusch_rkhs_cover_code_torch(
                    block=block,
                    real_dtype=real_dtype,
                    device=device,
                    dtype=dtype,
                    total_noise=total_noise,
                    eigenvectors=eigenvectors,
                    proj_coeffs=proj_coeffs,
                    grid=grid,
                    tocc_index=tocc_index,
                    removed=removed,
                )
        elif block.num_cdm == 2:
            total_noise += torch.sum(torch.abs(Y_dmrs[grid_sc]) ** 2)
    return total_noise


def _select_pusch_rkhs_intervals_torch(
    proj_coeffs,
    layer_slice,
    block: _PuschRkhsBlockParameters,
    device,
    ue_layers,
    dtype,
    eigenvalues,
    sum_eigenvalues,
    noise,
    corr,
):
    """Select per-UE delay intervals and update residual coefficients with the existing greedy stopping policy."""
    residual = proj_coeffs[:, :, layer_slice, :].clone()
    interval_indices = torch.zeros(block.n_cp, dtype=torch.long, device=device)
    eq_coeffs = torch.zeros(
        (block.n_eigs, block.n_ant, ue_layers, block.n_cp), dtype=dtype, device=device
    )
    n_intervals = 0
    eigen_rep = eigenvalues[:, None, None, None]
    for _ in range(block.n_cp):
        psd = torch.sum(eigen_rep * torch.abs(residual) ** 2, dim=0)
        psd = torch.clamp(
            psd / (block.n_dmrs_sc * sum_eigenvalues) - noise / block.n_dmrs_sc, min=0
        )
        correlation = (
            torch.sum(eigen_rep * torch.abs(residual) ** 2, dim=(0, 1, 2))
            / sum_eigenvalues
        )
        if n_intervals:
            correlation[interval_indices[:n_intervals]] = 0
        update = int(torch.argmax(correlation).item())
        if (
            float(correlation[update].item())
            <= 3.0 * float(noise.item()) * ue_layers * block.n_ant
        ):
            break
        projection = residual[:, :, :, update]
        eigs = eigenvalues[:, None, None]
        power = psd[:, :, update][None]
        new_coeff = eigs * power / (eigs * power + noise) * projection
        interval_indices[n_intervals] = update
        eq_coeffs[:, :, :, n_intervals] = new_coeff
        n_intervals += 1
        covariance = torch.zeros(
            (block.n_eigs, block.n_eigs, block.n_cp), dtype=dtype, device=device
        )
        for interval in range(block.n_cp):
            distance = abs(interval - update)
            value = corr[:, :, distance]
            covariance[:, :, interval] = (
                torch.conj(value) if interval < update else value
            )
        for layer in range(ue_layers):
            for antenna in range(block.n_ant):
                residual[:, antenna, layer, :] -= torch.einsum(
                    "abi,b->ai", covariance, new_coeff[:, antenna, layer]
                )
    return (interval_indices, eq_coeffs, n_intervals)


def _write_pusch_rkhs_channel_estimates_torch(
    H_est,
    ue_layers,
    layer_start,
    grid_indices,
    block: _PuschRkhsBlockParameters,
    dtype,
    device,
    n_intervals,
    interval_indices,
    real_dtype,
    interp_cob,
    eq_coeffs,
    zp_interp,
) -> None:
    """Interpolate each selected layer and write only its existing output subcarrier slice."""
    for ue_layer in range(ue_layers):
        layer = layer_start + ue_layer
        grid_index = int(grid_indices[layer].item())
        h_layer = torch.zeros((block.n_sc, block.n_ant), dtype=dtype, device=device)
        for antenna in range(block.n_ant):
            for index in range(n_intervals):
                interval = int(interval_indices[index].item())
                frequency = (
                    torch.arange(
                        -grid_index,
                        block.n_sc - grid_index,
                        dtype=real_dtype,
                        device=device,
                    )
                    / 2
                )
                wave = torch.exp(-2j * torch.pi * frequency * interval / block.n_zp)
                interpolation = interp_cob @ eq_coeffs[:, antenna, ue_layer, index]
                rows = torch.arange(
                    1 - grid_index, block.n_sc + 1 - grid_index, device=device
                )
                h_layer[:, antenna] += wave * (zp_interp[rows] @ interpolation)
        source = torch.arange(
            block.start_output_sc,
            block.start_output_sc + block.n_output_sc,
            device=device,
        )
        target = torch.arange(
            block.output_offset, block.output_offset + block.n_output_sc, device=device
        )
        H_est[layer][:, target] = h_layer[source].T / math.sqrt(
            2 ** (block.num_cdm - 1)
        )


def _project_pusch_rkhs_cover_code_numpy(
    block: _PuschRkhsBlockParameters,
    total_noise,
    eigenvectors,
    proj_coeffs,
    grid,
    tocc_index,
    removed,
):
    """Project one enabled time-cover code, measure configured noise, and store its frequency-cover layers."""
    tocc_params = grid.toccPrms[tocc_index]
    if block.hamming_flag == 1 and block.noise_method > 1:
        index = np.arange(block.n_dmrs_sc)
        window = 0.54 - 0.46 * np.cos(2 * np.pi * index / (block.n_dmrs_sc - 1))
        workspace = np.zeros((block.n_ant, block.n_zp), dtype=np.complex128)
        workspace[:, : block.n_dmrs_sc] = (removed * window[:, None]).T
        workspace = np.fft.ifft(workspace, n=block.n_zp, axis=1) * block.n_zp
        total_noise = _measure_noise(
            total=total_noise,
            workspace=workspace,
            n_cp=block.n_cp,
            focc_mask=int(tocc_params.foccBitmask),
            method=block.noise_method,
            rolloff=block.rolloff,
            n_zp=block.n_zp,
        )
    workspace = np.zeros((block.n_eigs, block.n_ant, block.n_zp), dtype=np.complex128)
    for antenna in range(block.n_ant):
        workspace[:, antenna, : block.n_dmrs_sc] = (
            np.conj(eigenvectors) * removed[:, antenna]
        )
    workspace = np.fft.ifft(workspace, n=block.n_zp, axis=2) * block.n_zp
    if block.hamming_flag == 0 and block.noise_method > 1:
        total_noise = _measure_noise(
            total=total_noise,
            workspace=workspace[0],
            n_cp=block.n_cp,
            focc_mask=int(tocc_params.foccBitmask),
            method=block.noise_method,
            rolloff=block.rolloff,
            n_zp=block.n_zp,
        )
    for focc_index in range(2):
        if not int(tocc_params.foccBitmask) >> focc_index & 1:
            continue
        layer = int(tocc_params.foccPrms[focc_index].layerIdx)
        signal = focc_index * block.n_zp // 2 + np.arange(block.n_cp)
        proj_coeffs[:, :, layer, :] = workspace[:, :, signal]
    return total_noise


def _project_pusch_rkhs_cover_code_torch(
    block: _PuschRkhsBlockParameters,
    real_dtype,
    device,
    dtype,
    total_noise,
    eigenvectors,
    proj_coeffs,
    grid,
    tocc_index,
    removed,
):
    """Project one enabled time-cover code, measure configured noise, and store its frequency-cover layers."""
    tocc_params = grid.toccPrms[tocc_index]
    if block.hamming_flag == 1 and block.noise_method > 1:
        index = torch.arange(block.n_dmrs_sc, dtype=real_dtype, device=device)
        window = 0.54 - 0.46 * torch.cos(2 * torch.pi * index / (block.n_dmrs_sc - 1))
        workspace = torch.zeros((block.n_ant, block.n_zp), dtype=dtype, device=device)
        workspace[:, : block.n_dmrs_sc] = (removed * window[:, None]).T
        workspace = torch.fft.ifft(workspace, n=block.n_zp, dim=1) * block.n_zp
        total_noise = _measure_noise_torch(
            total=total_noise,
            workspace=workspace,
            n_cp=block.n_cp,
            focc_mask=int(tocc_params.foccBitmask),
            method=block.noise_method,
            rolloff=block.rolloff,
            n_zp=block.n_zp,
        )
    workspace = torch.zeros(
        (block.n_eigs, block.n_ant, block.n_zp), dtype=dtype, device=device
    )
    workspace[:, :, : block.n_dmrs_sc] = (
        torch.conj(eigenvectors)[:, None, :] * removed.T[None, :, :]
    )
    workspace = torch.fft.ifft(workspace, n=block.n_zp, dim=2) * block.n_zp
    if block.hamming_flag == 0 and block.noise_method > 1:
        total_noise = _measure_noise_torch(
            total=total_noise,
            workspace=workspace[0],
            n_cp=block.n_cp,
            focc_mask=int(tocc_params.foccBitmask),
            method=block.noise_method,
            rolloff=block.rolloff,
            n_zp=block.n_zp,
        )
    for focc_index in range(2):
        if not int(tocc_params.foccBitmask) >> focc_index & 1:
            continue
        layer = int(tocc_params.foccPrms[focc_index].layerIdx)
        signal = focc_index * block.n_zp // 2 + torch.arange(block.n_cp, device=device)
        proj_coeffs[:, :, layer, :] = workspace[:, :, signal]
    return total_noise


def pusch_rkhs_chEst_kernel(
    Y, H_est, r_dmrs, compBlockPrm, ueGrpPrms, uePrms, gridPrms, push_rkhs_tables
):
    if isinstance(Y, torch.Tensor):
        return pusch_rkhs_chEst_kernel_torch(
            Y=Y,
            H_est=H_est,
            r_dmrs=r_dmrs,
            compBlockPrm=compBlockPrm,
            ueGrpPrms=ueGrpPrms,
            uePrms=uePrms,
            gridPrms=gridPrms,
            push_rkhs_tables=push_rkhs_tables,
        )
    common = ueGrpPrms.computeBlocksCommonPrm
    n_ue = int(ueGrpPrms.nUe)
    num_cdm = int(ueGrpPrms.numDmrsCdmGrpsNoData)
    start_input_sc = int(compBlockPrm.startInputSc)
    n_sc = int(common.nSc)
    n_dmrs_sc = int(common.nDmrsSc)
    n_prb = int(common.nPrb)
    start_group_sc = int(ueGrpPrms.startSc)
    start_output_sc = int(compBlockPrm.startOutputScInBlock)
    n_output_sc = int(compBlockPrm.nOutputSc)
    output_offset = int(compBlockPrm.scOffsetIntoChEstBuff)
    dmrs_symbols = np.asarray(ueGrpPrms.dmrsSymIdxs, dtype=int).reshape(-1)
    n_dmrs_symbols = int(ueGrpPrms.nDmrsSym)
    n_zp = int(common.nZpDmrsSc)
    zp_index = int(common.zpIdx)
    n_cp = int(common.nCpInt)
    rolloff = int(common.rolloff)
    noise_count = float(common.nNoiseMeasurments)
    noise_method = int(common.noiseMeasurmentMethod)
    hamming_flag = int(push_rkhs_tables.rkhsPrms.hammingFlag)
    n_ant = int(ueGrpPrms.nGnbAnt)
    n_layers = int(ueGrpPrms.nLayers)
    grid_mask = int(ueGrpPrms.gridBitmask)
    grid_indices = np.asarray(ueGrpPrms.gridIdxs, dtype=int).reshape(-1)
    n_eigs = int(push_rkhs_tables.rkhsPrms.nEigs)
    eig_vec_cob = np.asarray(push_rkhs_tables.eigVecCobTable[n_prb - 1])
    zp_eigenvectors = np.asarray(push_rkhs_tables.zpDmrsScEigenVecTable[zp_index])
    eigenvectors = eig_vec_cob @ zp_eigenvectors[:, :n_dmrs_sc]
    corr = np.asarray(push_rkhs_tables.corrTable[n_prb - 1])
    interp_cob = np.asarray(push_rkhs_tables.interpCobTable[n_prb - 1])
    zp_interp = np.asarray(push_rkhs_tables.zpInterpVecTable[zp_index])
    eigenvalues = np.asarray(push_rkhs_tables.eigValTable[n_prb - 1]).reshape(n_eigs)
    sum_eigenvalues = float(push_rkhs_tables.prbPrms[n_prb - 1].sumEigValues)
    sc_indices = np.arange(start_input_sc, start_input_sc + n_sc)
    Y_dmrs = np.asarray(Y)[np.ix_(sc_indices, dmrs_symbols, np.arange(n_ant))]
    total_noise = 0.0
    proj_coeffs = np.zeros((n_eigs, n_ant, n_layers, n_cp), dtype=np.complex128)
    block = _PuschRkhsBlockParameters(
        n_sc=n_sc,
        n_dmrs_sc=n_dmrs_sc,
        n_ant=n_ant,
        n_eigs=n_eigs,
        n_zp=n_zp,
        n_cp=n_cp,
        num_cdm=num_cdm,
        n_dmrs_symbols=n_dmrs_symbols,
        hamming_flag=hamming_flag,
        noise_method=noise_method,
        rolloff=rolloff,
        grid_mask=grid_mask,
        start_input_sc=start_input_sc,
        start_group_sc=start_group_sc,
        start_output_sc=start_output_sc,
        n_output_sc=n_output_sc,
        output_offset=output_offset,
    )
    total_noise = _project_pusch_rkhs_dmrs_numpy(
        gridPrms=gridPrms,
        r_dmrs=r_dmrs,
        block=block,
        Y_dmrs=Y_dmrs,
        eigenvectors=eigenvectors,
        proj_coeffs=proj_coeffs,
        total_noise=total_noise,
    )
    if hamming_flag and noise_method > 1:
        hamming_energy = 0.3974 * n_dmrs_sc + 0.0032
        noise = total_noise / (hamming_energy * noise_count)
    else:
        noise = total_noise / noise_count
    for ue_index in range(n_ue):
        layer_start = int(uePrms[ue_index].layerStartIdx)
        ue_layers = int(uePrms[ue_index].nLayers)
        layer_slice = slice(layer_start, layer_start + ue_layers)
        (interval_indices, eq_coeffs, n_intervals) = _select_pusch_rkhs_intervals_numpy(
            proj_coeffs=proj_coeffs,
            layer_slice=layer_slice,
            block=block,
            ue_layers=ue_layers,
            eigenvalues=eigenvalues,
            sum_eigenvalues=sum_eigenvalues,
            noise=noise,
            corr=corr,
        )
        _write_pusch_rkhs_channel_estimates_numpy(
            H_est=H_est,
            ue_layers=ue_layers,
            layer_start=layer_start,
            grid_indices=grid_indices,
            block=block,
            n_intervals=n_intervals,
            interval_indices=interval_indices,
            interp_cob=interp_cob,
            eq_coeffs=eq_coeffs,
            zp_interp=zp_interp,
        )
    return H_est


def _measure_noise(total, workspace, n_cp, focc_mask, method, rolloff, n_zp):
    for focc_index in range(2):
        if focc_mask >> focc_index & 1:
            if method == 3:
                indices = focc_index * n_zp // 2 + np.arange(
                    n_cp + rolloff, n_zp // 2 - rolloff
                )
                total += float(np.sum(np.abs(workspace[:, indices]) ** 2))
        elif method == 2:
            indices = focc_index * n_zp // 2 + np.arange(0, n_zp // 2 - rolloff)
            total += float(np.sum(np.abs(workspace[:, indices]) ** 2))
    return total


def pusch_rkhs_chEst_kernel_torch(
    Y, H_est, r_dmrs, compBlockPrm, ueGrpPrms, uePrms, gridPrms, push_rkhs_tables
):
    """Torch translation of the selector-2 RKHS channel-estimation kernel."""
    common = ueGrpPrms.computeBlocksCommonPrm
    n_ue = int(ueGrpPrms.nUe)
    num_cdm = int(ueGrpPrms.numDmrsCdmGrpsNoData)
    (start_input_sc, n_sc) = (int(compBlockPrm.startInputSc), int(common.nSc))
    (n_dmrs_sc, n_prb) = (int(common.nDmrsSc), int(common.nPrb))
    start_group_sc = int(ueGrpPrms.startSc)
    start_output_sc = int(compBlockPrm.startOutputScInBlock)
    (n_output_sc, output_offset) = (
        int(compBlockPrm.nOutputSc),
        int(compBlockPrm.scOffsetIntoChEstBuff),
    )
    n_dmrs_symbols = int(ueGrpPrms.nDmrsSym)
    (n_zp, zp_index, n_cp) = (
        int(common.nZpDmrsSc),
        int(common.zpIdx),
        int(common.nCpInt),
    )
    rolloff = int(common.rolloff)
    (noise_count, noise_method) = (
        float(common.nNoiseMeasurments),
        int(common.noiseMeasurmentMethod),
    )
    hamming_flag = int(push_rkhs_tables.rkhsPrms.hammingFlag)
    (n_ant, n_layers) = (int(ueGrpPrms.nGnbAnt), int(ueGrpPrms.nLayers))
    grid_mask = int(ueGrpPrms.gridBitmask)
    n_eigs = int(push_rkhs_tables.rkhsPrms.nEigs)
    (device, dtype) = (Y.device, Y.dtype)
    real_dtype = Y.real.dtype
    dmrs_symbols = torch.as_tensor(
        np.asarray(ueGrpPrms.dmrsSymIdxs).reshape(-1), dtype=torch.long, device=device
    )
    grid_indices = torch.as_tensor(
        np.asarray(ueGrpPrms.gridIdxs).reshape(-1), dtype=torch.long, device=device
    )
    eig_vec_cob = torch.as_tensor(
        push_rkhs_tables.eigVecCobTable[n_prb - 1], dtype=dtype, device=device
    )
    zp_eigenvectors = torch.as_tensor(
        push_rkhs_tables.zpDmrsScEigenVecTable[zp_index], dtype=dtype, device=device
    )
    eigenvectors = eig_vec_cob @ zp_eigenvectors[:, :n_dmrs_sc]
    corr = torch.as_tensor(
        push_rkhs_tables.corrTable[n_prb - 1], dtype=dtype, device=device
    )
    interp_cob = torch.as_tensor(
        push_rkhs_tables.interpCobTable[n_prb - 1], dtype=dtype, device=device
    )
    zp_interp = torch.as_tensor(
        push_rkhs_tables.zpInterpVecTable[zp_index], dtype=dtype, device=device
    )
    eigenvalues = torch.as_tensor(
        push_rkhs_tables.eigValTable[n_prb - 1], dtype=real_dtype, device=device
    ).reshape(n_eigs)
    sum_eigenvalues = float(push_rkhs_tables.prbPrms[n_prb - 1].sumEigValues)
    sc_indices = torch.arange(start_input_sc, start_input_sc + n_sc, device=device)
    antennas = torch.arange(n_ant, device=device)
    Y_dmrs = Y[
        sc_indices[:, None, None], dmrs_symbols[None, :, None], antennas[None, None, :]
    ]
    total_noise = torch.zeros((), dtype=real_dtype, device=device)
    proj_coeffs = torch.zeros(
        (n_eigs, n_ant, n_layers, n_cp), dtype=dtype, device=device
    )
    block = _PuschRkhsBlockParameters(
        n_sc=n_sc,
        n_dmrs_sc=n_dmrs_sc,
        n_ant=n_ant,
        n_eigs=n_eigs,
        n_zp=n_zp,
        n_cp=n_cp,
        num_cdm=num_cdm,
        n_dmrs_symbols=n_dmrs_symbols,
        hamming_flag=hamming_flag,
        noise_method=noise_method,
        rolloff=rolloff,
        grid_mask=grid_mask,
        start_input_sc=start_input_sc,
        start_group_sc=start_group_sc,
        start_output_sc=start_output_sc,
        n_output_sc=n_output_sc,
        output_offset=output_offset,
    )
    total_noise = _project_pusch_rkhs_dmrs_torch(
        gridPrms=gridPrms,
        r_dmrs=r_dmrs,
        block=block,
        device=device,
        dtype=dtype,
        Y_dmrs=Y_dmrs,
        real_dtype=real_dtype,
        eigenvectors=eigenvectors,
        proj_coeffs=proj_coeffs,
        total_noise=total_noise,
    )
    noise = (
        total_noise / ((0.3974 * n_dmrs_sc + 0.0032) * noise_count)
        if hamming_flag and noise_method > 1
        else total_noise / noise_count
    )
    for ue_index in range(n_ue):
        layer_start = int(uePrms[ue_index].layerStartIdx)
        ue_layers = int(uePrms[ue_index].nLayers)
        layer_slice = slice(layer_start, layer_start + ue_layers)
        (interval_indices, eq_coeffs, n_intervals) = _select_pusch_rkhs_intervals_torch(
            proj_coeffs=proj_coeffs,
            layer_slice=layer_slice,
            block=block,
            device=device,
            ue_layers=ue_layers,
            dtype=dtype,
            eigenvalues=eigenvalues,
            sum_eigenvalues=sum_eigenvalues,
            noise=noise,
            corr=corr,
        )
        _write_pusch_rkhs_channel_estimates_torch(
            H_est=H_est,
            ue_layers=ue_layers,
            layer_start=layer_start,
            grid_indices=grid_indices,
            block=block,
            dtype=dtype,
            device=device,
            n_intervals=n_intervals,
            interval_indices=interval_indices,
            real_dtype=real_dtype,
            interp_cob=interp_cob,
            eq_coeffs=eq_coeffs,
            zp_interp=zp_interp,
        )
    return H_est


def _measure_noise_torch(total, workspace, n_cp, focc_mask, method, rolloff, n_zp):
    for focc_index in range(2):
        if focc_mask >> focc_index & 1:
            if method == 3:
                indices = focc_index * n_zp // 2 + torch.arange(
                    n_cp + rolloff, n_zp // 2 - rolloff, device=workspace.device
                )
                total = total + torch.sum(torch.abs(workspace[:, indices]) ** 2)
        elif method == 2:
            indices = focc_index * n_zp // 2 + torch.arange(
                0, n_zp // 2 - rolloff, device=workspace.device
            )
            total = total + torch.sum(torch.abs(workspace[:, indices]) ** 2)
    return total
