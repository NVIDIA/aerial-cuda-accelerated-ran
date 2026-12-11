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

"""Torch-native PUSCH channel-estimation and equalization frontend.

The module mirrors the live FP64 branches used by the LLS PUSCH pilots.  It
keeps received REs, channel estimates, covariance pages, equalizer weights and
equalized symbols on one device until the existing demapper/decoder boundary.
"""

from __future__ import annotations

import math
from collections.abc import Sequence as _Sequence
from copy import copy
from typing import Any

import numpy as np
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pusch.embed_dmrs_UL import embed_dmrs_UL
from aerial_lls.pusch.pusch_ChEst_LS_delayEst_MMSE import (
    _chest_par,
    _prg_re_indices,
    _update_puschTable_ChEst,
    derive_chest_mmse_coeff,
)
from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.numerical_policy import (
    active_dtype_policy,
    active_fidelity_mode,
    resolve_device,
)
from aerial_lls.runtime.profiling import profile_start, record_profile_event


def _prepared_chest_filter_table(mu, window_us, dtype_name, device_name):
    """Cache SNR/frame-invariant MMSE matrices on their execution device."""

    key = (int(mu), float(window_us), str(dtype_name), str(device_name))
    return device_resource(
        "pusch:chest-filter-table",
        key,
        lambda: _build_prepared_chest_filter_table(*key),
        family="pusch",
        kind="device-table",
    )


def _build_prepared_chest_filter_table(mu, window_us, dtype_name, device_name):

    dtype = getattr(torch, dtype_name)
    device = torch.device(device_name)
    host = derive_chest_mmse_coeff(int(mu), 0.0, float(window_us) * 1e-6)
    fields = (
        "W_lower",
        "W_middle",
        "W_upper",
        "W4_lower",
        "W4_middle",
        "W4_upper",
        "W3",
        "W2",
        "W1",
    )
    return struct(
        **{
            field: torch.as_tensor(host[field], dtype=dtype, device=device)
            for field in fields
        }
    )


def _apply_prepared_chest_table(table, prepared, delay_mean, mu, dtype, device):
    for field, value in prepared.items():
        table[field] = value
    df = 15e3 * 2 ** int(mu)
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    f_dmrs = df * torch.arange(0, 8 * 12, 2, dtype=real_dtype, device=device)
    f_data = df * torch.arange(-1, 8 * 12, dtype=real_dtype, device=device)
    shift = torch.exp(2j * torch.pi * delay_mean * f_dmrs).to(dtype)
    unshift = torch.exp(-2j * torch.pi * delay_mean * f_data).to(dtype)
    table.shiftSeq = shift
    table.shiftSeq4 = shift[: 4 * 6]
    table.unShiftSeq = unshift
    table.unShiftSeq4 = unshift[: 12 * 4 + 1]
    return table


def _resolve_pusch_chest_prb_counts(
    prb_count: int, prg_size: int, enable_prg_chest: bool
) -> list[int]:
    """Resolve authored PRG cluster counts for PUSCH channel estimation."""
    if enable_prg_chest:
        if prg_size > 4:
            raise NotImplementedError(
                "Per-PRG channel estimation supports PRG size <= 4"
            )
        cluster_prb_counts = [prg_size] * (prb_count // prg_size)
        if prb_count % prg_size:
            cluster_prb_counts.append(prb_count % prg_size)
    else:
        cluster_prb_counts = [prb_count]
    return cluster_prb_counts


def _update_pusch_chest_mmse_table_torch(
    table: Any,
    simulation_control: Any,
    algorithm: Any,
    dmrs_position: int,
    delay_spread_microseconds: torch.Tensor,
    delay_mean_microseconds: torch.Tensor,
    numerology: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Any:
    """Update the MMSE weights in table and return its debug coefficient table."""
    window_microseconds = (
        math.sqrt(12) * float(delay_spread_microseconds[dmrs_position].item())
        if getattr(algorithm, "ChEst_enable_update_W", 0)
        else float(getattr(simulation_control, "delaySpread", 2e-06)) * 1000000.0
    )
    use_prepared_table = bool(
        active_fidelity_mode() == "fast"
        and (
            not int(
                getattr(getattr(simulation_control, "genTV", struct()), "enable", 0)
            )
        )
    )
    if use_prepared_table:
        prepared_filter_table = _prepared_chest_filter_table(
            mu=numerology,
            window_us=window_microseconds,
            dtype_name=str(dtype).split(".")[-1],
            device_name=str(device),
        )
        debug_filter_table = _apply_prepared_chest_table(
            table=table,
            prepared=prepared_filter_table,
            delay_mean=delay_mean_microseconds[dmrs_position] * 1e-06,
            mu=numerology,
            dtype=dtype,
            device=device,
        )
    else:
        debug_filter_table = derive_chest_mmse_coeff(
            numerology,
            float(delay_mean_microseconds[dmrs_position].item()) * 1e-06,
            window_microseconds * 1e-06,
        )
        _update_puschTable_ChEst(table, debug_filter_table)
    return debug_filter_table


def pusch_chest_torch(
    Xtf,
    pusch_table,
    nl,
    port_idx,
    vec_scid,
    dmrs_idx,
    n_prb,
    start_prb,
    delta_f,
    max_length,
    num_dmrs_cdm_groups_no_data,
    additional_position,
    carrier,
    prg_size,
    enable_prg_chest,
    r_dmrs,
):
    """LS plus delay-estimation/MMSE channel estimation on the active device."""

    preparation_started = profile_start(synchronize_device=True)
    device = resolve_device()
    dtype = active_dtype_policy().complex
    # Some focused receiver callers provide only the numerology-dependent
    # subcarrier spacing.  Keep the prepared path usable for those callers and
    # avoid making ``carrier.mu`` a new frontend requirement.
    mu = int(getattr(carrier, "mu", round(math.log2(float(delta_f) / 15e3))))
    values = torch.as_tensor(Xtf, dtype=dtype, device=device)
    references = torch.as_tensor(r_dmrs, dtype=dtype, device=device)
    table = copy(pusch_table)
    n_rx = values.shape[2]
    h_ls = [
        torch.zeros((values.shape[0], nl, n_rx), dtype=dtype, device=device)
        for _ in range(additional_position + 1)
    ]
    estimates = [
        torch.zeros((n_rx, nl, values.shape[0]), dtype=dtype, device=device)
        for _ in range(additional_position + 1)
    ]
    r0_acc = torch.zeros(additional_position + 1, dtype=dtype, device=device)
    r1_acc = torch.zeros(additional_position + 1, dtype=dtype, device=device)

    prb_counts = _resolve_pusch_chest_prb_counts(n_prb, prg_size, enable_prg_chest)
    record_profile_event(
        "pusch.gnb_rx.chest.preparation",
        preparation_started,
        synchronize_device=True,
        positions=additional_position + 1,
        prg_count=len(prb_counts),
    )

    ls_started = profile_start(synchronize_device=True)
    fast_prg_batch = bool(
        active_fidelity_mode() == "fast" and enable_prg_chest and len(prb_counts) > 1
    )
    for position in range(additional_position + 1):
        if fast_prg_batch:
            local, r0, r1 = _ls_main_torch(
                Y=values,
                nl=nl,
                port_idx=port_idx,
                n_scid=vec_scid,
                symbols=dmrs_idx[position],
                n_prb=n_prb,
                start_prb=start_prb,
                max_length=max_length,
                r_dmrs=references,
                correlation_prb_counts=tuple(prb_counts),
            )
            h_ls[position].copy_(local)
            r0_acc[position] = r0
            r1_acc[position] = r1
            continue
        for prg_index, prb_count in enumerate(prb_counts):
            prb_start = start_prb + sum(prb_counts[:prg_index])
            re_indices = torch.as_tensor(
                _prg_re_indices(start_prb, prb_counts, prg_index),
                dtype=torch.int64,
                device=device,
            )
            local, r0, r1 = _ls_main_torch(
                Y=values,
                nl=nl,
                port_idx=port_idx,
                n_scid=vec_scid,
                symbols=dmrs_idx[position],
                n_prb=prb_count,
                start_prb=prb_start,
                max_length=max_length,
                r_dmrs=references,
            )
            h_ls[position][re_indices] = local[re_indices]
            r0_acc[position] += r0
            r1_acc[position] += r1
    record_profile_event(
        "pusch.gnb_rx.chest.ls_estimation",
        ls_started,
        synchronize_device=True,
        positions=additional_position + 1,
        prg_count=len(prb_counts),
    )

    delay_started = profile_start(synchronize_device=True)
    if not fast_prg_batch:
        r0_acc /= len(prb_counts)
        r1_acc /= len(prb_counts)
    r0 = r0_acc.mean().repeat(additional_position + 1)
    r1 = r1_acc.mean().repeat(additional_position + 1)
    p_dmrs = 2 if nl == 1 else 4
    delay_mean = -torch.angle(r1) / (2 * math.pi * p_dmrs)
    delay_spread = torch.sqrt(
        torch.clamp(2 * (1 - torch.abs(r1) / torch.real(r0)), min=0)
    ) / (2 * math.pi * p_dmrs)
    delay_mean_us = delay_mean / float(delta_f) * 1e6
    delay_spread_us = delay_spread / float(delta_f) * 1e6

    sim = getattr(table, "SimCtrl", struct())
    alg = getattr(sim, "alg", struct())
    if getattr(alg, "ChEst_enable_quantize_delay_spread_est", 0):
        levels = torch.as_tensor(
            np.asarray(alg.ChEst_quantize_levels_delay_spread_est, dtype=float) * 1e6,
            dtype=active_dtype_policy().real,
            device=device,
        )
        indices = torch.searchsorted(levels, delay_spread_us).clamp(
            max=levels.numel() - 1
        )
        delay_spread_us = levels[indices]
    record_profile_event(
        "pusch.gnb_rx.chest.delay_estimation",
        delay_started,
        synchronize_device=True,
        positions=additional_position + 1,
    )

    debug_table = None
    mmse_started = profile_start(synchronize_device=True)
    for position in range(additional_position + 1):
        debug_table = _update_pusch_chest_mmse_table_torch(
            table, sim, alg, position, delay_spread_us, delay_mean_us, mu, dtype, device
        )
        if fast_prg_batch and len(set(prb_counts)) == 1 and prb_counts[0] <= 3:
            estimates[position].copy_(
                _mmse_prg_batch_torch(
                    h_ls=h_ls[position],
                    table=table,
                    nl=nl,
                    port_idx=port_idx,
                    prb_counts=tuple(prb_counts),
                    start_prb=start_prb,
                    cdm_groups=num_dmrs_cdm_groups_no_data,
                )
            )
            continue
        for prg_index, prb_count in enumerate(prb_counts):
            prb_start = start_prb + sum(prb_counts[:prg_index])
            re_indices = torch.as_tensor(
                _prg_re_indices(start_prb, prb_counts, prg_index),
                dtype=torch.int64,
                device=device,
            )
            local = _mmse_main_torch(
                h_ls=h_ls[position],
                table=table,
                nl=nl,
                port_idx=port_idx,
                n_prb=prb_count,
                start_prb=prb_start,
                cdm_groups=num_dmrs_cdm_groups_no_data,
            )
            estimates[position][:, :, re_indices] = local[:, :, re_indices]
    record_profile_event(
        "pusch.gnb_rx.chest.mmse_filtering",
        mmse_started,
        synchronize_device=True,
        positions=additional_position + 1,
        prg_count=len(prb_counts),
    )

    debug = []
    if (
        getattr(getattr(sim, "genTV", struct()), "enable_logging_dbg_pusch_chest", 0)
        == 1
    ):
        debug = struct(
            H_LS_est=h_ls,
            R1=r1,
            delay_mean=delay_mean,
            shiftSeq=torch.as_tensor(debug_table.shiftSeq, dtype=dtype, device=device),
            shiftSeq4=torch.as_tensor(
                debug_table.shiftSeq4, dtype=dtype, device=device
            ),
            unShiftSeq=torch.as_tensor(
                debug_table.unShiftSeq, dtype=dtype, device=device
            ),
            unShiftSeq4=torch.as_tensor(
                debug_table.unShiftSeq4, dtype=dtype, device=device
            ),
        )
    return estimates, delay_mean_us, delay_spread_us, debug


def pusch_ls_mmse_torch(
    Xtf,
    table,
    nl,
    port_idx,
    vec_scid,
    dmrs_symbols,
    n_prb,
    start_prb,
    max_length,
    r_dmrs,
    cdm_groups,
):
    """Selector-0 LS/MMSE path for allocations outside legacy 8-PRB clusters."""

    h_ls, _r0, _r1 = _ls_main_torch(
        Y=Xtf,
        nl=nl,
        port_idx=port_idx,
        n_scid=vec_scid,
        symbols=dmrs_symbols,
        n_prb=n_prb,
        start_prb=start_prb,
        max_length=max_length,
        r_dmrs=r_dmrs,
    )
    return _mmse_main_torch(
        h_ls=h_ls,
        table=table,
        nl=nl,
        port_idx=port_idx,
        n_prb=n_prb,
        start_prb=start_prb,
        cdm_groups=cdm_groups,
    )


def _ls_main_torch(
    Y,
    nl,
    port_idx,
    n_scid,
    symbols,
    n_prb,
    start_prb,
    max_length,
    r_dmrs,
    *,
    correlation_prb_counts=None,
):
    device = Y.device
    dtype = Y.dtype
    ports = tuple(int(value) - 1 for value in np.asarray(port_idx).reshape(-1))
    parameters = _chest_par(
        nl=nl,
        portIdx=np.asarray(port_idx).reshape(-1).astype(np.uint8) - 1,
        n_scid=n_scid,
        symIdx_dmrs=symbols,
        maxLength=max_length,
    )
    result = torch.zeros((Y.shape[0], nl, Y.shape[2]), dtype=dtype, device=device)
    r0_total = torch.zeros((), dtype=dtype, device=device)
    r1_total = torch.zeros((), dtype=dtype, device=device)
    standard = n_prb // 4
    remainder = n_prb % 4
    clusters = [(start_prb + 4 * index, 4) for index in range(standard)]
    if remainder:
        clusters.append((start_prb + 4 * standard, remainder))
    if active_fidelity_mode() == "fast":
        correlation_counts = (
            tuple(correlation_prb_counts)
            if correlation_prb_counts is not None
            else tuple(count for _, count in clusters)
        )
        result, r0_total, r1_total = _ls_kernel_torch(
            Y=Y,
            r_dmrs=r_dmrs,
            parameters=parameters,
            ports=ports,
            start_prb=start_prb,
            n_prb=n_prb,
            cluster_prb_counts=correlation_counts,
        )
        # The translated MATLAB estimator uses six LS REs per PRB in its
        # special small-allocation branch even for multiple layers.  Preserve
        # that normalization so the serialized R0/R1 delay-estimation state
        # matches LLS.
        valid_per_prb = 6 if nl == 1 or n_prb <= 3 else 3
        r0_den = valid_per_prb * n_prb
        r1_den = sum(max(valid_per_prb * count - 1, 1) for count in correlation_counts)
        return (
            result,
            r0_total / r0_den / nl / Y.shape[2],
            r1_total / r1_den / nl / Y.shape[2],
        )
    for cluster_start, cluster_prbs in clusters:
        local, r0, r1 = _ls_kernel_torch(
            Y=Y,
            r_dmrs=r_dmrs,
            parameters=parameters,
            ports=ports,
            start_prb=cluster_start,
            n_prb=cluster_prbs,
        )
        result += local
        r0_total += r0
        r1_total += r1
    valid_per_prb = 6 if nl == 1 or n_prb <= 3 else 3
    r0_den = valid_per_prb * n_prb
    r1_den = sum(max(valid_per_prb * count - 1, 1) for _, count in clusters)
    return (
        result,
        r0_total / r0_den / nl / Y.shape[2],
        r1_total / r1_den / nl / Y.shape[2],
    )


def _combine_pusch_dmrs_cover_codes_torch(
    parameters: Any,
    dmrs_ports: _Sequence[int],
    grids: tuple[int, ...],
    received_grids: torch.Tensor,
    frequency_cover_code: torch.Tensor,
    combined_symbols: torch.Tensor,
) -> None:
    """Combine DMRS time and frequency cover codes for each PUSCH layer."""
    for layer_index in range(parameters.nl):
        grid_index = (dmrs_ports[layer_index] & 2) >> 1
        grid_position = grids.index(grid_index)
        if parameters.maxLength == 1:
            covered_symbols = received_grids[:, 0, grid_position, :]
        elif (dmrs_ports[layer_index] & 4) >> 2 == 0:
            covered_symbols = (
                received_grids[:, 0, grid_position, :]
                + received_grids[:, 1, grid_position, :]
            ) / 2
        else:
            covered_symbols = (
                received_grids[:, 0, grid_position, :]
                - received_grids[:, 1, grid_position, :]
            ) / 2
        if dmrs_ports[layer_index] & 1:
            covered_symbols = covered_symbols * frequency_cover_code[:, None]
        combined_symbols[:, layer_index, :] = covered_symbols


def _ls_kernel_torch(
    Y,
    r_dmrs,
    parameters,
    ports,
    start_prb,
    n_prb,
    *,
    cluster_prb_counts=None,
):
    device, dtype = Y.device, Y.dtype
    n_dmrs = n_prb * 6
    dmrs_re = 12 * (start_prb - 1) + 2 * torch.arange(n_dmrs, device=device)
    scramble_re = 6 * (start_prb - 1) + torch.arange(n_dmrs, device=device)
    symbols = (
        torch.as_tensor(parameters.symIdx_dmrs[: parameters.maxLength], device=device)
        - 1
    )
    grids = tuple(sorted({(port & 2) >> 1 for port in ports}))
    received = torch.stack(
        [Y[(dmrs_re + grid).long()][:, symbols.long(), :] for grid in grids], dim=2
    )
    for grid_position in range(len(grids)):
        scid = int(parameters.n_scid[min(grid_position, len(parameters.n_scid) - 1)])
        if r_dmrs.ndim == 2:
            sequence = r_dmrs[scramble_re.long()][:, symbols.long()]
        else:
            sequence = r_dmrs[scramble_re.long()][:, symbols.long(), scid]
        received[:, :, grid_position, :] *= torch.conj(sequence)[:, :, None]
    f_occ = torch.ones(n_dmrs, dtype=active_dtype_policy().real, device=device)
    f_occ[1::2] = -1
    combined = torch.zeros(
        (n_dmrs, parameters.nl, Y.shape[2]), dtype=dtype, device=device
    )
    _combine_pusch_dmrs_cover_codes_torch(
        parameters=parameters,
        dmrs_ports=ports,
        grids=grids,
        received_grids=received,
        frequency_cover_code=f_occ,
        combined_symbols=combined,
    )
    result = torch.zeros(
        (Y.shape[0], parameters.nl, Y.shape[2]), dtype=dtype, device=device
    )
    result[dmrs_re.long()] = combined
    correlation = (
        combined if parameters.nl == 1 else 0.5 * (combined[0::2] + combined[1::2])
    )
    r0 = torch.sum(torch.conj(correlation) * correlation)
    adjacent = torch.conj(correlation[:-1]) * correlation[1:]
    if cluster_prb_counts and len(cluster_prb_counts) > 1:
        valid_per_prb = 6 if parameters.nl == 1 else 3
        boundary_ends = tuple(
            int(value)
            for value in np.cumsum(cluster_prb_counts[:-1]) * valid_per_prb - 1
        )
        pieces = []
        start = 0
        for boundary in boundary_ends:
            pieces.append(adjacent[start:boundary])
            start = boundary + 1
        pieces.append(adjacent[start:])
        adjacent = torch.cat(pieces)
    r1 = torch.sum(adjacent)
    return result, r0, r1


def _select_pusch_mmse_filter_segments_torch(
    table: Any, prb_count: int, first_prb: int
) -> tuple[bool, list[tuple[Any, int, int, int, int, int]], Any, Any]:
    """Select MMSE coefficient windows and RE shift sequences for one allocation."""
    standard_layout = prb_count % 4 == 0 and prb_count >= 8
    if standard_layout:
        (lower_weights, middle_weights, upper_weights) = (
            table.W_lower,
            table.W_middle,
            table.W_upper,
        )
        (shift_sequence, unshift_sequence) = (table.shiftSeq, table.unShiftSeq)
        filter_segments = [(lower_weights, first_prb, 8, 1, 4, 0)]
        filter_segments += [
            (middle_weights, first_prb + segment_index * 4 - 2, 8, 3, 4, 0)
            for segment_index in range(1, (prb_count - 8) // 4 + 1)
        ]
        filter_segments.append((upper_weights, first_prb + prb_count - 8, 8, 5, 4, 0))
    elif prb_count <= 3:
        weights = [None, table.W1, table.W2, table.W3][prb_count]
        (shift_sequence, unshift_sequence) = (table.shiftSeq4, table.unShiftSeq4)
        filter_segments = [(weights, first_prb, prb_count, 1, prb_count, 0)]
    else:
        (lower_weights, middle_weights, upper_weights) = (
            table.W4_lower,
            table.W4_middle,
            table.W4_upper,
        )
        (shift_sequence, unshift_sequence) = (table.shiftSeq4, table.unShiftSeq4)
        remainder = 1 if (prb_count - 4) % 2 else 0
        middle_segment_count = (
            (prb_count - 3) // 2 if remainder else (prb_count - 4) // 2
        )
        filter_segments = [(lower_weights, first_prb, 4, 1, 2, 0)]
        filter_segments += [
            (middle_weights, 2 * (segment_index - 1) + 1 + first_prb, 4, 2, 2, 0)
            for segment_index in range(1, middle_segment_count + 1)
        ]
        filter_segments.append(
            (
                upper_weights,
                first_prb + prb_count - 4,
                4,
                4 if remainder else 3,
                1 if remainder else 2,
                remainder,
            )
        )
    return (standard_layout, filter_segments, shift_sequence, unshift_sequence)


def _mmse_main_torch(h_ls, table, nl, port_idx, n_prb, start_prb, cdm_groups):
    device, dtype = h_ls.device, h_ls.dtype
    ports = tuple(int(value) - 1 for value in np.asarray(port_idx).reshape(-1))
    output = torch.zeros_like(h_ls)
    standard_layout, segments, shift, unshift = (
        _select_pusch_mmse_filter_segments_torch(table, n_prb, start_prb)
    )
    shift_t = torch.as_tensor(shift, dtype=dtype, device=device)
    unshift_t = torch.as_tensor(unshift, dtype=dtype, device=device)
    fast_batched_middle = bool(
        standard_layout
        and active_fidelity_mode() == "fast"
        and not int(
            getattr(
                getattr(getattr(table, "SimCtrl", struct()), "genTV", struct()),
                "enable",
                0,
            )
        )
        and len(segments) > 2
    )
    if fast_batched_middle:
        _apply_standard_mmse_edge_torch(
            output=output,
            h_ls=h_ls,
            segment=segments[0],
            shift=shift_t,
            unshift=unshift_t,
            ports=ports,
            nl=nl,
        )
        _apply_standard_mmse_middle_batch_torch(
            output=output,
            h_ls=h_ls,
            segments=segments[1:-1],
            shift=shift_t,
            unshift=unshift_t,
            ports=ports,
            nl=nl,
        )
        _apply_standard_mmse_edge_torch(
            output=output,
            h_ls=h_ls,
            segment=segments[-1],
            shift=shift_t,
            unshift=unshift_t,
            ports=ports,
            nl=nl,
        )
        result = output.permute(2, 1, 0)
        return result * math.sqrt(2) if cdm_groups == 1 else result

    matrix_cache = {}
    for (
        weights,
        dmrs_start,
        dmrs_count,
        estimate_start,
        estimate_count,
        remainder,
    ) in segments:
        dmrs_len = dmrs_count * 6
        dmrs_re = 12 * (dmrs_start - 1) + 2 * torch.arange(dmrs_len, device=device)
        estimate_re = torch.arange(
            12 * (dmrs_start + estimate_start - 2),
            12 * (dmrs_start + estimate_start + estimate_count - 2),
            device=device,
        )
        local_data = torch.arange(
            12 * (estimate_start - 1),
            12 * (estimate_start + estimate_count - 1) + 1,
            device=device,
        )
        matrix = matrix_cache.get(id(weights))
        if matrix is None:
            matrix = torch.as_tensor(weights, dtype=dtype, device=device)
            matrix_cache[id(weights)] = matrix
        rotated = h_ls[dmrs_re.long()] * shift_t[:dmrs_len, None, None]
        local = torch.einsum("od,dla->ola", matrix, rotated)
        if remainder:
            local = local[12:]
        local = local * unshift_t[local_data.long(), None, None]
        for layer in range(nl):
            selected = (
                local[1:, layer]
                if ((ports[layer] & 2) >> 1) == 0
                else local[:-1, layer]
            )
            output[estimate_re.long(), layer] = selected
    result = output.permute(2, 1, 0)
    return result * math.sqrt(2) if cdm_groups == 1 else result


def _mmse_prg_batch_torch(
    h_ls,
    table,
    nl,
    port_idx,
    prb_counts,
    start_prb,
    cdm_groups,
):
    """Apply identical one-to-three-PRB MMSE filters in one GPU batch."""

    if not prb_counts or len(set(prb_counts)) != 1:
        raise ValueError("batched MMSE PRGs must have one common size")
    prb_count = int(prb_counts[0])
    if prb_count not in (1, 2, 3):
        raise ValueError("batched MMSE PRGs support one to three PRBs")
    device, dtype = h_ls.device, h_ls.dtype
    ports = tuple(int(value) - 1 for value in np.asarray(port_idx).reshape(-1))
    weights = [None, table.W1, table.W2, table.W3][prb_count]
    matrix = torch.as_tensor(weights, dtype=dtype, device=device)
    shift = torch.as_tensor(table.shiftSeq4, dtype=dtype, device=device)
    unshift = torch.as_tensor(table.unShiftSeq4, dtype=dtype, device=device)
    starts = torch.as_tensor(
        start_prb + np.cumsum((0,) + tuple(prb_counts[:-1])),
        dtype=torch.int64,
        device=device,
    )
    dmrs_local = 2 * torch.arange(6 * prb_count, device=device)
    dmrs_re = 12 * (starts[:, None] - 1) + dmrs_local[None, :]
    estimate_local = torch.arange(12 * prb_count, device=device)
    estimate_re = 12 * (starts[:, None] - 1) + estimate_local[None, :]
    rotated = h_ls[dmrs_re] * shift[: 6 * prb_count][None, :, None, None]
    local = torch.einsum("od,gdla->gola", matrix, rotated)
    local = local * unshift[: 12 * prb_count + 1][None, :, None, None]
    output = torch.zeros_like(h_ls)
    flat_re = estimate_re.reshape(-1)
    for layer in range(nl):
        selected = (
            local[:, 1:, layer, :]
            if ((ports[layer] & 2) >> 1) == 0
            else local[:, :-1, layer, :]
        )
        output[flat_re, layer] = selected.reshape(-1, h_ls.shape[2])
    result = output.permute(2, 1, 0)
    return result * math.sqrt(2) if cdm_groups == 1 else result


def _apply_standard_mmse_edge_torch(
    output, h_ls, segment, shift, unshift, ports, nl
) -> None:
    weights, dmrs_start, dmrs_count, estimate_start, estimate_count, _ = segment
    device = h_ls.device
    weights = torch.as_tensor(weights, dtype=h_ls.dtype, device=device)
    dmrs_len = dmrs_count * 6
    dmrs_re = 12 * (dmrs_start - 1) + 2 * torch.arange(dmrs_len, device=device)
    estimate_re = torch.arange(
        12 * (dmrs_start + estimate_start - 2),
        12 * (dmrs_start + estimate_start + estimate_count - 2),
        device=device,
    )
    local_data = torch.arange(
        12 * (estimate_start - 1),
        12 * (estimate_start + estimate_count - 1) + 1,
        device=device,
    )
    rotated = h_ls[dmrs_re.long()] * shift[:dmrs_len, None, None]
    local = torch.einsum("od,dla->ola", weights, rotated)
    local = local * unshift[local_data.long(), None, None]
    for layer in range(nl):
        selected = (
            local[1:, layer] if ((ports[layer] & 2) >> 1) == 0 else local[:-1, layer]
        )
        output[estimate_re.long(), layer] = selected


def _apply_standard_mmse_middle_batch_torch(
    output, h_ls, segments, shift, unshift, ports, nl
) -> None:
    """Apply every identical 8-PRB middle filter in one batched launch."""

    device = h_ls.device
    starts = torch.as_tensor(
        [segment[1] for segment in segments], dtype=torch.int64, device=device
    )
    local_dmrs = 2 * torch.arange(48, dtype=torch.int64, device=device)
    dmrs_re = 12 * (starts[:, None] - 1) + local_dmrs[None, :]
    estimate_re = (
        12 * (starts[:, None] + 1)
        + torch.arange(48, dtype=torch.int64, device=device)[None, :]
    )
    rotated = h_ls[dmrs_re] * shift[:48][None, :, None, None]
    weights = torch.as_tensor(segments[0][0], dtype=h_ls.dtype, device=device)
    local = torch.einsum("od,sdla->sola", weights, rotated)
    local = local * unshift[24:73][None, :, None, None]
    for layer in range(nl):
        selected = (
            local[:, 1:, layer]
            if ((ports[layer] & 2) >> 1) == 0
            else local[:, :-1, layer]
        )
        output[estimate_re, layer] = selected


def _accumulate_dmrs_residual_covariance_torch(
    dmrs_idx: Any,
    params: Any,
    residual: torch.Tensor,
    sc_mask: torch.Tensor,
    n_prb: int,
    n_rx: int,
    identity: torch.Tensor,
    covariance: torch.Tensor,
    regularizer: float,
    sample_counts: torch.Tensor,
) -> None:
    """Accumulate residual covariance pages in the configured DMRS sample order."""
    symbol_offset = 0
    for position, symbols in enumerate(dmrs_idx):
        count = len(symbols)
        selected = residual[
            :, sc_mask, symbol_offset : symbol_offset + count, :
        ].reshape(n_prb, -1, n_rx)
        if active_fidelity_mode() == "exact":
            # Match MATLAB jj/DMRS loop order: a device-dependent reduction tree
            # can move covariance artifacts beyond the existing RMS gate.
            pages_prb = 1e-10 * identity[None, :, :].repeat(n_prb, 1, 1)
            for sample in range(selected.shape[1]):
                vector = selected[:, sample, :]
                pages_prb = pages_prb + vector[:, :, None] * torch.conj(
                    vector[:, None, :]
                )
            pages = pages_prb.permute(1, 2, 0)
        else:
            pages = torch.einsum("pka,pkb->abp", selected, torch.conj(selected))
            pages = pages + 1e-10 * identity[:, :, None]
        denom = (6 if int(params.numDmrsCdmGrpsNoData) == 1 else 12) * count
        covariance[:, :, :, position] = (
            pages / denom + regularizer * identity[:, :, None]
        )
        sample_counts[:, position] = selected.shape[1]
        symbol_offset += count


def _average_noise_covariance_frequency_windows_torch(
    params: Any,
    additional_position: int,
    n_prb: int,
    device: torch.device,
    noise_per_prb: torch.Tensor,
    subslot: int,
    dtype: torch.dtype,
    sample_counts: torch.Tensor,
    covariance: torch.Tensor,
) -> torch.Tensor:
    """Average covariance pages over noise-qualified neighboring PRB windows."""
    # Use edge-adjusted PRB windows and the configured noise-power threshold.
    # Subslot processing intentionally leaves the final DMRS position unaveraged.
    window_size = int(params.win_size_avg_nCov_prbs_fd)
    one_side = (window_size - 1) // 2
    windows = []
    for prb in range(n_prb):
        index = prb + 1
        window_start = max(1, index - one_side)
        window_end = min(n_prb, index + one_side)
        first = min(max(window_end - window_size + 1, 1), window_start)
        last = max(min(window_start + window_size - 1, n_prb), window_end)
        windows.append(list(range(first - 1, last)))
    max_window_length = max(map(len, windows))
    indices = torch.as_tensor(
        [window + [0] * (max_window_length - len(window)) for window in windows],
        dtype=torch.int64,
        device=device,
    )
    valid_window_entry = torch.as_tensor(
        [
            [True] * len(window) + [False] * (max_window_length - len(window))
            for window in windows
        ],
        dtype=torch.bool,
        device=device,
    )
    source = covariance.permute(2, 3, 0, 1)
    noise_db = 10 * torch.log10(noise_per_prb)
    window_noise_db = noise_db[indices]
    include = (
        torch.abs(window_noise_db - noise_db[:, None, :])
        <= float(params.threshold_avg_nCov_prbs_fd_dB)
    ) & valid_window_entry[:, :, None]
    max_positions = additional_position + 1 if subslot == 0 else additional_position
    if max_positions:
        included = include[:, :, :max_positions]
        included_count = included.sum(dim=1)
        window_covariance = source[indices, :max_positions]
        averaged = (window_covariance * included[..., None, None].to(dtype)).sum(
            dim=1
        ) / included_count[..., None, None]
        averaged_source = source.clone()
        averaged_source[:, :max_positions] = averaged
        covariance = averaged_source.permute(2, 3, 0, 1)
        sample_counts[:, :max_positions] *= included_count.to(sample_counts.dtype)
    return covariance


def _shrink_or_average_dmrs_covariance_torch(
    params: Any,
    additional_position: int,
    subslot: int,
    sample_counts: torch.Tensor,
    n_prb: int,
    covariance: torch.Tensor,
) -> torch.Tensor:
    """Apply configured covariance shrinkage or averaging across DMRS positions."""
    if getattr(params, "enable_nCov_shrinkage", 0) and active_fidelity_mode() == "fast":
        method = int(getattr(params, "nCov_shrinkage_method", 0))
        if subslot == 0:
            matrices = covariance.permute(2, 3, 0, 1).mean(dim=1)
            counts = sample_counts.sum(dim=1)
            shrunk = _covariance_shrink_batch_torch(matrices, counts, method)
            covariance = (
                shrunk.permute(1, 2, 0)[:, :, :, None].expand_as(covariance).clone()
            )
        else:
            matrices = covariance.permute(2, 3, 0, 1)
            shrunk = _covariance_shrink_batch_torch(matrices, sample_counts, method)
            covariance = shrunk.permute(2, 3, 0, 1)
    elif getattr(params, "enable_nCov_shrinkage", 0):
        method = int(getattr(params, "nCov_shrinkage_method", 0))
        for prb in range(n_prb):
            if subslot == 0:
                shrunk = _covariance_shrink_torch(
                    covariance[:, :, prb, :].mean(dim=2),
                    sample_counts[prb].sum(),
                    method,
                )
                covariance[:, :, prb, :] = shrunk[:, :, None]
            else:
                for position in range(additional_position + 1):
                    covariance[:, :, prb, position] = _covariance_shrink_torch(
                        covariance[:, :, prb, position],
                        sample_counts[prb, position],
                        method,
                    )
    elif subslot == 0:
        covariance = covariance.mean(dim=3, keepdim=True).expand_as(covariance).clone()
    return covariance


def estimate_noise_covariance_torch(
    Xtf,
    r_dmrs,
    h_est,
    params,
    pusch_table,
    dmrs_idx,
    sym_idx_dmrs,
    nl,
    port_idx,
    additional_position,
):
    Xtf = Xtf.to(dtype=active_dtype_policy().complex)
    device, dtype = Xtf.device, Xtf.dtype
    n_rx = Xtf.shape[2]
    n_prb = int(params.nPrb)
    start_prb = int(params.startPrb)
    dmrs_symbols = [int(symbol) - 1 for symbol in sym_idx_dmrs]
    dmrs_grid = embed_dmrs_UL(
        Xtf=torch.zeros_like(Xtf),
        r_dmrs=r_dmrs,
        nl=nl,
        portIdx=port_idx,
        n_scid=params.n_scid,
        symIdx_dmrs=sym_idx_dmrs,
        Nt_dmrs=params.Nt_dmrs,
        energy=params.energy,
        nPrb=n_prb,
        startPrb=start_prb,
        pdschTable=pusch_table,
        enableTfPrcd=params.enableTfPrcd,
        enablePrcdBf=0,
        PM_W=[],
        scrSeq=[],
    )
    estimates = torch.stack(h_est, dim=-1)
    re_indices = torch.arange(
        (start_prb - 1) * 12, (start_prb + n_prb - 1) * 12, device=device
    )
    residual = Xtf[re_indices.long()][:, dmrs_symbols, :].clone()
    denormalization = (
        math.sqrt(nl)
        if getattr(pusch_table.SimCtrl, "normalize_pusch_tx_power_over_layers", 0)
        else 1.0
    )
    dmrs_count = len(dmrs_symbols)
    for layer in range(nl):
        for symbol_position, symbol in enumerate(dmrs_symbols):
            position = (
                math.ceil(
                    (symbol_position + 1) * (1 + additional_position) / dmrs_count
                )
                - 1
            )
            residual[:, symbol_position, :] -= (
                denormalization
                * dmrs_grid[re_indices.long(), symbol, layer, None]
                * estimates[:, layer, re_indices.long(), position].transpose(0, 1)
            )
    residual = residual.reshape(n_prb, 12, dmrs_count, n_rx)
    sc_mask = (
        torch.arange(12, device=device) % 2 == 0
        if int(params.numDmrsCdmGrpsNoData) == 1
        else torch.ones(12, dtype=torch.bool, device=device)
    )
    covariance = torch.zeros(
        (n_rx, n_rx, n_prb, additional_position + 1), dtype=dtype, device=device
    )
    sample_counts = torch.zeros(
        (n_prb, additional_position + 1),
        dtype=active_dtype_policy().real,
        device=device,
    )
    regularizer = float(getattr(params, "Rww_regularizer_val", 0.0))
    identity = torch.eye(n_rx, dtype=dtype, device=device)
    _accumulate_dmrs_residual_covariance_torch(
        dmrs_idx=dmrs_idx,
        params=params,
        residual=residual,
        sc_mask=sc_mask,
        n_prb=n_prb,
        n_rx=n_rx,
        identity=identity,
        covariance=covariance,
        regularizer=regularizer,
        sample_counts=sample_counts,
    )
    # ``torch.diagonal`` leaves the page axes as (PRB, DMRS position).  Keep
    # that order so the following reduction averages over PRBs, matching
    # MATLAB/NumPy.  Transposing here incorrectly produced one noise value per
    # PRB and made subslot accumulation grow by about 6 dB.
    noise_per_prb = (
        torch.real(torch.diagonal(covariance, dim1=0, dim2=1)).abs().sum(dim=-1) / n_rx
    )
    noise_per_dmrs = noise_per_prb.mean(dim=0).reshape(-1, 1)
    subslot = int(getattr(pusch_table.SimCtrl, "subslot_proc_option", 0))
    noise = (
        noise_per_dmrs.mean().repeat(additional_position + 1).reshape(-1, 1)
        if subslot == 0
        else torch.cumsum(noise_per_dmrs, dim=0)
        / torch.arange(1, additional_position + 2, device=device)[:, None]
    )
    if int(getattr(params, "enable_avg_nCov_prbs_fd", 0)):
        # Match the MATLAB/NumPy frequency-domain covariance averaging before
        # shrinkage.  Each PRB uses an edge-adjusted window and retains only
        # neighbours whose measured noise power is within the configured dB
        # threshold.  For subslot processing MATLAB intentionally leaves the
        # final DMRS position unaveraged.
        covariance = _average_noise_covariance_frequency_windows_torch(
            params=params,
            additional_position=additional_position,
            n_prb=n_prb,
            device=device,
            noise_per_prb=noise_per_prb,
            subslot=subslot,
            dtype=dtype,
            sample_counts=sample_counts,
            covariance=covariance,
        )
    covariance = _shrink_or_average_dmrs_covariance_torch(
        params=params,
        additional_position=additional_position,
        subslot=subslot,
        sample_counts=sample_counts,
        n_prb=n_prb,
        covariance=covariance,
    )
    return covariance, noise, noise_per_dmrs


def _covariance_shrink_torch(matrix, sample_count, method):
    antennas = matrix.shape[0]
    tr_r2 = torch.trace(matrix @ matrix)
    tr_r = torch.trace(matrix)
    denom = tr_r2 - tr_r**2 / antennas
    if float(torch.abs(denom).item()) == 0 or float(sample_count.item()) <= 0:
        rho = 1.0
    elif method == 0:
        count = sample_count
        rho = torch.real(
            (((count - 2) / count) * tr_r2 + tr_r**2) / ((count + 2) * denom)
        ).item()
    else:
        count = sample_count
        rho = torch.real(
            ((1 - 2 / antennas) * tr_r2 + tr_r**2)
            / ((count + 1 - 2 / antennas) * denom)
        ).item()
    rho = min(float(rho), 1.0)
    return (1 - rho) * matrix + rho * torch.real(tr_r) / antennas * torch.eye(
        antennas, dtype=matrix.dtype, device=matrix.device
    )


def _covariance_shrink_batch_torch(matrices, sample_counts, method):
    """Shrink all PRB/DMRS covariance pages without scalar synchronization."""

    antennas = int(matrices.shape[-1])
    products = matrices @ matrices
    tr_r2 = torch.diagonal(products, dim1=-2, dim2=-1).sum(dim=-1)
    tr_r = torch.diagonal(matrices, dim1=-2, dim2=-1).sum(dim=-1)
    denom = tr_r2 - tr_r**2 / antennas
    counts = sample_counts.to(dtype=torch.real(matrices).dtype)
    valid = (torch.abs(denom) != 0) & (counts > 0)
    if method == 0:
        candidate = torch.real(
            (((counts - 2) / counts) * tr_r2 + tr_r**2) / ((counts + 2) * denom)
        )
    else:
        candidate = torch.real(
            ((1 - 2 / antennas) * tr_r2 + tr_r**2)
            / ((counts + 1 - 2 / antennas) * denom)
        )
    rho = torch.where(valid, candidate, torch.ones_like(candidate))
    rho = torch.minimum(rho, torch.ones_like(rho))
    identity = torch.eye(antennas, dtype=matrices.dtype, device=matrices.device)
    return (1 - rho)[..., None, None] * matrices + rho[..., None, None] * torch.real(
        tr_r
    )[..., None, None] / antennas * identity


def _whiten_pusch_covariance_pages_exact_torch(
    covariance: torch.Tensor,
    prb_indices: torch.Tensor,
    dmrs_position: int,
    subslot_option: int,
    scale: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Whiten covariance pages in the authored exact PRB and DMRS order."""
    whitening_pages = []
    for prb_index in prb_indices.tolist():
        if subslot_option in (0, 1):
            covariance_page = covariance[:, :, prb_index, dmrs_position - 1] * scale
            covariance_page = (
                covariance_page
                - torch.diag(torch.diagonal(covariance_page))
                + torch.diag(torch.real(torch.diagonal(covariance_page))).to(dtype)
            )
            whitening_pages.append(
                torch.linalg.inv(torch.linalg.cholesky(covariance_page))
            )
        else:
            position_whiteners = []
            for position_index in range(dmrs_position):
                covariance_page = covariance[:, :, prb_index, position_index] * scale
                covariance_page = (
                    covariance_page
                    - torch.diag(torch.diagonal(covariance_page))
                    + torch.diag(torch.real(torch.diagonal(covariance_page))).to(dtype)
                )
                position_whiteners.append(
                    torch.linalg.inv(torch.linalg.cholesky(covariance_page))
                )
            whitening_pages.append(torch.stack(position_whiteners).mean(dim=0))
    whitening_pages_by_prb = torch.stack(whitening_pages)
    return whitening_pages_by_prb


def derive_equalizer_mmse_irc_torch(
    h_est, covariance, nl, n_f, position, start_prb, n_prb, subslot
):
    if subslot not in (0, 1, 2):
        raise ValueError("Undefined subslot processing option")
    device, dtype = h_est.device, h_est.dtype
    re_indices = torch.arange(
        (start_prb - 1) * 12, (start_prb + n_prb - 1) * 12, device=device
    )
    covariance_prbs = (
        torch.arange(n_prb, device=device)
        if covariance.shape[2] == n_prb
        else torch.arange(start_prb - 1, start_prb + n_prb - 1, device=device)
    )
    first_position = position - 1 if subslot in (0, 1) else 0
    selected_for_scale = covariance[:, :, covariance_prbs, first_position].permute(
        2, 0, 1
    )
    diagonal = torch.real(torch.diagonal(selected_for_scale, dim1=1, dim2=2)).reshape(
        -1
    )
    nonzero = diagonal[diagonal != 0]
    if active_fidelity_mode() == "fast":
        scale = (
            torch.ones((), dtype=active_dtype_policy().real, device=device)
            if nonzero.numel() == 0
            else torch.pow(
                torch.tensor(2.0, dtype=active_dtype_policy().real, device=device),
                -torch.round(torch.ceil(torch.log2(torch.abs(nonzero))).mean()),
            )
        )
        if subslot in (0, 1):
            pages = (
                covariance[:, :, covariance_prbs, position - 1].permute(2, 0, 1) * scale
            )
            page_diagonal = torch.diagonal(pages, dim1=-2, dim2=-1)
            pages = (
                pages
                - torch.diag_embed(page_diagonal)
                + torch.diag_embed(torch.real(page_diagonal)).to(dtype)
            )
            whitening_prb = torch.linalg.inv(torch.linalg.cholesky(pages))
        else:
            pages = (
                covariance[:, :, covariance_prbs, :position].permute(2, 3, 0, 1) * scale
            )
            page_diagonal = torch.diagonal(pages, dim1=-2, dim2=-1)
            pages = (
                pages
                - torch.diag_embed(page_diagonal)
                + torch.diag_embed(torch.real(page_diagonal)).to(dtype)
            )
            whitening_prb = torch.linalg.inv(torch.linalg.cholesky(pages)).mean(dim=1)
    else:
        scale = (
            1.0
            if nonzero.numel() == 0
            else float(
                2
                ** (
                    -round(
                        float(torch.ceil(torch.log2(torch.abs(nonzero))).mean().item())
                    )
                )
            )
        )
        whitening_prb = _whiten_pusch_covariance_pages_exact_torch(
            covariance=covariance,
            prb_indices=covariance_prbs,
            dmrs_position=position,
            subslot_option=subslot,
            scale=scale,
            dtype=dtype,
        )
    whitening_re = whitening_prb.repeat_interleave(12, dim=0)
    channel = h_est[:, :, re_indices.long()].permute(2, 0, 1)
    whitened = torch.bmm(whitening_re, channel)
    gram = torch.bmm(whitened.conj().transpose(1, 2), whitened)
    gram += (1.0 / scale) * torch.eye(nl, dtype=dtype, device=device)[None]
    measurement = torch.bmm(whitened.conj().transpose(1, 2), whitening_re)
    identity = torch.eye(nl, dtype=dtype, device=device).expand(gram.shape[0], -1, -1)
    solution = torch.linalg.solve(gram, torch.cat((identity, measurement), dim=2))
    ree_matrix = solution[:, :, :nl]
    local_weights = solution[:, :, nl:]
    local_ree = torch.diagonal(ree_matrix, dim1=1, dim2=2) / scale
    weights = torch.zeros((nl, h_est.shape[0], n_f), dtype=dtype, device=device)
    ree = torch.zeros((nl, n_f), dtype=dtype, device=device)
    weights[:, :, re_indices.long()] = local_weights.permute(1, 2, 0)
    ree[:, re_indices.long()] = local_ree.transpose(0, 1)
    correction = _bias_correction_torch(ree, dtype)
    weights = correction[:, None, :] * weights
    ree = correction * ree
    floor = torch.tensor(1e-4, dtype=active_dtype_policy().real, device=device)
    ree = torch.where(torch.abs(ree) >= floor, ree, floor.to(dtype))
    return weights, torch.real(ree) if not torch.any(torch.imag(ree) != 0) else ree


def derive_equalizer_torch(h_est, noise, nl, n_f, position, subslot):
    """Batched non-IRC MMSE equalizer matching ``derive_equalizer``."""

    del subslot
    device, dtype = h_est.device, h_est.dtype
    channel = h_est.permute(2, 0, 1)
    noise_value = torch.as_tensor(noise, device=device).reshape(-1)[position - 1]
    gram = torch.bmm(channel.conj().transpose(1, 2), channel) / noise_value
    gram += torch.eye(nl, dtype=dtype, device=device)[None]
    ree_matrix, _info = torch.linalg.inv_ex(gram, check_errors=False)
    weights = torch.bmm(ree_matrix, channel.conj().transpose(1, 2)) / noise_value
    ree = torch.diagonal(ree_matrix, dim1=1, dim2=2)
    correction = _bias_correction_torch(ree, dtype)
    weights = correction[:, :, None] * weights
    ree = correction * ree
    floor = torch.tensor(1e-4, dtype=active_dtype_policy().real, device=device)
    ree = torch.where(torch.abs(ree) >= floor, ree, floor.to(dtype))
    weights_out = weights.permute(1, 2, 0)
    ree_out = ree.transpose(0, 1)
    return weights_out, torch.real(ree_out) if not torch.any(
        torch.imag(ree_out) != 0
    ) else ree_out


def _bias_correction_torch(ree, dtype, limit=10.0):
    """Apply the MATLAB finite bias cap when ``Ree`` is exactly one."""

    denominator = 1 - ree
    zero = torch.abs(denominator) == 0
    safe_denominator = torch.where(zero, torch.ones_like(denominator), denominator)
    correction = torch.clamp(torch.abs(1 / safe_denominator), max=limit)
    correction = torch.where(zero, torch.full_like(correction, limit), correction)
    return correction.to(dtype)


def _interpolate_pusch_symbol_matrix_torch(
    dmrs_matrices: _Sequence[torch.Tensor],
    dmrs_symbols: list[int],
    data_symbol: int,
    stacked_matrices: torch.Tensor,
    algorithm: str,
) -> torch.Tensor:
    """Interpolate one PUSCH matrix with the configured endpoint averaging rule."""
    if data_symbol <= dmrs_symbols[0]:
        (lower_dmrs_index, upper_dmrs_index) = (0, 1)
    elif data_symbol >= dmrs_symbols[-1]:
        (lower_dmrs_index, upper_dmrs_index) = (
            len(dmrs_symbols) - 2,
            len(dmrs_symbols) - 1,
        )
    else:
        upper_dmrs_index = next(
            (
                dmrs_position
                for (dmrs_position, dmrs_symbol) in enumerate(dmrs_symbols)
                if dmrs_symbol > data_symbol
            )
        )
        lower_dmrs_index = upper_dmrs_index - 1
    symbol_spacing = dmrs_symbols[upper_dmrs_index] - dmrs_symbols[lower_dmrs_index]
    interpolated_matrix = (
        dmrs_symbols[upper_dmrs_index] - data_symbol
    ) / symbol_spacing * dmrs_matrices[lower_dmrs_index] + (
        data_symbol - dmrs_symbols[lower_dmrs_index]
    ) / symbol_spacing * dmrs_matrices[upper_dmrs_index]
    if algorithm == "avg_linInterp_avg" and (
        data_symbol <= dmrs_symbols[0] or data_symbol >= dmrs_symbols[-1]
    ):
        interpolated_matrix = stacked_matrices.mean(dim=0)
    return interpolated_matrix


def interpolate_torch(values, data_symbols, dmrs_symbols, cdm_groups, sim_ctrl):
    symbols = [int(value) for value in np.asarray(dmrs_symbols).reshape(-1)]
    if len(symbols) > 1 and symbols[1] - symbols[0] == 1:
        symbols = symbols[::2]
    data = [int(value) for value in np.asarray(data_symbols).reshape(-1)]
    if cdm_groups == 1:
        data = list(range(min(data[0], symbols[0]), max(data[-1], symbols[-1]) + 1))
    algorithm = getattr(getattr(sim_ctrl, "alg", None), "tdi1_alg", "linInterp")
    stack = torch.stack(values)
    if algorithm == "avg":
        average = stack.mean(dim=0)
        return [average for _ in data]
    output = []
    for symbol in data:
        if algorithm == "nearest":
            index = min(
                range(len(symbols)), key=lambda item: abs(symbols[item] - symbol)
            )
            output.append(values[index])
            continue
        interpolated = _interpolate_pusch_symbol_matrix_torch(
            dmrs_matrices=values,
            dmrs_symbols=symbols,
            data_symbol=symbol,
            stacked_matrices=stack,
            algorithm=algorithm,
        )
        output.append(interpolated)
    return output


def apply_equalizer_tdi_torch(
    Y,
    W,
    data_symbols,
    dmrs_symbols,
    nl,
    n_f,
    cfo_symbols,
    to_est,
    enable_cfo,
    enable_to,
    tdi_mode,
    cdm_groups,
):
    data = [int(value) for value in np.asarray(data_symbols).reshape(-1)]
    dmrs = [int(value) for value in np.asarray(dmrs_symbols).reshape(-1)]
    if cdm_groups == 1:
        data = list(range(min(data[0], dmrs[0]), max(data[-1], dmrs[-1]) + 1))
    weights = (
        torch.stack(W)
        if isinstance(W, list)
        else W.unsqueeze(0).expand(len(data), -1, -1, -1)
    )
    weights = weights.permute(0, 3, 1, 2)
    received = Y[:, torch.as_tensor(data, device=Y.device) - 1, :].permute(1, 0, 2)
    received = received.to(dtype=weights.dtype)
    estimate = torch.einsum("tfla,tfa->tfl", weights, received)
    if enable_cfo:
        cfo = torch.as_tensor(
            cfo_symbols, dtype=active_dtype_policy().real, device=Y.device
        )
        for position, symbol in enumerate(data):
            rotation = torch.exp(
                -1j * 2 * math.pi * cfo[symbol - 1] * (symbol - dmrs[0])
            )
            estimate[position] *= rotation[None, :]
    if enable_to:
        timing = torch.as_tensor(
            to_est, dtype=active_dtype_policy().real, device=Y.device
        )[0]
        frequency = torch.arange(
            -n_f / 2 + 1, n_f / 2 + 1, dtype=active_dtype_policy().real, device=Y.device
        )
        estimate *= torch.exp(
            -1j * 2 * math.pi * timing[:, None] * frequency[None, :]
        ).transpose(0, 1)[None]
    return estimate.permute(1, 0, 2)


def _estimate_dmrs_cfo_offsets_torch(
    channel_estimates: _Sequence[torch.Tensor],
    parameters: Any,
    additional_dmrs_positions: int,
    dmrs_symbol_indices: _Sequence[Any],
    resource_indices: torch.Tensor,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Estimate DMRS carrier-frequency offsets using the configured subslot average."""
    dmrs_correlations = torch.stack(
        [
            torch.sum(
                channel_estimates[dmrs_position + 1][:, :, resource_indices]
                * torch.conj(channel_estimates[dmrs_position][:, :, resource_indices]),
                dim=(0, 2),
            )
            for dmrs_position in range(int(additional_dmrs_positions))
        ]
    )
    dmrs_first_symbols = [
        int(np.asarray(indices).reshape(-1)[0]) for indices in dmrs_symbol_indices
    ]
    dmrs_symbol_distances = torch.as_tensor(
        [
            dmrs_first_symbols[index + 1] - dmrs_first_symbols[index]
            for index in range(int(additional_dmrs_positions))
        ],
        dtype=real_dtype,
        device=device,
    )
    raw_cfo_offsets = torch.angle(dmrs_correlations) / (
        2 * math.pi * dmrs_symbol_distances[:, None]
    )
    if int(getattr(parameters, "subslot_proc_option", 0)) == 0 or not int(
        getattr(parameters, "enable_instant_equ_coef_cfo_corr", 1)
    ):
        cfo_offsets = raw_cfo_offsets.mean(dim=0, keepdim=True).repeat(
            int(additional_dmrs_positions), 1
        )
    else:
        cfo_offsets = (
            torch.cumsum(raw_cfo_offsets, dim=0)
            / torch.arange(
                1, int(additional_dmrs_positions) + 1, dtype=real_dtype, device=device
            )[:, None]
        )
    return cfo_offsets


def _estimate_dmrs_timing_offsets_torch(
    channel_estimates: _Sequence[torch.Tensor],
    parameters: Any,
    additional_dmrs_positions: int,
    first_resource_element: int,
    prb_count: int,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Estimate timing offsets from adjacent REs within each DMRS PRB."""
    adjacent_re_indices = (
        torch.arange(
            first_resource_element,
            first_resource_element + int(prb_count) * 12,
            device=device,
        )
        .reshape(int(prb_count), 12)[:, :11]
        .reshape(-1)
    )
    dmrs_timing_rows = []
    for dmrs_position in range(int(additional_dmrs_positions) + 1):
        adjacent_correlations = channel_estimates[dmrs_position][
            :, :, adjacent_re_indices + 1
        ] * torch.conj(channel_estimates[dmrs_position][:, :, adjacent_re_indices])
        dmrs_timing_rows.append(
            -torch.angle(adjacent_correlations.sum(dim=(0, 2))) / (2 * math.pi)
        )
    dmrs_timing_offsets = torch.stack(dmrs_timing_rows)
    if int(getattr(parameters, "subslot_proc_option", 0)) == 0:
        dmrs_timing_offsets = dmrs_timing_offsets.mean(dim=0, keepdim=True).repeat(
            int(additional_dmrs_positions) + 1, 1
        )
    else:
        dmrs_timing_offsets = (
            torch.cumsum(dmrs_timing_offsets, dim=0)
            / torch.arange(
                1, int(additional_dmrs_positions) + 2, dtype=real_dtype, device=device
            )[:, None]
        )
    timing_offsets = dmrs_timing_offsets
    return timing_offsets


def estimate_cfo_to_torch(
    h_est,
    params,
    additional_position,
    nl,
    n_prb,
    start_prb,
    dmrs_idx,
    ue_layer_slices,
    ue_params,
    noise_var=None,
):
    """Torch CFO/TO estimator, including the weighted feedback branch."""
    device = h_est[0].device
    real_dtype = active_dtype_policy().real
    layers = int(nl)
    positions = max(int(additional_position), 1)
    cfo = torch.zeros((positions, layers), dtype=real_dtype, device=device)
    timing = torch.zeros((1, layers), dtype=real_dtype, device=device)
    first_re = (int(start_prb) - 1) * 12
    re_indices = torch.arange(first_re, first_re + int(n_prb) * 12, device=device)
    if int(getattr(params, "enableCfoEstimation", 0)) and int(additional_position) > 0:
        cfo = _estimate_dmrs_cfo_offsets_torch(
            channel_estimates=h_est,
            parameters=params,
            additional_dmrs_positions=additional_position,
            dmrs_symbol_indices=dmrs_idx,
            resource_indices=re_indices,
            real_dtype=real_dtype,
            device=device,
        )
    if int(getattr(params, "enableToEstimation", 0)):
        # Do not correlate across PRB boundaries, matching the MATLAB loop.
        # The layout is structural, so avoid graph-unsupported boolean
        # compaction and select eleven pairs from every fixed twelve-RE PRB.
        timing = _estimate_dmrs_timing_offsets_torch(
            channel_estimates=h_est,
            parameters=params,
            additional_dmrs_positions=additional_position,
            first_resource_element=first_re,
            prb_count=n_prb,
            real_dtype=real_dtype,
            device=device,
        )
    for layer_slice in ue_layer_slices:
        cfo[:, layer_slice] = cfo[:, layer_slice].mean(dim=1, keepdim=True)
        timing[:, layer_slice] = timing[:, layer_slice].mean(dim=1, keepdim=True)

    buffers = torch.as_tensor(
        [complex(getattr(one, "foCompensationBuffer", 1.0)) for one in ue_params],
        dtype=h_est[0].dtype,
        device=device,
    )
    if (
        int(getattr(params, "enableWeightedAverageCfo", 0))
        and int(getattr(params, "enableCfoEstimation", 0))
        and int(additional_position) > 0
    ):
        noise_db = (
            10
            * torch.log10(
                torch.clamp(
                    torch.as_tensor(noise_var, device=device).real.mean(), min=1e-20
                )
            )
            + 0.5
        )
        rsrp_columns = []
        for layer_slice in ue_layer_slices:
            rsrp = torch.stack(
                [
                    torch.sum(
                        torch.abs(channel[:, layer_slice, :][:, :, re_indices]) ** 2
                    )
                    / (int(n_prb) * 12 * channel.shape[0])
                    for channel in h_est
                ]
            )
            if int(getattr(params, "subslot_proc_option", 0)) == 0:
                rsrp = rsrp.mean().repeat(rsrp.numel())
            else:
                rsrp = torch.cumsum(rsrp, dim=0) / torch.arange(
                    1, rsrp.numel() + 1, dtype=real_dtype, device=device
                )
            rsrp_columns.append(rsrp)
        # Preserve MATLAB's two-dimensional linear indexing in this branch:
        # sinrdB(idxUe), rather than sinrdB(1, idxUe).
        sinr_linear = (
            10 * torch.log10(torch.clamp(torch.stack(rsrp_columns, dim=1), min=1e-20))
            - noise_db
        ).T.reshape(-1)
        for ue_index, (layer_slice, one) in enumerate(
            zip(ue_layer_slices, ue_params, strict=True)
        ):
            sinr_db = sinr_linear[ue_index]
            forget = float(getattr(one, "foForgetCoeff", 0.0))
            buffers[ue_index] = forget * buffers[ue_index] + (1 - forget) * int(
                n_prb
            ) * torch.pow(
                torch.tensor(10.0, dtype=real_dtype, device=device), sinr_db / 10
            ) * torch.exp(1j * 2 * math.pi * cfo[0, layer_slice.start])
            cfo[:, layer_slice] = torch.angle(buffers[ue_index]) / (2 * math.pi)
    cfo_hz = cfo * (float(params.delta_f) / 15e3) / 71.35e-6
    timing_us = timing / float(params.delta_f) * 1e6
    dmrs0 = int(np.asarray(params.symIdx_dmrs).reshape(-1)[0])
    symbol_offsets = torch.arange(1, 15, dtype=real_dtype, device=device) - dmrs0
    rotation = torch.exp(
        -1j * 2 * math.pi * cfo[:, :, None] * symbol_offsets[None, None, :]
    ).permute(2, 0, 1)
    complex_dtype = active_dtype_policy().complex
    return (
        cfo_hz.to(real_dtype),
        cfo.to(real_dtype),
        rotation.to(complex_dtype),
        timing.to(real_dtype),
        timing_us.to(real_dtype),
        buffers.to(complex_dtype),
    )


__all__ = [
    "apply_equalizer_tdi_torch",
    "derive_equalizer_mmse_irc_torch",
    "derive_equalizer_torch",
    "estimate_noise_covariance_torch",
    "estimate_cfo_to_torch",
    "interpolate_torch",
    "pusch_chest_torch",
    "pusch_ls_mmse_torch",
]
