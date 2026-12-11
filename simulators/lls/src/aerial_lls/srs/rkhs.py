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

"""Native SRS selector-1 RKHS receiver for canonical physical panels.

The frequency/antenna projections and matching pursuit follow
``nr_matlab/srs/detSrs_alt.m:srsRkhsKernel``.  The input has already crossed
the DU fronthaul projection and has axes (subcarrier, SRS symbol, antenna).
The authored 64-port path retains horizontal/vertical/polarization port order;
other panels use canonical vertical/horizontal/polarization order.
"""

from __future__ import annotations

__all__ = ["RkhsSrsScratch", "estimate_rkhs_srs"]

import math
from dataclasses import dataclass

import numpy as np
import torch

from aerial_lls.common.antenna_arrays import BS_PANEL_PORTS
from aerial_lls.runtime.channel_graph_cache import prepared_channel_value
from aerial_lls.srs.receiver_tables import derive_srs_rkhs_array_tables

_MAX_RKHS_BOXES = 620
_TABLE_OWNER = object()


@dataclass(frozen=True, slots=True)
class RkhsSrsScratch:
    """Reusable buffers owned by one prepared, sequential eager SRS plan.

    Attributes:
        rx: Complex64 accumulator for received SRS samples.
        rx_cast: Accumulator cast to the received grid's complex dtype.
        impulse: Delay-domain channel coefficients cleared for each block.
        reconstructed: Buffer for the reconstructed frequency-domain channel.
    """

    rx: torch.Tensor
    rx_cast: torch.Tensor
    impulse: torch.Tensor
    reconstructed: torch.Tensor


def _table(values: np.ndarray, received: torch.Tensor) -> torch.Tensor:
    return _device_table(values, received.dtype, received.device)


def _device_table(
    values: np.ndarray,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    source = np.asarray(values)
    if device.type != "cuda":
        return torch.as_tensor(source, dtype=dtype, device=device)
    key = (
        "srs-rkhs-table",
        source.__array_interface__["data"][0],
        source.shape,
        source.strides,
        source.dtype.str,
        dtype,
        device,
    )
    return prepared_channel_value(
        _TABLE_OWNER,
        key,
        lambda: torch.as_tensor(source, dtype=dtype, device=device),
    )


def _project_antennas(
    values: torch.Tensor,
    vertical: torch.Tensor,
    horizontal: torch.Tensor,
) -> torch.Tensor:
    """Project physical vertical/horizontal axes onto spatial RKHS bases."""

    vertical_projection = (
        torch.fft.ifft(
            values[..., :, :, :, None] * vertical.conj()[None, :, None, None, :],
            dim=-4,
        )
        * vertical.shape[0]
    )
    horizontal_projection = (
        torch.fft.ifft(
            vertical_projection[..., None] * horizontal[None, None, :, None, None, :],
            dim=-4,
        )
        * horizontal.shape[0]
    )
    # delay, vertical interval, horizontal interval, frequency/vertical/horizontal eigen
    return horizontal_projection


def _subtract_box(
    projections: torch.Tensor,
    correction: torch.Tensor,
    coordinates: torch.Tensor,
    chosen: torch.Tensor,
    correlations: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    prepared: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    transformed = correction.expand(projections.shape[0], -1, -1, -1)
    for axis, source in enumerate(correlations):
        if prepared is None:
            difference = coordinates[:, axis] - chosen[axis]
            matrix = source[:, :, difference.abs()]
            matrix = torch.where((difference < 0)[None, None, :], matrix.conj(), matrix)
            matrix = matrix.permute(2, 0, 1)
        else:
            matrix = prepared[axis].index_select(0, chosen[axis].reshape(1)).squeeze(0)
        if axis == 0:
            transformed = torch.einsum("nij,njkl->nikl", matrix, transformed)
        elif axis == 1:
            transformed = torch.einsum("nij,nkjl->nkil", matrix, transformed)
        else:
            transformed = torch.einsum("nij,nklj->nkli", matrix, transformed)
    return projections - transformed


def _prepare_subtraction_matrices(
    coordinates: torch.Tensor,
    coefficient_shape: tuple[int, ...],
    correlations: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute selected-box correlations for each possible chosen axis."""

    matrices = []
    for axis, source in enumerate(correlations):
        chosen = torch.arange(coefficient_shape[axis], device=coordinates.device)
        difference = coordinates[:, axis][None, :] - chosen[:, None]
        matrix = source[:, :, difference.abs()]
        matrix = torch.where((difference < 0)[None, None, :, :], matrix.conj(), matrix)
        matrices.append(matrix.permute(2, 3, 0, 1).contiguous())
    return tuple(matrices)


def _capture_safe_impulse(
    coefficients: torch.Tensor,
    energy: torch.Tensor,
    noise_power: torch.Tensor,
    noise_floor: torch.Tensor,
    eigenvalue_product: torch.Tensor,
    correlations: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Run the same pursuit with fixed shapes and device-side decisions.

    CUDA graph capture cannot represent ``nonzero``'s variable-sized result or
    the host decisions in the eager pursuit.  Preserve MATLAB's scan order by
    sorting fixed-size candidate positions, then mask the unused tail.  The
    loop always has the authored maximum length; once the pursuit stops, its
    remaining iterations add zero and leave the reconstruction unchanged.
    """

    device = coefficients.device
    threshold = 6 * noise_floor
    settled = torch.zeros((), dtype=torch.bool, device=device)
    for attempt in range(20):
        candidates = (energy - noise_power[None]).permute(0, 2, 1) > threshold
        count = candidates.sum()
        change = ~settled & (attempt < 19)
        increase = change & (count > 588)
        decrease = change & (count == 0)
        threshold = torch.where(
            increase,
            threshold * 2,
            torch.where(decrease, threshold / 2, threshold),
        )
        settled = settled | ~(increase | decrease)

    candidates = (energy - noise_power[None]).permute(0, 2, 1) > threshold
    count = candidates.sum()
    torch._assert_async(
        count <= _MAX_RKHS_BOXES,
        "SRS RKHS selected more than 620 projection boxes",
    )
    positions = torch.arange(candidates.numel(), device=device)
    capacity = min(_MAX_RKHS_BOXES, candidates.numel())
    ordered = torch.argsort(
        torch.where(candidates.reshape(-1), positions, positions + positions.numel())
    )[:capacity]
    valid = torch.arange(capacity, device=device) < count
    # Keep padding within the real candidate coordinates. Frozen 64-port tables
    # cover only authored lags; derived spatial tables cover all size lags, so
    # every signed coordinate difference fits their 0..size-1 absolute indices.
    ordered = torch.where(valid, ordered, ordered[0])
    delay = ordered // (energy.shape[1] * energy.shape[2])
    horizontal = (ordered // energy.shape[1]) % energy.shape[2]
    vertical = ordered % energy.shape[1]
    selected = torch.stack((delay, vertical, horizontal), dim=1)
    projections = coefficients[delay, vertical, horizontal].clone()
    selected_noise = noise_power[vertical, horizontal]
    prepared = _prepare_subtraction_matrices(selected, coefficients.shape, correlations)
    used = ~valid
    active = count > 0
    impulse_shape = (*coefficients.shape[3:], *coefficients.shape[1:3], 1024)
    impulse = torch.zeros(impulse_shape, dtype=coefficients.dtype, device=device)
    eigen_count = math.prod(coefficients.shape[3:])
    flattened_impulse = impulse.view(eigen_count, -1)
    normalizer = eigenvalue_product.sum()
    tiny = torch.finfo(noise_floor.dtype).tiny

    for iteration in range(capacity):
        psd = (projections.abs() ** 2 * eigenvalue_product).sum(
            dim=(-1, -2, -3)
        ) / normalizer
        psd = torch.where(used, torch.zeros_like(psd), psd - selected_noise)
        index = torch.argmax(psd)
        selected_index = index.reshape(1)
        peak = torch.index_select(psd, 0, selected_index).squeeze(0)
        accepted = (
            active
            & (iteration < count)
            & ((iteration == 0) | (peak >= 3 * noise_floor))
        )
        active = accepted
        used = used | (torch.nn.functional.one_hot(index, capacity).bool() & accepted)
        coordinate = torch.index_select(selected, 0, selected_index).squeeze(0)
        local_noise = torch.index_select(selected_noise, 0, selected_index).squeeze(0)
        chosen_projection = torch.index_select(
            projections,
            0,
            selected_index,
        ).squeeze(0)
        power = torch.where(
            accepted,
            (peak - local_noise)
            / (coefficients.shape[1] * coefficients.shape[2] * 816),
            torch.zeros_like(peak),
        )
        gain = (
            power
            * eigenvalue_product
            / (power * eigenvalue_product + local_noise).clamp_min(tiny)
        )
        correction = torch.where(
            accepted,
            gain * chosen_projection,
            torch.zeros_like(chosen_projection),
        )
        flat_coordinate = (
            coordinate[1] * (coefficients.shape[2] * 1024)
            + coordinate[2] * 1024
            + coordinate[0]
        )
        flattened_impulse.index_add_(
            1,
            flat_coordinate.reshape(1),
            correction.reshape(eigen_count, 1),
        )
        projections = _subtract_box(
            projections,
            correction,
            selected,
            coordinate,
            correlations,
            prepared,
        )
    return impulse


def _accumulate_rkhs_repetitions(
    received_grid: torch.Tensor,
    descriptor: object,
    table: object,
    received: torch.Tensor,
    subcarrier: torch.Tensor,
    frequency_index: torch.Tensor,
    cover: torch.Tensor,
    repetitions: tuple[int, ...],
    symbol: int,
    polarization: int,
    eager_scratch: RkhsSrsScratch | None,
    dtype: torch.dtype,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Preserve one bounded stage of the existing calculation."""
    rx = (
        eager_scratch.rx.zero_()
        if eager_scratch is not None
        else torch.zeros(
            (816, received_grid.shape[-2], received_grid.shape[-1]),
            dtype=torch.complex64,
            device=device,
        )
    )
    for repetition in repetitions:
        relative = repetition - symbol
        if descriptor.lowPaprTableIdx in (0, 1):
            low_papr = (
                table.srsLowPaprTable0
                if descriptor.lowPaprTableIdx == 0
                else table.srsLowPaprTable1
            )
            phase = (
                math.pi
                * _table(
                    np.asarray(low_papr)[int(descriptor.u[relative]), :816], received
                ).real
                / 4
            )
            phase = phase + descriptor.alphaCommon * subcarrier
            reference = torch.exp(-1j * phase)
        else:
            prime = int(descriptor.lowPaprPrime)
            modulus = subcarrier % prime
            # Reduce the exact root numerator before converting to float32.
            # A large hopping root otherwise rounds the phase before exp.
            numerator = torch.remainder(
                int(descriptor.q[relative]) * modulus * (modulus + 1), 2 * prime
            )
            phase = -math.pi * numerator.to(real_dtype) / prime
            reference = torch.exp(-1j * (phase + descriptor.alphaCommon * subcarrier))
        rx += (
            received_grid[frequency_index, repetition, polarization]
            * (reference * cover)[:, None, None]
        ).to(torch.complex64)
    if eager_scratch is not None:
        eager_scratch.rx_cast.copy_(rx)
        rx = eager_scratch.rx_cast.div_(len(repetitions))
    else:
        rx = rx.to(dtype) / len(repetitions)
    return rx


def _estimate_eager_rkhs_impulse(
    coefficients: torch.Tensor,
    energy: torch.Tensor,
    noise_power: torch.Tensor,
    noise_floor: torch.Tensor,
    eigenvalue_product: torch.Tensor,
    correlations: tuple[torch.Tensor, ...],
    eager_scratch: RkhsSrsScratch | None,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Preserve one bounded stage of the existing calculation."""
    impulse = (
        eager_scratch.impulse.zero_()
        if eager_scratch is not None
        else torch.zeros(
            (*coefficients.shape[3:], *coefficients.shape[1:3], 1024),
            dtype=dtype,
            device=device,
        )
    )
    threshold = 6 * noise_floor
    selected = torch.empty((0, 3), dtype=torch.long, device=device)
    for attempt in range(20):
        # MATLAB scans frequency, then horizontal interval, then vertical interval.
        order = ((energy - noise_power[None]).permute(0, 2, 1) > threshold).nonzero()
        selected = order[:, (0, 2, 1)]
        if selected.shape[0] > 588 and attempt < 19:
            threshold *= 2
        elif selected.shape[0] == 0 and attempt < 19:
            threshold /= 2
        else:
            break
    if selected.shape[0] > _MAX_RKHS_BOXES:
        raise RuntimeError("SRS RKHS selected more than 620 projection boxes")

    if selected.numel():
        projections = coefficients[
            selected[:, 0], selected[:, 1], selected[:, 2]
        ].clone()
        selected_noise = noise_power[selected[:, 1], selected[:, 2]]
        used = torch.zeros(selected.shape[0], dtype=torch.bool, device=device)
        for iteration in range(selected.shape[0]):
            psd = (projections.abs() ** 2 * eigenvalue_product).sum(
                dim=(-1, -2, -3)
            ) / eigenvalue_product.sum()
            psd = torch.where(used, torch.zeros_like(psd), psd - selected_noise)
            index = int(torch.argmax(psd).item())
            if iteration > 0 and bool((psd[index] < 3 * noise_floor).item()):
                break
            used[index] = True
            coordinate = selected[index]
            local_noise = selected_noise[index]
            power = (psd[index] - local_noise) / (
                coefficients.shape[1] * coefficients.shape[2] * 816
            )
            gain = (
                power * eigenvalue_product / (power * eigenvalue_product + local_noise)
            )
            correction = gain * projections[index]
            delay, vertical_index, horizontal_index = (
                int(value) for value in coordinate
            )
            impulse[:, :, :, vertical_index, horizontal_index, delay] = correction
            projections = _subtract_box(
                projections,
                correction,
                selected,
                coordinate,
                (correlations[2], correlations[0], correlations[1]),
            )
    return impulse


def estimate_rkhs_srs(
    received: torch.Tensor,
    descriptor: object,
    block: object,
    database: object,
    table: object,
    *,
    scratch: RkhsSrsScratch | None = None,
) -> None:
    """Estimate one SRS port and polarization into cuPHY receiver state.

    Args:
        received: Complex received grid with subcarrier, symbol, and antenna axes (canonical 4 through 256 ports).
        descriptor: SRS descriptor for the current UE.
        block: Port/polarization block selected for estimation.
        database: Mutable cuPHY receiver state updated in place.
        table: SRS reference sequences and RKHS eigen/correlation tables.
        scratch: Optional reusable buffers for sequential eager execution.
            Graph capture uses independent storage instead.

    Returns:
        None. Channel estimates and energy accumulators are written to
        ``database``.

    Raises:
        ValueError: If the grid or authored SRS configuration is unsupported.
        RuntimeError: If more than 620 RKHS projection boxes are selected.

    Examples:
        Estimate a prepared SRS block into its receiver state::

            estimate_rkhs_srs(received, descriptor, block, database, table)
    """

    if received.ndim != 3 or received.shape[-1] not in BS_PANEL_PORTS:
        raise ValueError("SRS RKHS requires a canonical 4..256-port received grid")
    if descriptor.nPrbsPerHop != 272 or descriptor.combSize != 4:
        raise ValueError(
            "SRS RKHS currently supports the authored 272-PRB/comb-4 cases"
        )
    device = received.device
    dtype = received.dtype
    real_dtype = received.real.dtype
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    eager_scratch = None if capturing else scratch
    eig = (
        table.srs_rkhs_tables
        if received.shape[-1] == 64
        else derive_srs_rkhs_array_tables(received.shape[-1])
    )
    n_vertical, n_horizontal = (value.shape[0] for value in eig.eigenVecTable[:2])
    vertical, horizontal, frequency = tuple(
        _table(value, received) for value in eig.eigenVecTable
    )
    eigenvalues = tuple(
        _device_table(value, real_dtype, device) for value in eig.eigValTable
    )
    correlations = tuple(_table(value, received) for value in eig.corrTable)
    # The authored table order is vertical, horizontal, frequency; the
    # projection tensor order below is frequency, vertical, horizontal.
    eigenvalue_product = torch.einsum(
        "f,v,h->fvh", eigenvalues[2], eigenvalues[0], eigenvalues[1]
    )
    spatial_eigenvalues = torch.einsum("v,h->vh", eigenvalues[0], eigenvalues[1])

    spatial_axes = (1, 0) if received.shape[-1] == 64 else (0, 1)
    dimensions = (n_vertical, n_horizontal)
    polarization = int(block.polIdx)
    port = int(block.portIdx)
    comb = int(block.combIdx)
    symbol = int(descriptor.repSymIdxs[0, 0])
    repetitions = tuple(
        int(value)
        for value in descriptor.repSymIdxs[: int(descriptor.nRepPerHop[0]), 0]
    )
    if int(descriptor.nUniqueHops) != 1:
        raise ValueError("SRS RKHS currently supports only one frequency hop")
    hop_start_prb = int(descriptor.hopStartPrbs[0])
    if (
        hop_start_prb < 0
        or 12 * (hop_start_prb + descriptor.nPrbsPerHop) > received.shape[0]
    ):
        raise ValueError("SRS RKHS hop extends beyond the received grid")
    subcarrier = torch.arange(816, dtype=torch.long, device=device)
    frequency_index = (
        12 * hop_start_prb + subcarrier * 4 + int(descriptor.combOffsets[comb])
    )
    focc = _table(table.srsFocc_comb4, received)
    cyclic_shift = int(descriptor.portToFoccMap[port, comb])
    cover = focc[subcarrier % 12, cyclic_shift].conj()
    received_grid = received.reshape(
        *received.shape[:2], *(dimensions[axis] for axis in spatial_axes), 2
    )
    received_grid = received_grid.permute(0, 1, 4, *(axis + 2 for axis in spatial_axes))
    # MATLAB combines double-precision cover codes with a single-precision
    # received grid. Each product/addition rounds to complex single before
    # assignment back into the double-precision rxSrs workspace.
    rx = _accumulate_rkhs_repetitions(
        received_grid,
        descriptor,
        table,
        received,
        subcarrier,
        frequency_index,
        cover,
        repetitions,
        symbol,
        polarization,
        eager_scratch,
        dtype,
        real_dtype,
        device,
    )

    # Delay-domain projection and the Hamming-windowed out-of-CP noise floor.
    window = torch.hamming_window(816, periodic=False, dtype=real_dtype, device=device)
    window /= torch.linalg.vector_norm(window)
    projected = (
        torch.fft.ifft(
            rx[..., None] * frequency.conj()[:, None, None, :], n=1024, dim=0
        )[:230]
        * 1024
    )
    noise_projection = (
        torch.fft.ifft(rx * window[:, None, None], n=1024, dim=0)[200:240] * 1024
    )
    noise_coefficients = _project_antennas(
        noise_projection[..., None], vertical, horizontal
    )
    noise_power = (
        (
            noise_coefficients.abs() ** 2 * spatial_eigenvalues[None, None, None, None]
        ).sum(dim=(-1, -2))
        / spatial_eigenvalues.sum()
    ).mean(dim=0)[..., 0]
    noise_floor = noise_power.mean()
    coefficients = _project_antennas(projected, vertical, horizontal)
    # shape: delay, vertical interval, horizontal interval, frequency/vertical/horizontal eigen
    energy = (coefficients.abs() ** 2 * eigenvalue_product).sum(
        dim=(-1, -2, -3)
    ) / eigenvalue_product.sum()
    if capturing:
        impulse = _capture_safe_impulse(
            coefficients,
            energy,
            noise_power,
            noise_floor,
            eigenvalue_product,
            (correlations[2], correlations[0], correlations[1]),
        )
    else:
        impulse = _estimate_eager_rkhs_impulse(
            coefficients,
            energy,
            noise_power,
            noise_floor,
            eigenvalue_product,
            correlations,
            eager_scratch,
            dtype,
            device,
        )
    if eager_scratch is not None:
        reconstructed = torch.fft.fftn(
            impulse,
            dim=(3, 4, 5),
            out=eager_scratch.reconstructed,
        )[..., :816]
    else:
        reconstructed = torch.fft.fftn(impulse, dim=(3, 4, 5))[..., :816]
    estimate = torch.einsum(
        "fe,va,hb,eabvhf->vhf", frequency, vertical, horizontal, reconstructed
    )
    prg = int(descriptor.prgSize)
    group_count = 272 // prg
    offset = round((prg * 6 - int(descriptor.combOffsets[comb])) / 4)
    indices = torch.arange(group_count, device=device) * (prg * 3) + offset
    output = (
        estimate[:, :, indices]
        .permute(2, *spatial_axes)
        .reshape(group_count, n_vertical * n_horizontal)
    )
    antenna_indices = (
        2 * torch.arange(n_vertical * n_horizontal, device=device) + polarization
    )
    port_index = int(descriptor.portToUeAntMap[port, comb])
    buffer_offset = hop_start_prb // prg - int(descriptor.chEstBuffStartPrbGrp)
    _store_rkhs_prg_mean(
        database,
        estimate,
        group_count,
        prg,
        antenna_indices,
        port_index,
        buffer_offset,
        spatial_axes=spatial_axes,
    )
    database.Hest[
        buffer_offset : buffer_offset + group_count, antenna_indices, port_index
    ] = output
    database.widebandNoiseEnergy += noise_floor
    database.widebandSignalEnergy += output.abs().square().mean()


def _store_rkhs_prg_mean(
    database,
    estimate: torch.Tensor,
    group_count: int,
    prg: int,
    antenna_indices: torch.Tensor,
    port_index: int,
    buffer_offset: int = 0,
    *,
    spatial_axes: tuple[int, int],
) -> None:
    """Average reconstructed sounded tones before the center-tone selection."""
    if hasattr(database, "HestPhysical"):
        physical = (
            estimate.reshape(*estimate.shape[:2], group_count, prg * 3)
            .mean(dim=-1)
            .permute(2, *spatial_axes)
            .reshape(group_count, -1)
        )
        database.HestPhysical[
            buffer_offset : buffer_offset + group_count, antenna_indices, port_index
        ] = physical
