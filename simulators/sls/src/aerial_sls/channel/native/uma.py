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

"""Native TR 38.901 UMa channel model.

``gen_drop`` covers Steps 2-9; ``gen_slot`` advances Steps 10-12.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import torch

from ...memory import (
    MEMORY_SAFETY_FACTOR,
    channel_chunk_size,
    check_host_allocation,
    estimate_run_memory,
    per_ue_channel_bytes,
)
from ..model import ChannelDrop, ChannelModel, _compute_attach_fields
from .cir import generate_cirs_ue_accel
from .generation import _C_LIGHT, BatchedLinkState, build_batched_link_state, gen_slot_batched
from .lsp import calculate_lsps_uma, draw_ue_orientations
from .pathloss import PropCondition, calculate_pathloss_shadowing_uma

if TYPE_CHECKING:
    from ...geometry.ue import UePlacement
    from ...sim_params import SimParams

__all__ = ["AttachPrep", "NativeUMaModel"]


@dataclass
class AttachPrep:
    """Per-(cell, UE) geometry and angle inputs to the CIR generator.

    Every field except ``lsp_normals`` and ``ue_orientation`` is
    ``(numCells, numUEs)`` with cell index ``cell = cellInSite*numSites + site``
    in sector-major order. ``lsp_normals`` is ``(numCells, numUEs, 7)``: each site's spatially
    correlated LSP normals, ordered ``[SF, K, DS, ASD, ASA, ZSD, ZSA]`` and tiled
    to its sectors. ``ue_orientation`` is ``(numUEs, 3)``
    ``[bearing, downtilt, slant]`` in radians, shared by all of a UE's links.
    ``aod_los`` is relative to the cell's boresight, for the BS pattern;
    ``aoa_los`` is in global coordinates, like the UE orientation.
    ``delay_offset`` is each link's absolute delay in seconds: ``d3D / c`` plus
    the clause 7.6.9 excess delay of NLOS links.
    """

    aod_los: torch.Tensor
    zod_los: torch.Tensor
    aoa_los: torch.Tensor
    zoa_los: torch.Tensor
    dist2d: torch.Tensor
    dist3d: torch.Tensor
    d2d_in: torch.Tensor
    d2d_out: torch.Tensor
    ue_heights: torch.Tensor
    indoor_flag: torch.Tensor
    has_los: torch.Tensor
    azimuth_rate: torch.Tensor
    seeds: torch.Tensor
    ssp_seeds: torch.Tensor
    lsp_normals: torch.Tensor
    ue_orientation: torch.Tensor
    delay_offset: torch.Tensor


def _wrap_to_180(deg: torch.Tensor) -> torch.Tensor:
    """``wrap_to_180``: map degrees into (-180, 180]."""
    return torch.remainder(deg + 180.0, 360.0) - 180.0


def _build_prep(
    p: SimParams,
    prop: PropCondition,
    is_ue_outdoor: torch.Tensor,
    dist2d: torch.Tensor,
    ue_position_zaxis: torch.Tensor,
    d2d_in: torch.Tensor,
    ue_orientation: torch.Tensor,
) -> AttachPrep:
    """Compute the per-(cell, UE) CIR-generation inputs (the ``repmat`` block)."""
    assert prop.lsp_params is not None
    ncs = p.num_cells_site
    site_height = p.site_height

    dist3d = torch.abs(dist2d + 1j * (site_height - ue_position_zaxis))

    dist2d_c = dist2d.repeat(ncs, 1)
    dist3d_c = dist3d.repeat(ncs, 1)
    d2d_in_c = d2d_in.repeat(ncs, 1)
    d2d_out_c = dist2d_c - d2d_in_c
    h_ues_c = ue_position_zaxis.repeat(ncs, 1)

    aod_los = prop.azim  # anglBsUe.Azim (numCells, numUEs), relative to the cell's boresight
    zod_los = prop.elev + math.pi / 2.0
    # The UE sees the site, not the sector, so arrival angles undo the boresight rotation.
    sector = torch.arange(aod_los.shape[0], device=aod_los.device) // p.num_sites
    boresight = torch.deg2rad(
        torch.as_tensor(p.antenna_bs.boresight_deg, dtype=aod_los.dtype, device=aod_los.device)
    )
    aod_global_deg = torch.rad2deg(aod_los + boresight[sector, None])
    aoa_los = torch.deg2rad(_wrap_to_180(aod_global_deg + 180.0))
    zoa_los = math.pi - zod_los

    has_los_c = prop.is_los.repeat(ncs, 1)
    indoor_flag_c = (~is_ue_outdoor.to(torch.bool)).repeat(ncs, 1)

    return AttachPrep(
        aod_los=aod_los,
        zod_los=zod_los,
        aoa_los=aoa_los,
        zoa_los=zoa_los,
        dist2d=dist2d_c,
        dist3d=dist3d_c,
        d2d_in=d2d_in_c,
        d2d_out=d2d_out_c,
        ue_heights=h_ues_c,
        indoor_flag=indoor_flag_c,
        has_los=has_los_c,
        azimuth_rate=prop.az_dot,
        seeds=prop.seeds,
        ssp_seeds=prop.ssp_seeds.repeat(ncs, 1),
        lsp_normals=prop.lsp_params.normals.repeat(ncs, 1, 1),
        ue_orientation=ue_orientation,
        delay_offset=dist3d_c / _C_LIGHT + prop.lsp_params.delta_tau.repeat(ncs, 1),
    )


def _can_reuse_initial_channel(p: SimParams) -> bool:
    """Reserve the complete CPU run plus a temporary full channel with headroom."""
    # Coherent warmup channels are already reused by the slot-block cache.
    if (
        p.runtime.device.type != "cpu"
        or p.channel_coherence_slots > 1
        or channel_chunk_size(p) < p.num_ues
    ):
        return False
    estimate = estimate_run_memory(p, chunk=p.num_ues)
    try:
        check_host_allocation(
            math.ceil(estimate.total_bytes / MEMORY_SAFETY_FACTOR)
            + p.num_ues * per_ue_channel_bytes(p),
            context="initial CPU channel reuse",
        )
    except MemoryError:
        return False
    return True


class NativeUMaModel(ChannelModel):
    """Native TR 38.901 UMa channel model."""

    def __init__(self, p: SimParams) -> None:
        """Store parameters; use :meth:`from_params` to construct safely."""
        self._p = p
        self._runtime = p.runtime
        self._batched_state: BatchedLinkState | None = None

    @classmethod
    def from_params(cls, p: SimParams) -> NativeUMaModel:
        """Construct from simulation parameters. Only UMa scenario is supported."""
        if p.scenario != "UMa":
            raise NotImplementedError(
                f"NativeUMaModel only supports scenario='UMa', got {p.scenario!r}. "
                "Use the gpu3gpp backend for UMi."
            )
        return cls(p)

    def gen_drop(
        self,
        ue_placement: UePlacement,
        bs_position: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        keep_channel: bool = False,
    ) -> ChannelDrop:
        """Generate link state and attachment, streaming initial channel coefficients.

        Args:
            ue_placement: UE positions and per-site geometry, in metres and radians.
            bs_position: Complex XY site positions in metres, shaped ``(sites,)``.
            generator: Optional CPU random generator for reproducible link draws.
            keep_channel: Retain all per-UE channel tensors on the returned drop;
                ``False`` allows only a budgeted CPU cache until CSI warmup ends.

        Returns:
            ChannelDrop with per-UE/per-cell link state and attachment metrics.
            Its ``H`` is empty unless retention is requested; retained tensors have
            shape ``(cells, FFT bins, rx ports, tx ports)`` in the runtime complex
            dtype and on its device.

        Raises:
            ValueError: The supplied random generator is not on CPU.
        """
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("Native channel draws require a CPU generator.")
        return self._gen_drop(ue_placement, generator=generator, keep_channel=keep_channel)

    def _gen_drop(
        self,
        ue_placement: UePlacement,
        *,
        generator: torch.Generator | None = None,
        keep_channel: bool = False,
    ) -> ChannelDrop:
        p = self._p
        reuse_initial = not keep_channel and _can_reuse_initial_channel(p)

        # Steps 2-3: path loss + shadow fading + LOS state.
        pls = calculate_pathloss_shadowing_uma(
            ue_placement.dist_bs_ue,
            ue_placement.is_ue_outdoor,
            ue_placement.ue_position_zaxis,
            ue_placement.azimuth,
            ue_placement.elevation,
            p.site_height,
            p.carrier_frequency_ghz,
            p.num_cells,
            p.low_loss,
            p.high_loss,
            generator=generator,
        )

        # Step 4: large-scale parameters (DS, ASD, ASA, ZSD, ZSA, SF, K), spatially correlated.
        calculate_lsps_uma(pls.prop_condition, release=p.channel_release, generator=generator)
        # Step 1 UE array orientation: one per UE, shared by all of its links.
        ue_orientation = draw_ue_orientations(p.num_ues, generator=generator, runtime=self._runtime)

        # Geometry angles + Doppler seeds for the CIR generator.
        prep = _build_prep(
            p,
            pls.prop_condition,
            ue_placement.is_ue_outdoor,
            ue_placement.dist_bs_ue,
            ue_placement.ue_position_zaxis,
            pls.dist2d_in,
            ue_orientation,
        )

        # Effective path loss (numCells, numUEs) including shadow fading.
        assert pls.prop_condition.lsp_params is not None
        sf = pls.prop_condition.lsp_params.sf
        prop_loss = (-pls.path_loss + sf).repeat(p.num_cells_site, 1)

        # Steps 5-9: small-scale (clusters, rays, angles, XPR, CIR + FFT).
        H_list: list[torch.Tensor] = []
        states: list[list] = []

        def initial_chunks() -> Iterator[tuple[list[int], torch.Tensor]]:
            for ue in range(p.num_ues):
                h, link_states = generate_cirs_ue_accel(p, prep, ue, islot=1)
                states.append(list(link_states))
                if keep_channel or reuse_initial:
                    H_list.append(h)
                yield [ue], h.unsqueeze(0)

        attach = _compute_attach_fields(
            self._p,
            initial_chunks(),
            prop_loss,
            states,
        )
        self._batched_state = build_batched_link_state(states, p.size_fft, runtime=self._runtime)
        drop = ChannelDrop(
            H=H_list if keep_channel else [], prop_loss=prop_loss, states=states, **attach
        )
        if reuse_initial:
            drop._warmup_channels = H_list
        return drop

    def gen_slot_chunks(
        self, states: list[list], islot: int, *, chunk: int | None = None
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        """Generate channel chunks without materializing the all-UE channel.

        Args:
            states: Per-UE, per-cell link states from this model's drop.
            islot: One-based slot index; coherence determines the Doppler sample time.
            chunk: Maximum UEs per chunk; ``None`` selects from free host RAM or VRAM.

        Yields:
            Tuple of ascending global UE indices and complex channel tensor shaped
            ``(chunk_ues, cells, FFT bins, rx ports, tx ports)`` on the runtime device.

        Raises:
            RuntimeError: No drop has initialized the batched link state.
            ValueError: An explicit chunk size is not positive.
        """
        if self._batched_state is None:
            raise RuntimeError("gen_slot_chunks requires gen_drop to initialize link state")
        coherence = max(1, int(self._p.channel_coherence_slots))
        cached = getattr(self, "_slot_block_cache", None)
        if (
            coherence > 1
            and cached is not None
            and cached[0] is states
            and cached[1] == (islot - 1) // coherence
            and (chunk is None or int(chunk) >= len(states))
        ):
            yield from super().gen_slot_chunks(states, islot)
            return
        del cached
        self.release_slot_cache()
        size = (
            channel_chunk_size(self._p, channel_state_allocated=True)
            if chunk is None
            else int(chunk)
        )
        if size < 1:
            raise ValueError(f"chunk must be positive, got {chunk}")
        if size >= len(states) and coherence > 1:
            yield from super().gen_slot_chunks(states, islot)
            return
        t_slot = float((islot - 1) // coherence * coherence) * self._p.slot_duration
        for start in range(0, len(states), size):
            stop = min(start + size, len(states))
            batch = _ue_batch_view(self._batched_state, start, stop)
            yield list(range(start, stop)), gen_slot_batched(batch, t_slot)

    def gen_slot(self, states: list[list], islot: int) -> torch.Tensor:
        """Generate all UE/cell channels from the batched drop state."""
        if self._batched_state is None:
            raise RuntimeError(
                "gen_slot requires gen_drop to have run: it builds the batched "
                "link state this pass consumes"
            )
        p = self._p
        coherence = max(1, int(p.channel_coherence_slots))
        t_slot = float((islot - 1) // coherence * coherence) * p.slot_duration
        return gen_slot_batched(self._batched_state, t_slot)


def _ue_batch_view(batch: BatchedLinkState, start: int, stop: int) -> BatchedLinkState:
    """View a contiguous UE range; every tensor except active_mask is link-major."""
    first = int(batch.active_mask[:start].sum())
    last = first + int(batch.active_mask[start:stop].sum())
    tensors = {
        field.name: value[first:last]
        for field in fields(batch)
        if isinstance(value := getattr(batch, field.name), torch.Tensor)
        and field.name != "active_mask"
    }
    return replace(
        batch,
        n_links=last - first,
        num_ues=stop - start,
        active_mask=batch.active_mask[start:stop],
        **tensors,
    )
