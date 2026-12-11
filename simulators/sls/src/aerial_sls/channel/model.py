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

"""ChannelModel ABC — the TR 38.901 12-step channel model interface.

A ChannelModel owns the antenna configuration (Step 1), the once-per-drop
large-scale + small-scale parameter generation (Steps 2-9), and the per-slot
coefficient regeneration (Steps 10-12). SLS-level orchestration (serving-cell
selection, geometry SINR, strong-interferer ranking) is performed by
:func:`_compute_attach_fields` in this module.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from ..shared.pretty import MeanReport, shape_str, stat_line

if TYPE_CHECKING:
    from ..geometry.ue import UePlacement
    from ..sim_params import SimParams

__all__ = ["ChannelDrop", "ChannelModel"]

# Observers receive a zero-based slot, global UE IDs, and a borrowed channel chunk.
type ChannelObserver = Callable[[int, list[int], torch.Tensor], None]

_STRONG_INTERFERENCE_FRACTION = 0.98


@dataclass
class ChannelDrop:
    """Result of a once-per-drop channel generation + attach step.

    The first three fields are TR 38.901 channel generation outputs.
    The remaining fields are attach geometry computed from H and prop_loss
    by every :meth:`ChannelModel.gen_drop` implementation via
    :func:`_compute_attach_fields`.
    """

    # ── Channel generation (Steps 2-9) ───────────────────────────────────
    H: list[torch.Tensor]  # per-UE (numCells, sizeFFT, numRx, numTx) complex
    prop_loss: torch.Tensor  # (numCells, numUEs) dB — path loss + shadow fading
    states: list[list]  # per-UE, per-cell link-state structs

    # ── Attach geometry (serving-cell selection + geometry SINR) ─────────
    serving_cell: torch.Tensor  # (numUEs,) 0-based serving-cell index
    range_loss: torch.Tensor  # (numCells, numUEs) dB — propagation + total per-tone power [dBm]
    strong_interferers: list[torch.Tensor]  # per-UE 0-based interferer cell indices
    geometry_sinr: torch.Tensor  # (numUEs,) dB
    geometry_snr: torch.Tensor  # (numUEs,) dB
    geometry_sir: torch.Tensor  # (numUEs,) dB
    rsrp_serving: torch.Tensor  # (numUEs,) dBm
    r_cov_weak: torch.Tensor  # (numUEs,)
    r_cov_pow_cell_nfb: torch.Tensor | None  # (numCells, numUEs) or None
    # Coupling loss [dB] = prop_loss + 10log10(mean |H|^2), the mean taken over
    # subcarriers and Tx-Rx pairs. Per-subcarrier and per-antenna, so it is a link
    # budget and is independent of bandwidth and array size. Backend-agnostic:
    # gpu3gpp folds path loss into H, so its prop_loss is zero but this is not.
    # Defaults to None for hand-constructed drops; always set by gen_drop.
    coupling_loss: torch.Tensor | None = None  # (numCells, numUEs) dB

    # UL measurement inputs are absent unless payload or TDD sounding needs them.
    # UL range loss excludes transmit power, which is controlled and applied per slot.
    range_loss_ul: torch.Tensor | None = None  # (numCells, numUEs) dB
    tx_powers_ul: torch.Tensor | None = None  # (numUEs,) dBm — open-loop PC
    r_cov_ul_weak: torch.Tensor | None = None  # (numCells, numUEs)
    r_cov_ul: torch.Tensor | None = None  # (numCells,) aggregate + noise floor
    _warmup_channels: list[torch.Tensor] = field(default_factory=list, init=False, repr=False)

    # Fields summarised in __repr__ (the meaningful, backend-agnostic ones) and the
    # superset reported by mean(): (label, attribute).
    _REPR_FIELDS = (
        ("coupling_loss [dB]", "coupling_loss"),
        ("geometry_sinr [dB]", "geometry_sinr"),
        ("geometry_snr [dB]", "geometry_snr"),
        ("geometry_sir [dB]", "geometry_sir"),
        ("rsrp_serving [dBm]", "rsrp_serving"),
    )
    _MEAN_FIELDS = (
        *_REPR_FIELDS,
        ("prop_loss [dB]", "prop_loss"),
        ("range_loss [dB]", "range_loss"),
        ("r_cov_weak", "r_cov_weak"),
    )

    def __repr__(self) -> str:
        """Per-field shape + min/mean/max summary (overrides dataclass repr)."""
        num_cells, num_ues = self.prop_loss.shape  # not len(H): H may be released
        counts = torch.bincount(self.serving_cell, minlength=num_cells)
        lines = [f"ChannelDrop: {num_cells} cells · {num_ues} UEs"]
        if self.H:
            h0 = self.H[0]
            h_dtype = str(h0.dtype).replace("torch.", "")
            lines.append(
                f"  {'H':<19}list[{len(self.H)}] of ({shape_str(h0)}) {h_dtype}"
                "  (per-UE, per-cell CFR)"
            )
        else:
            lines.append(f"  {'H':<19}released after warmup")
        for label, attr in self._REPR_FIELDS:
            t = getattr(self, attr)
            if t is not None:
                lines.append(stat_line(label, t))
        sc_shape = f"({shape_str(self.serving_cell)})"
        lines.append(
            f"  {'serving_cell':<19}{sc_shape:<12}"
            f"{num_cells} cells, {int(counts.min())}-{int(counts.max())} UEs each"
        )
        return "\n".join(lines)

    def release_channel(self) -> int:
        """Release retained and temporary initial channels.

        Returns:
            Number of tensor payload bytes released; zero on subsequent calls.
        """
        freed = sum(
            h.numel() * h.element_size()
            for channels in (self.H, self._warmup_channels)
            for h in channels
        )
        self.H = []
        self._warmup_channels = []
        return freed

    def mean(self) -> MeanReport:
        """Mean of every numeric field, as a pretty-printing :class:`MeanReport`.

        Returns a ``dict`` subclass mapping each field (with its unit) to its
        scalar mean, so ``print(drop.mean())`` shows an aligned table while the
        values stay programmatically accessible.
        """
        report = MeanReport(
            {
                label: float(getattr(self, attr).float().mean())
                for label, attr in self._MEAN_FIELDS
                if getattr(self, attr) is not None
            }
        )
        if self.r_cov_pow_cell_nfb is not None:
            report["r_cov_pow_cell_nfb"] = float(self.r_cov_pow_cell_nfb.float().mean())
        return report


def _ul_interference_channel_power(p: SimParams, H_ue: torch.Tensor) -> torch.Tensor:
    """Average one UE's allocation channel power over frequency and BS ports."""
    real_dtype = p.runtime.real_dtype
    requested = p.subcarrier_inds[: 12 * p.sched_alloc_size]
    if requested.numel() and int(requested.max()) < H_ue.shape[1]:
        sub = requested.to(H_ue.device)
    else:
        n_freq = min(H_ue.shape[1], max(1, int(p.freq_samples_per_prbg)))
        sub = torch.arange(n_freq, device=H_ue.device)

    h = H_ue[:, sub, 0, :]
    return (h.abs() ** 2).mean(dim=(1, 2)).to(dtype=real_dtype, device=H_ue.device)


def _compute_ul_attach_fields(
    p: SimParams,
    interference_power: torch.Tensor,
    prop_loss: torch.Tensor,
    pow_ch: torch.Tensor,
    serving_cell: torch.Tensor,
    strong_interferers: list[torch.Tensor],
) -> dict:
    """Compute UE power, path loss, and uplink interference at attachment.

    Per-UE open-loop power and per-``(cell, UE)`` interference powers determine
    each cell's aggregate ``R_cov_ul``, including the uplink noise floor.

    ``pow_ch`` is the DL block's ``(numCells, numUEs)`` mean ``|H|^2``, reused here so
    the open-loop power control needs no second reduction over H.
    ``interference_power`` has the same shape and stores allocation-average
    channel power for the first UE port, reduced before each chunk is released.

    ``R_cov_ul_fb`` remains local scratch; only its aggregate ``R_cov_ul`` is returned.

    ``R_cov_ul_weak`` is also the strong/weak marker
    :func:`~aerial_sls.receiver.ul_interference.cov_matrix_other_cell_ul` reads: zero
    means "strong, build the covariance from the explicit channel". It is filled
    only when ``select_strong_interferers == 1``, so the default of 0
    leaves it all-zero and every interferer strong.
    """
    real_dtype = p.runtime.real_dtype
    nc, nu = p.num_cells, p.num_ues
    device = interference_power.device
    sched_sz = p.sched_alloc_size
    select_strong = p.select_strong_interferers

    prop_loss = prop_loss.to(device=device, dtype=real_dtype)
    pow_ch = pow_ch.to(device=device, dtype=real_dtype)
    range_loss_ul = torch.zeros(nc, nu, dtype=real_dtype, device=device)
    range_loss_ul[:] = prop_loss
    tx_powers = torch.zeros(nu, dtype=real_dtype, device=device)
    r_cov_ul_weak = torch.zeros(nc, nu, dtype=real_dtype, device=device)
    r_cov_ul_fb = torch.zeros(nc, nu, dtype=real_dtype, device=device)

    # P0 is referenced to one PRB, hence +10log10(N_PRB per allocation).
    prb_gain = 10.0 * math.log10(sched_sz)
    all_cells = torch.arange(nc, device=device)

    # Open-loop power uses channel power summed over FFT bins, not its per-subcarrier mean.
    coupling_loss_sum = prop_loss + 10.0 * torch.log10(pow_ch * p.size_fft)

    for ue in range(nu):
        s_cell = int(serving_cell[ue])

        coupling_loss_serv = float(coupling_loss_sum[s_cell, ue])

        tx_pow = min(p.max_power_ul, p.pc_p0 + p.pc_alpha * (-coupling_loss_serv) + prb_gain)
        tx_powers[ue] = tx_pow

        pow_int = interference_power[:, ue]

        rl = range_loss_ul[:, ue]
        # Only the feedback term folds in Tx power; the weak term leaves it to the
        # per-slot code, which applies the current power-controlled value.
        weak = 10.0 ** (0.1 * rl) * pow_int
        fb = 10.0 ** (0.1 * (rl + tx_pow)) * pow_int

        other = all_cells != s_cell
        r_cov_ul_fb[other, ue] = fb[other]
        if select_strong == 1:
            is_weak = other.clone()
            is_weak[strong_interferers[ue].to(device)] = False
            r_cov_ul_weak[is_weak, ue] = weak[is_weak]

    # Grouping by serving cell fixes the floating-point accumulation order.
    ues_by_cell = [(serving_cell == o_cell).nonzero(as_tuple=True)[0] for o_cell in range(nc)]
    r_cov_ul = torch.zeros(nc, dtype=real_dtype, device=device)
    for i_cell in range(nc):
        for o_cell in range(nc):
            if o_cell == i_cell:
                continue
            ues = ues_by_cell[o_cell]
            if ues.numel():
                r_cov_ul[i_cell] += r_cov_ul_fb[i_cell, ues].sum()
    r_cov_ul += p.noise_floor_sc_ul

    return {
        "range_loss_ul": range_loss_ul,
        "tx_powers_ul": tx_powers,
        "r_cov_ul_weak": r_cov_ul_weak,
        "r_cov_ul": r_cov_ul,
    }


@dataclass
class _AttachContext:
    """Static inputs and output buffers for downlink attachment."""

    p: SimParams
    prop_loss: torch.Tensor
    tx_power_sc_dbm: float
    all_cells: torch.Tensor
    serving_cell: torch.Tensor
    geometry_snr: torch.Tensor
    geometry_sinr: torch.Tensor
    geometry_sir: torch.Tensor
    rsrp_serving: torch.Tensor
    range_loss: torch.Tensor
    coupling_loss: torch.Tensor
    channel_power: torch.Tensor
    r_cov_weak: torch.Tensor
    r_cov_pow_cell_nfb: torch.Tensor | None
    strong_interferers: list[torch.Tensor]
    ul_interference_power: torch.Tensor | None


def _new_attach_context(p: SimParams, prop_loss: torch.Tensor) -> _AttachContext:
    """Allocate the attachment output buffers once for a channel drop."""
    real_dtype, device = p.runtime.real_dtype, p.runtime.device
    traffic_model = bool(p.traffic_model)
    return _AttachContext(
        p=p,
        prop_loss=prop_loss.to(device),
        tx_power_sc_dbm=p.tx_power_dl - 10.0 * math.log10(12 * p.max_rbs_allowed),
        all_cells=torch.arange(p.num_cells, device=device),
        serving_cell=torch.zeros(p.num_ues, dtype=torch.long, device=device),
        geometry_snr=torch.zeros(p.num_ues, dtype=real_dtype, device=device),
        geometry_sinr=torch.zeros(p.num_ues, dtype=real_dtype, device=device),
        geometry_sir=torch.zeros(p.num_ues, dtype=real_dtype, device=device),
        rsrp_serving=torch.zeros(p.num_ues, dtype=real_dtype, device=device),
        range_loss=torch.zeros(p.num_cells, p.num_ues, dtype=real_dtype, device=device),
        coupling_loss=torch.zeros(p.num_cells, p.num_ues, dtype=real_dtype, device=device),
        channel_power=torch.zeros(p.num_cells, p.num_ues, dtype=real_dtype, device=device),
        r_cov_weak=torch.zeros(p.num_ues, dtype=real_dtype, device=device),
        r_cov_pow_cell_nfb=(
            torch.zeros(p.num_cells, p.num_ues, dtype=real_dtype, device=device)
            if traffic_model
            else None
        ),
        strong_interferers=[torch.empty(0, dtype=torch.long, device=device)] * p.num_ues,
        ul_interference_power=(
            torch.zeros(p.num_cells, p.num_ues, dtype=real_dtype, device=device)
            if p.needs_ul_measurements
            else None
        ),
    )


def _attach_downlink_ue(ctx: _AttachContext, ue: int, H_ue: torch.Tensor) -> None:
    """Accumulate serving-cell and interference fields for one UE."""
    if ctx.ul_interference_power is not None:
        ctx.ul_interference_power[:, ue] = _ul_interference_channel_power(ctx.p, H_ue)
    if ctx.p.freq_granularity == "subcarrier":
        H_ue = H_ue[:, ctx.p.subcarrier_inds]
    pow_ch = (H_ue.abs() ** 2).mean(dim=(1, 2, 3))
    ctx.channel_power[:, ue] = pow_ch
    coupling_loss = ctx.prop_loss[:, ue] + 10.0 * torch.log10(pow_ch)
    ctx.coupling_loss[:, ue] = coupling_loss
    s_cell = int(torch.argmax(coupling_loss))
    ctx.serving_cell[ue] = s_cell

    rsrp = ctx.tx_power_sc_dbm + coupling_loss
    range_loss_ue = ctx.tx_power_sc_dbm + ctx.prop_loss[:, ue]
    ctx.range_loss[:, ue] = range_loss_ue
    rsrp_serv = rsrp[s_cell]
    ctx.rsrp_serving[ue] = rsrp_serv
    interf = ctx.all_cells[ctx.all_cells != s_cell]
    tmp_int = 10.0 ** (0.1 * rsrp[interf])
    total_interference = tmp_int.sum()
    noise = ctx.p.noise_floor_sc
    ctx.geometry_snr[ue] = 10.0 * torch.log10(10.0 ** (0.1 * rsrp_serv) / noise)
    ctx.geometry_sinr[ue] = 10.0 * torch.log10(
        10.0 ** (0.1 * rsrp_serv) / (total_interference + noise)
    )
    ctx.geometry_sir[ue] = 10.0 * torch.log10(10.0 ** (0.1 * rsrp_serv) / total_interference)

    if ctx.p.select_strong_interferers != 1:
        ctx.strong_interferers[ue] = interf
        return
    amp = (10.0 ** (0.05 * range_loss_ue[interf])).reshape(-1, 1, 1, 1)
    tmpi = amp * H_ue[interf]
    r_cov = torch.matmul(tmpi, tmpi.conj().transpose(-2, -1)) / ctx.p.num_tx
    r_cov_pow_weak = torch.diagonal(r_cov.mean(dim=1), dim1=-2, dim2=-1).mean(dim=-1).real
    if ctx.r_cov_pow_cell_nfb is not None:
        ctx.r_cov_pow_cell_nfb[interf, ue] = r_cov_pow_weak
    order = torch.argsort(tmp_int, descending=True, stable=True)
    cumulative = torch.cumsum(tmp_int[order], dim=0)
    n_strong = max(int((cumulative / cumulative[-1] < _STRONG_INTERFERENCE_FRACTION).sum()), 5)
    ctx.strong_interferers[ue] = interf[order[:n_strong]]
    ctx.r_cov_weak[ue] = r_cov_pow_weak[order[n_strong:]].sum()


def _compute_attach_fields(
    p: SimParams,
    h_chunks: Iterable[tuple[Sequence[int], torch.Tensor]],
    prop_loss: torch.Tensor,
    _states: list[list],
) -> dict:
    """Compute serving-cell selection and geometry SINR from raw channel data.

    Ports the SLS orchestration from ``pathloss/attach._attach_cells`` into a
    standalone helper. Returns a dict whose keys match the attach fields of
    :class:`ChannelDrop`.

    ``h_chunks`` is an iterable of ``(ue_ids, H_chunk)`` as produced by
    :meth:`ChannelModel.gen_slot_chunks`; each ``H_chunk`` is
    ``(len(ue_ids), numCells, nBins, numRx, numTx)``. Every UE is handled
    independently, so the result does not depend on how the UEs are grouped.
    """
    ctx = _new_attach_context(p, prop_loss)
    for ue_ids, h_chunk in h_chunks:
        for row, ue in enumerate(ue_ids):
            _attach_downlink_ue(ctx, ue, h_chunk[row])

    fields = {
        "serving_cell": ctx.serving_cell,
        "range_loss": ctx.range_loss,
        "coupling_loss": ctx.coupling_loss,
        "strong_interferers": ctx.strong_interferers,
        "geometry_sinr": ctx.geometry_sinr,
        "geometry_snr": ctx.geometry_snr,
        "geometry_sir": ctx.geometry_sir,
        "rsrp_serving": ctx.rsrp_serving,
        "r_cov_weak": ctx.r_cov_weak,
        "r_cov_pow_cell_nfb": ctx.r_cov_pow_cell_nfb,
    }
    if p.needs_ul_measurements:
        assert ctx.ul_interference_power is not None
        ul_fields = _compute_ul_attach_fields(
            p,
            ctx.ul_interference_power,
            ctx.prop_loss,
            ctx.channel_power,
            ctx.serving_cell,
            ctx.strong_interferers,
        )
        fields.update(ul_fields)
    return fields


class ChannelModel(ABC):
    """Full TR 38.901 channel model — Steps 1-12.

    Concrete subclasses own the antenna configuration and implement
    ``gen_drop`` (Steps 2-9, once per trial) and ``gen_slot``
    (Steps 10-12, per slot). Use :meth:`from_params` to construct from a
    :class:`~aerial_sls.sim_params.SimParams` instance.
    """

    @classmethod
    @abstractmethod
    def from_params(cls, p: SimParams) -> ChannelModel:
        """Construct from derived simulation parameters."""
        raise NotImplementedError  # pragma: no cover

    @abstractmethod
    def gen_drop(
        self,
        ue_placement: UePlacement,
        bs_position: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        keep_channel: bool = False,
    ) -> ChannelDrop:
        """Steps 2-9: once-per-drop large-scale + small-scale generation.

        Args:
            ue_placement: UE geometry from :func:`~aerial_sls.geometry.ue.place_user_equipment`.
            bs_position: complex BS site positions ``(numSites,)``.
            generator: optional seeded RNG for reproducibility.
            keep_channel: materialise the full per-UE ``H`` list on the returned
                drop. Backends that cannot stream always populate ``H`` and
                ignore the flag.

        Returns:
            :class:`ChannelDrop` with per-UE H, prop_loss, and states structs.
        """
        raise NotImplementedError  # pragma: no cover

    @abstractmethod
    def gen_slot(
        self,
        states: list[list],
        islot: int,
    ) -> torch.Tensor:
        """Pre-compute H for all (UE, cell) pairs for this slot.

        This is the only route to the per-slot channel: the receiver reads the
        prefetched ``channel_cache`` and never regenerates H itself.

        Args:
            states: ``drop.states`` — ``states[ue][ic]`` is the per-``(UE, cell)``
                link-state object returned by :meth:`gen_drop`.
            islot: 1-based slot index; used to derive the coherence-block time.

        Returns:
            ``(num_ues, num_cells, sizeFFT, numRx, numTx)`` in the configured
            runtime complex dtype on its selected device (normally complex64 for the production
            profile and complex128 for the high-precision profile). Slice as
            ``h_batch[ue, ic]`` for UE ``ue``, cell ``ic``.
        """
        raise NotImplementedError  # pragma: no cover

    def gen_slot_chunks(
        self,
        states: list[list],
        islot: int,
        *,
        chunk: int | None = None,  # noqa: ARG002 - part of the interface; the default ignores it
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        """Yield ``(ue_ids, H_chunk)`` covering every UE exactly once.

        ``H_chunk`` has shape ``(len(ue_ids), numCells, nBins, numRx, numTx)``.
        The default yields one all-UE tensor and memoizes it within a coherence
        block. Streaming backends override this method.
        """
        p = getattr(self, "_p", None)
        coherence = max(1, int(getattr(p, "channel_coherence_slots", 1) or 1))

        if coherence == 1:
            yield list(range(len(states))), self.gen_slot(states, islot)
            return

        block = (islot - 1) // coherence
        cached = getattr(self, "_slot_block_cache", None)
        # A new drop has a different states object and invalidates this cache.
        if cached is not None and cached[0] is states and cached[1] == block:
            yield list(range(len(states))), cached[2]
            return

        # Release the previous block before allocating the next one.
        self._slot_block_cache = None
        del cached

        h = self.gen_slot(states, islot)
        self._slot_block_cache = (states, block, h)
        yield list(range(len(states))), h

    def release_slot_cache(self) -> None:
        """Release the channel memoized by :meth:`gen_slot_chunks`."""
        self._slot_block_cache = None
