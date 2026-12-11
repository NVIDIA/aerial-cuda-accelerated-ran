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

"""Selection, schedule snapshots, and streamed LLS exports."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from numpy.typing import ArrayLike

from ..engine import _slot_types
from ._lls_numpy import _NpzMatrices

if TYPE_CHECKING:
    from ..channel.model import ChannelDrop
    from ..results import SimResults
    from ..sim_params import SimParams
    from ..state import LinkState

_HEADER = "cell_num slot_num ue_ind mcs_ind layer_ind prb_st prb_len\n"


def _indices(values: int | Sequence[int] | str | None, maximum: int, name: str) -> tuple[int, ...]:
    if values is None:
        return tuple(range(1, maximum + 1))
    if isinstance(values, int) and not isinstance(values, bool):
        values = (values,)
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be an index or sequence of one-based indices")
    if not values or any(type(value) is not int or not 1 <= value <= maximum for value in values):
        raise ValueError(f"{name} must contain indices in 1..{maximum}")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicate indices")
    return tuple(sorted(values))


def _median_cell(results: SimResults) -> int:
    downlink = results.downlink
    assert downlink is not None
    totals = downlink.cell_tbs[0].nansum(dim=-1)
    return int(torch.argsort(totals, stable=True)[(totals.numel() - 1) // 2])


def _channel_matrix(h: torch.Tensor, subcarriers: torch.Tensor) -> torch.Tensor:
    selected = h.index_select(0, subcarriers.to(h.device))
    return selected.permute(2, 1, 0).reshape(-1, len(subcarriers)).cpu()


@dataclass
class _CellSnapshot:
    rows: list[tuple[int, int, int, int, int]]
    beamforming: torch.Tensor


def _allocation_weights(
    p: SimParams, link: LinkState, cell: int, allocation: int, start: int, length: int, layers: int
) -> dict[int, torch.Tensor]:
    """Resolve exact per-PRBG weights, rejecting unrepresentable frequency changes."""
    if link.schedule.frequency_instances is None:
        return {allocation: link.tx_precoder[cell, :, :layers, allocation].detach().cpu().clone()}
    weights = {}
    for instance in link.schedule.frequency_instances[cell]:
        if instance.allocation != allocation:
            continue
        for prb in range(instance.prb_start, instance.prb_start + instance.prb_length):
            w = instance.precoder
            if w.ndim == 3:
                w = w[prb - instance.prb_start]
            group = prb // p.scheduler_allocation_size_rbs
            w = w[:, :layers].detach().cpu()
            if group in weights and not torch.equal(weights[group], w):
                raise ValueError("LLS beamforming varies within a PRBG; use PRBG-wide precoding")
            weights[group] = w.clone()
    expected = set(
        range(
            start // p.scheduler_allocation_size_rbs,
            (start + length - 1) // p.scheduler_allocation_size_rbs + 1,
        )
    )
    if set(weights) != expected:
        raise ValueError("LLS export requires precoders covering each scheduled PRB")
    return weights


def _scheduled_transmissions(
    p: SimParams, link: LinkState, cell: int
) -> Generator[tuple[tuple[int, int, int, int], int, int, dict[int, torch.Tensor]]]:
    schedule = link.schedule
    count = (
        schedule.served_ues.shape[-1]
        if schedule.prb_start is None
        else schedule.prb_start.shape[-1]
    )
    for allocation in range(count):
        members = (schedule.served_ues[cell, :, allocation] >= 0).nonzero().flatten().tolist()
        if not members:
            continue
        start = (
            allocation * p.scheduler_allocation_size_rbs
            if schedule.prb_start is None
            else int(schedule.prb_start[cell, allocation])
        )
        length = (
            p.scheduler_allocation_size_rbs
            if schedule.prb_length is None
            else int(schedule.prb_length[cell, allocation])
        )
        ranks = [int(schedule.rank[cell, :, pos, allocation].sum()) for pos in members]
        weights = _allocation_weights(p, link, cell, allocation, start, length, sum(ranks))
        offset = 0
        for pos, rank in zip(members, ranks, strict=True):
            mcs_values = schedule.mcs[cell, :, pos, allocation]
            mcs_values = mcs_values[mcs_values >= 0]
            if not rank or mcs_values.numel() != 1:
                raise ValueError("LLS export supports one transport block per UE allocation")
            ue = int(schedule.served_ues[cell, pos, allocation]) + 1
            mcs = int(mcs_values[0])
            process = int(schedule.served_processes[cell, pos, allocation])
            yield (
                (ue, process, mcs, rank),
                start,
                length,
                {group: w[:, offset : offset + rank] for group, w in weights.items()},
            )
            offset += rank


def _capture_cell(p: SimParams, link: LinkState, cell: int) -> _CellSnapshot:
    rows = []
    row_weights = []
    previous = {}
    for key, start, length, weights in _scheduled_transmissions(p, link, cell):
        ue, _, mcs, rank = key
        index = previous.get(key)
        if (
            index is not None
            and rows[index][3] + rows[index][4] == start
            and all(
                torch.equal(row_weights[index][group], w)
                for group, w in weights.items()
                if group in row_weights[index]
            )
        ):
            old = rows[index]
            rows[index] = (*old[:4], old[4] + length)
        else:
            index = len(rows)
            rows.append((ue, mcs, rank, start, length))
            row_weights.append({})
            previous[key] = index
        row_weights[index].update(weights)
    matrix = torch.zeros(
        (p.num_prbgs, p.num_tx, sum(row[2] for row in rows)), dtype=p.runtime.complex_dtype
    )
    offset = 0
    for row, weights in zip(rows, row_weights, strict=True):
        rank = row[2]
        for group, w in weights.items():
            matrix[group, :, offset : offset + rank] = w
        offset += rank
    return _CellSnapshot(rows, matrix.reshape(p.num_prbgs * p.num_tx, -1))


class _LlsDump:
    def __init__(
        self,
        p: SimParams,
        directory: str | Path,
        *,
        slots: int | Sequence[int] | None,
        cells: int | Sequence[int] | Literal["median"] | None,
        num_cells: int | None,
    ) -> None:
        self.path = Path(directory)
        if self.path.exists():
            raise FileExistsError(f"LLS output directory already exists: {self.path}")
        if p.freq_granularity != "subcarrier":
            raise ValueError("LLS CSI export requires channel.freq_granularity='subcarrier'")
        if p.direction != "dl":
            raise ValueError("LLS export requires downlink simulation")
        if num_cells is not None:
            if cells is not None:
                raise ValueError("provide either cells or num_cells")
            if type(num_cells) is not int or not 1 <= num_cells <= p.num_cells:
                raise ValueError(f"num_cells must be in 1..{p.num_cells}")
            cells = list(range(1, num_cells + 1))
        slot_types = _slot_types(p)
        self.slots = (
            tuple(slot + 1 for slot, slot_type in enumerate(slot_types) if slot_type == "D")
            if slots is None
            else _indices(slots, p.num_slots, "slots")
        )
        if not self.slots:
            raise ValueError("LLS slot selection contains no downlink slots")
        if any(slot_types[slot - 1] != "D" for slot in self.slots):
            raise ValueError("LLS slot selection must contain only downlink slots")
        self.median = isinstance(cells, str) and cells == "median"
        self.cells = _indices(None if self.median else cells, p.num_cells, "cells")
        self.snapshots: dict[int, dict[int, _CellSnapshot]] = {}
        self._p = p

    @contextmanager
    def _collect(self) -> Generator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".lls-", dir=self.path.parent) as temporary:
            self._staging = Path(temporary) / "dump"
            self._channel_cache = Path(temporary) / "channels"
            self._channel_cache.mkdir()
            yield

    def _capture_channels(
        self, slot: int, ue_ids: list[int], channels: torch.Tensor, serving_cell: torch.Tensor
    ) -> None:
        if slot + 1 not in self.slots:
            return
        for row, ue in enumerate(ue_ids):
            cell = int(serving_cell[ue])
            if cell + 1 not in self.cells:
                continue
            matrix = _channel_matrix(channels[row, cell], self._p.subcarrier_inds)
            np.save(
                self._channel_cache / f"slot_{slot + 1}_ue_{ue + 1}.npy",
                matrix.numpy(),
                allow_pickle=False,
            )

    def _capture(self, slot: int, link: LinkState) -> None:
        if slot + 1 in self.slots:
            self.snapshots[slot + 1] = {
                cell: _capture_cell(self._p, link, cell - 1) for cell in self.cells
            }

    def _write(self, results: SimResults, drop: ChannelDrop) -> None:
        if self.median:
            self.cells = (_median_cell(results) + 1,)
        ues = tuple(
            ue + 1 for ue, cell in enumerate(drop.serving_cell.tolist()) if cell + 1 in self.cells
        )
        staging = self._staging
        writer = _NpzMatrices(
            staging,
            self.slots,
            self.cells,
            ues,
            self._metadata(results, drop, ues),
        )
        try:
            self._write_schedules(staging, writer)
            self._write_channels(writer, drop, ues)
        finally:
            writer._close()
        staging.rename(self.path)

    def _write_schedules(self, directory: Path, writer: _NpzMatrices) -> None:
        with (directory / "slot_config.txt").open("w", encoding="utf-8") as stream:
            stream.write(_HEADER)
            for cell in self.cells:
                for slot in self.slots:
                    snapshot = self.snapshots[slot][cell]
                    for row in snapshot.rows:
                        stream.write(" ".join(map(str, (cell, slot, *row))) + "\n")
                    writer._write(
                        "bfw",
                        slot,
                        cell,
                        snapshot.beamforming,
                        layer_ue_indices=[row[0] for row in snapshot.rows for _ in range(row[2])],
                    )

    def _write_channels(
        self, writer: _NpzMatrices, drop: ChannelDrop, ues: tuple[int, ...]
    ) -> None:
        for slot in self.slots:
            for ue in ues:
                cell = int(drop.serving_cell[ue - 1])
                matrix = torch.from_numpy(
                    np.load(self._channel_cache / f"slot_{slot}_ue_{ue}.npy", allow_pickle=False)
                )
                writer._write(
                    "channel",
                    slot,
                    ue,
                    matrix,
                    serving_cell=cell + 1,
                    prop_loss_db=float(drop.prop_loss[cell, ue - 1]),
                )

    def _metadata(
        self, results: SimResults, drop: ChannelDrop, ues: tuple[int, ...]
    ) -> dict[str, ArrayLike]:
        p = self._p
        downlink = results.downlink
        assert downlink is not None
        return {
            "schema_version": 1,
            "index_base": 1,
            "prb_index_base": 0,
            "mcs_index_base": 0,
            **{
                name: getattr(p, name)
                for name in (
                    "downlink_fronthaul_ports",
                    "uplink_fronthaul_ports",
                    "srs_fronthaul_ports",
                )
                if getattr(p, name) is not None
            },
            "num_tx": p.num_tx,
            "num_rx": p.num_rx,
            "prbs_per_prbg": p.scheduler_allocation_size_rbs,
            "num_prbgs": p.num_prbgs,
            "num_prbs": p.max_rbs_scheduled,
            "num_subcarriers": p.subcarrier_inds.numel(),
            "slot_duration_seconds": p.slot_duration,
            "dl_tx_power_dbm": p.tx_power_dl,
            "dl_power_convention": "total cell power over all ports and usable carrier tones",
            "channel_coherence_slots": p.channel_coherence_slots,
            "subcarrier_spacing_khz": p.scs_khz,
            "data_re_per_prb": 142,
            "mcs_table": "3GPP TS 38.214 Table 5.1.3.1-2",
            "channel_backend": p.channel_backend,
            "channel_convention": (
                "backend coefficients before estimation error; prop_loss_db is separate"
            ),
            "csi_row_order": "tx * num_rx + rx (Rx fastest)",
            "bfw_row_order": "prbg * num_tx + tx (Tx fastest)",
            "bfw_column_order": "text row order within each cell/slot, then layer",
            "serving_cell_indices": [int(drop.serving_cell[ue - 1]) + 1 for ue in ues],
            "cell_delivered_bits": downlink.cell_tbs[0].nansum(dim=-1).cpu().numpy(),
            "seed": -1 if results.metadata.seed is None else results.metadata.seed,
        }
