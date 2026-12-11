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

"""Stage payload-tracked scheduling and run CUDA scheduling on the host.

The scheduler's dependent chain of small tensor operations is launch-bound on a
GPU. CUDA runs therefore move its state to the CPU for the cell loop. CPU runs
with packet payload tracking also stage scheduling state before publication.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
from contextlib import contextmanager
from typing import TYPE_CHECKING, ClassVar, Protocol, cast, overload

import torch

from ..runtime import RuntimeContext
from ..traffic.payload import FilePayloadState, PayloadSchedulingWorkspace

if TYPE_CHECKING:
    from collections.abc import Generator

    from ..phy.parameters import PhyParams
    from ..sim_params import SimParams
    from ..state import LinkState

__all__ = ["cpu_offloaded_scheduler", "move_tensors_to_device"]


class _DataclassParameters(Protocol):
    frozen: bool


class _DataclassMetadata(Protocol):
    __dataclass_params__: _DataclassParameters


class _DataclassInstance(Protocol):
    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[object]]]


@overload
def move_tensors_to_device[T: _DataclassInstance](obj: T, device: torch.device | str) -> T: ...


@overload
def move_tensors_to_device(obj: torch.Tensor, device: torch.device | str) -> torch.Tensor: ...


@overload
def move_tensors_to_device(obj: object, device: torch.device | str) -> object: ...


def move_tensors_to_device(obj: object, device: torch.device | str) -> object:
    """Move tensors recursively, preserving mutable dataclass identity.

    Args:
        obj: Tensor, dataclass, list, or scalar to transfer recursively.
        device: Destination PyTorch device.

    Returns:
        Transferred object; mutable dataclasses retain identity, while frozen
        dataclasses and lists are rebuilt with transferred tensors.
    """
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if cast(_DataclassMetadata, obj).__dataclass_params__.frozen:
            return dataclasses.replace(
                obj,
                **{
                    f.name: move_tensors_to_device(getattr(obj, f.name), device)
                    for f in dataclasses.fields(obj)
                },
            )
        for f in dataclasses.fields(obj):
            setattr(obj, f.name, move_tensors_to_device(getattr(obj, f.name), device))
        return obj
    if isinstance(obj, list):
        return [move_tensors_to_device(x, device) for x in obj]
    return obj


_CURVE_FIELDS = (
    "bler_sinr_x",
    "bler_sinr_y",
    "bler_sinr_len",
    "curve_index_by_prb_count",
    "curve_exact_by_prb_count",
)


@functools.lru_cache(maxsize=4)
def _host_curve_tables(
    tensors: tuple[torch.Tensor, ...], versions: tuple[int, ...]
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    """Keep bounded host copies keyed by source identity and mutation version."""
    del versions
    x, y, lengths, indices, exact = tensors
    bank = torch.stack((x, y)).to("cpu")
    host_x, host_y = bank.unbind(0)
    host_lengths = lengths.to("cpu")
    fields: dict[str, torch.Tensor | list[torch.Tensor]] = dict(
        zip(
            _CURVE_FIELDS,
            (host_x, host_y, host_lengths, indices.to("cpu"), exact.to("cpu")),
            strict=True,
        )
    )
    fields["bler_sinr"] = [
        bank[:, index, :length] for index, length in enumerate(host_lengths.tolist())
    ]
    return fields


def _move_phy_to_cpu(phy: PhyParams) -> PhyParams:
    """Reuse read-only curves while refreshing per-call scheduling tensors."""
    fields = {
        field.name: move_tensors_to_device(getattr(phy, field.name), "cpu")
        for field in dataclasses.fields(phy)
        if field.name not in (*_CURVE_FIELDS, "bler_sinr")
    }
    tensors = tuple(getattr(phy, name) for name in _CURVE_FIELDS)
    if any(torch.is_inference(tensor) for tensor in tensors):
        curve_fields = _host_curve_tables.__wrapped__(tensors, ())
    else:
        curve_fields = _host_curve_tables(tensors, tuple(tensor._version for tensor in tensors))
    fields.update(curve_fields)
    if not phy.bler_sinr:
        fields["bler_sinr"] = []
    return dataclasses.replace(phy, **fields)


def _scheduler_host_copy(obj: object) -> object:
    """Copy a scheduler workspace without retaining mutable tensor aliases."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device="cpu", copy=True)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(
            obj,
            **{
                field.name: _scheduler_host_copy(getattr(obj, field.name))
                for field in dataclasses.fields(obj)
            },
        )
    if isinstance(obj, list):
        return [_scheduler_host_copy(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_scheduler_host_copy(item) for item in obj)
    return copy.deepcopy(obj)


_SCHEDULER_HARQ_FIELDS = (
    "process_occupied",
    "allocation_mask",
    "retransmission_slots",
    "initial_slot",
    "rank",
    "mcs",
    "coded_tbs",
    "payload_bits",
    "due_processes",
    "new_process",
    "scheduling_prepared",
    "allocation_history",
)


def _stage_scheduler_link(link: LinkState) -> LinkState:
    """Copy scheduler inputs and outputs while excluding receiver-owned buffers."""
    harq_fields = {
        name: _scheduler_host_copy(getattr(link.harq, name))
        for name in (*_SCHEDULER_HARQ_FIELDS, "num_attempts")
    }
    for name in ("sinr_buffer", "sinr_rows", "sinr_cols", "ack_nack"):
        source = getattr(link.harq, name)
        harq_fields[name] = torch.empty(0, dtype=source.dtype, device="cpu")
    staged_harq = dataclasses.replace(link.harq, **harq_fields)
    staged_traffic = dataclasses.replace(
        link.traffic,
        active_mask=_scheduler_host_copy(link.traffic.active_mask),
        file_size_remaining=_scheduler_host_copy(link.traffic.file_size_remaining),
        file_queues=(
            PayloadSchedulingWorkspace(link.traffic.file_queues)
            if isinstance(link.traffic.file_queues, FilePayloadState)
            else _scheduler_host_copy(link.traffic.file_queues)
        ),
        arrival_slot=torch.empty(0, dtype=link.traffic.arrival_slot.dtype, device="cpu"),
    )
    return dataclasses.replace(
        link,
        harq=staged_harq,
        traffic=staged_traffic,
        schedule=_scheduler_host_copy(link.schedule),
        tx_precoder=_scheduler_host_copy(link.tx_precoder),
        pf_average_tbs=_scheduler_host_copy(link.pf_average_tbs),
        olla_offsets=_scheduler_host_copy(link.olla_offsets),
        pf_delivered_window=None,
    )


def _commit_scheduler_workspace(link: LinkState, staged: LinkState, device: torch.device) -> None:
    """Transfer selected scheduling outputs before updating the owned state."""
    schedule = {
        field.name: move_tensors_to_device(getattr(staged.schedule, field.name), device)
        for field in dataclasses.fields(staged.schedule)
    }
    harq = {
        name: move_tensors_to_device(getattr(staged.harq, name), device)
        for name in _SCHEDULER_HARQ_FIELDS
    }
    outputs = {
        name: move_tensors_to_device(getattr(staged, name), device)
        for name in ("tx_precoder", "pf_average_tbs")
    }
    remaining = staged.traffic.file_size_remaining.to(device)
    payload_workspace = staged.traffic.file_queues
    if isinstance(payload_workspace, PayloadSchedulingWorkspace):
        payload_workspace.prepare_commit()()
    for name, value in schedule.items():
        setattr(link.schedule, name, value)
    for name, value in harq.items():
        setattr(link.harq, name, value)
    for name, value in outputs.items():
        setattr(link, name, value)
    link.traffic.file_size_remaining = remaining
    if not isinstance(payload_workspace, PayloadSchedulingWorkspace):
        link.traffic.file_queues = payload_workspace


@contextmanager
def cpu_offloaded_scheduler(
    link: LinkState, p: SimParams
) -> Generator[tuple[LinkState, SimParams]]:
    """Stage scheduling when tracking packet payload or offloading CUDA to CPU.

    Args:
        link: Link state receiving staged outputs after scheduling and transfers
            succeed; receiver SINR history remains in the owned state.
        p: Simulation parameters whose runtime and PHY tables are read without
            changing the original parameters.

    Yields:
        Pair of link state and parameters used by the scheduler. CUDA runs and
        CPU runs with packet payload tracking use a private CPU workspace with
        the original real precision. Scheduling fields and payload assignments
        are committed on normal exit. Other CPU runs use the original pair.
    """
    if p.runtime.device.type != "cuda" and not isinstance(
        link.traffic.file_queues, FilePayloadState
    ):
        yield link, p
        return

    staged_p = p
    if p.runtime.device.type == "cuda":
        staged_p = copy.copy(p)
        staged_p.runtime = RuntimeContext(device="cpu", dtype=p.runtime.real_dtype)
        staged_p.phy = _move_phy_to_cpu(p.phy) if p.phy is not None else None
    staged = _stage_scheduler_link(link)
    yield staged, staged_p
    _commit_scheduler_workspace(link, staged, p.runtime.device)
