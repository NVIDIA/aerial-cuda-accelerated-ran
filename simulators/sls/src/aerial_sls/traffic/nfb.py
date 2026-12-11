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

"""Independent per-UE Poisson packet arrivals and ingestion into traffic queues."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from ..shared.rng import draw_device
from .arrivals import ArrivalSchedule, FileArrival, arrival_slots
from .payload import PayloadSchedulingWorkspace

if TYPE_CHECKING:
    from ..sim_params import SimParams
    from ..state import TrafficState


def ue_arrival(
    p: SimParams,
    *,
    generator: torch.Generator | None = None,
) -> ArrivalSchedule | None:
    """Generate independent Poisson packet arrivals for every UE in a run.

    Args:
        p: Parameters containing the traffic mode, number of UEs, Poisson rate
            in packets/s per UE, packet size in bits, slot duration in seconds
            and run length. Arrivals are independent of queued or in-flight packets.
        generator: Optional PyTorch generator for reproducible arrival draws.
            Otherwise, uses PyTorch's global CPU RNG.

    Returns:
        ArrivalSchedule containing all events, or ``None`` for full-buffer
        traffic, which allocates no event list and consumes no random draws.

    Raises:
        ValueError: NFB traffic parameters are invalid.
    """
    if not p.traffic_model:
        return None
    duration = p.num_slots * p.slot_duration
    if not math.isfinite(p.traffic_lambda) or p.traffic_lambda <= 0:
        raise ValueError("traffic_lambda must be finite and positive")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("run duration must be finite and positive")
    draw_dev = draw_device(generator)
    means = torch.full(
        (p.num_ues,),
        p.traffic_lambda * duration,
        dtype=p.runtime.real_dtype,
        device=draw_dev,
    )
    counts = torch.poisson(means, generator=generator).to(dtype=torch.long).tolist()
    times = []
    # Conditional on a Poisson count, ordered uniform times give the same arrival process.
    for count in counts:
        uniform = torch.rand(
            count, dtype=p.runtime.real_dtype, device=draw_dev, generator=generator
        ).tolist()
        times.append([min(value * duration, math.nextafter(duration, 0.0)) for value in uniform])
    return assign_arrivals(
        times,
        num_slots=p.num_slots,
        slot_duration=p.slot_duration,
        size_bits=p.traffic_size_file,
    )


def assign_arrivals(
    arrival_times: Sequence[Sequence[float]],
    *,
    num_slots: int,
    slot_duration: float,
    size_bits: int | float,
) -> ArrivalSchedule:
    """Build a packet-arrival schedule from per-UE times without losing ties.

    Args:
        arrival_times: One sequence per UE, in global UE order, of arrival times
            in seconds from run start. Each sequence is sorted independently.
        num_slots: Positive number of wall-clock slots.
        slot_duration: Positive slot duration in seconds.
        size_bits: Positive integer-valued payload length in bits for each packet.

    Returns:
        ArrivalSchedule with consecutive packet IDs in time/UE order. Slot
        ``s`` contains times in ``[s * slot_duration, (s + 1) * slot_duration)``.
        Packets become available at the next slot boundary, including that boundary
        itself. Packets unavailable before the run's end are excluded.

    Raises:
        ValueError: The slot count, slot duration, time or packet size is invalid.
    """
    _validate_arrival_parameters(num_slots, slot_duration, size_bits)
    duration = num_slots * slot_duration
    pending = []
    for ue, times in enumerate(arrival_times):
        if any(not math.isfinite(time) or time < 0 or time > duration for time in times):
            raise ValueError("arrival times must be finite and within the run")
        included = sorted(time for time in times if time < duration)
        for index, time in enumerate(included):
            slot, available = arrival_slots(time, slot_duration)
            if available < num_slots:
                pending.append((float(time), ue, index, slot, available))
    pending.sort()
    events = tuple(
        FileArrival(file_id, ue, time, slot, int(size_bits), available_slot=available)
        for file_id, (time, ue, _, slot, available) in enumerate(pending)
    )
    return ArrivalSchedule(events, num_slots)


def _validate_arrival_parameters(
    num_slots: int, slot_duration: float, size_bits: int | float
) -> None:
    """Validate the run dimensions and packet payload before assigning arrivals."""
    if isinstance(num_slots, bool) or not isinstance(num_slots, int) or num_slots < 1:
        raise ValueError("num_slots must be a positive integer")
    if not math.isfinite(slot_duration) or slot_duration <= 0:
        raise ValueError("slot_duration must be finite and positive")
    if (
        isinstance(size_bits, bool)
        or not math.isfinite(size_bits)
        or size_bits <= 0
        or int(size_bits) != size_bits
    ):
        raise ValueError("size_bits must be a positive integer-valued payload length")


def detect_active_ues_nfb(
    traffic: TrafficState,
    p: SimParams,
    slot: int,
    arrivals: ArrivalSchedule,
) -> torch.Tensor:
    """Append a slot's packets and refresh the scheduler's demand view.

    Args:
        traffic: Per-link traffic state; packet queues own the NFB backlog.
        p: Parameters supplying the total number of global UEs.
        slot: Zero-based wall-clock slot; each slot must be processed once.
        arrivals: Complete immutable packet-arrival schedule for the run.

    Returns:
        Real zero tensor shaped ``(UE,)``, retaining the existing unused
        weak-interference placeholder in linear units.

    Raises:
        RuntimeError: NFB traffic has no initialized packet queues.
        ValueError: Arrival slots are skipped/repeated or a UE is out of range.
    """
    if traffic.file_queues is None:
        raise RuntimeError("NFB traffic requires initialized packet queues")
    queues = traffic.file_queues
    assert not isinstance(queues, PayloadSchedulingWorkspace)
    changed = queues.ingest(arrivals, slot)
    for ue in changed:
        if not bool(traffic.active_mask[ue]):
            traffic.arrival_slot[ue] = slot + 1
        traffic.active_mask[ue] = True
        traffic.file_size_remaining[ue] = traffic.file_queues.queued_bits(ue)
    return torch.zeros(p.num_ues, dtype=p.runtime.real_dtype, device=p.runtime.device)
