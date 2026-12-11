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

"""Explicit tensor state shared by prepared eager and CUDA graphs."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import torch


@dataclass(frozen=True, slots=True)
class TensorStateSnapshot:
    generation: int
    values: Mapping[str, torch.Tensor]


class PersistentTensorState:
    """Fixed-address mutable tensors with transactional snapshot/restore."""

    def __init__(self, values: Mapping[str, torch.Tensor]) -> None:
        if not values or any(not name for name in values):
            raise ValueError("persistent tensor state requires named tensors")
        self._values = dict(values)
        self._pointers = {name: value.data_ptr() for name, value in values.items()}
        self._generation = 0

    def tensor(self, name: str) -> torch.Tensor:
        return self._values[name]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._values)

    @property
    def generation(self) -> int:
        return self._generation

    def validate_pointers(self) -> None:
        if any(
            self._values[name].data_ptr() != pointer
            for name, pointer in self._pointers.items()
        ):
            raise RuntimeError("persistent state pointer changed")

    def snapshot(self) -> TensorStateSnapshot:
        self.validate_pointers()
        return TensorStateSnapshot(
            self._generation,
            MappingProxyType(
                {name: value.detach().clone() for name, value in self._values.items()}
            ),
        )

    def restore(self, snapshot: TensorStateSnapshot) -> None:
        if tuple(snapshot.values) != tuple(self._values):
            raise ValueError("persistent state layout changed")
        for name, value in snapshot.values.items():
            target = self._values[name]
            if target.shape != value.shape or target.dtype != value.dtype:
                raise ValueError("persistent state tensor specification changed")
            target.copy_(value)
        self._generation = snapshot.generation
        self.validate_pointers()

    def commit(self) -> None:
        self.validate_pointers()
        self._generation += 1


def standard_channel_state(
    device: torch.device | str,
    *,
    include_harq: bool = False,
    harq_shape: tuple[int, ...] = (0,),
) -> PersistentTensorState:
    """Create the fixed scalar state contract used by channel graphs."""

    target = torch.device(device)
    values = {
        "threefry_counter": torch.zeros(2, dtype=torch.int64, device=target),
        "threefry_offset": torch.zeros((), dtype=torch.int64, device=target),
        "fading_position": torch.zeros((), dtype=torch.int64, device=target),
        "fir_history_position": torch.zeros((), dtype=torch.int64, device=target),
        "delay_position": torch.zeros((), dtype=torch.int64, device=target),
        "cfo_phase": torch.zeros((), dtype=torch.float64, device=target),
        "frame_index": torch.zeros((), dtype=torch.int64, device=target),
        "slot_index": torch.zeros((), dtype=torch.int64, device=target),
        "opportunity_index": torch.zeros((), dtype=torch.int64, device=target),
    }
    if include_harq:
        values["harq_buffer"] = torch.zeros(
            harq_shape, dtype=torch.float32, device=target
        )
        values["harq_rv"] = torch.zeros((), dtype=torch.int64, device=target)
    return PersistentTensorState(values)


__all__ = ["PersistentTensorState", "TensorStateSnapshot", "standard_channel_state"]
