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

"""Phase-3 fail-closed execution identity."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch

from .batch import BatchLayout
from .signature import PlanSignature


@dataclass(frozen=True, slots=True)
class ExecutionSignature:
    plan: PlanSignature
    device: str
    compute_capability: tuple[int, int] | None
    workspace_version: str
    batch_layout: BatchLayout
    stream_assignment: tuple[tuple[str, str], ...]
    rng_schedule: tuple[str, ...]
    trace_storage: tuple[str, ...]
    implementation_version: str = "lls.phase3.v1"

    @classmethod
    def create(
        cls,
        plan: PlanSignature,
        *,
        device: torch.device | str,
        batch_layout: BatchLayout | None = None,
        workspace_version: str = "arena.v1",
        stream_assignment: tuple[tuple[str, str], ...] = (),
        rng_schedule: tuple[str, ...] = (),
        trace_storage: tuple[str, ...] = (),
        implementation_version: str = "lls.phase3.v1",
    ) -> "ExecutionSignature":
        target = torch.device(device)
        capability = (
            tuple(int(value) for value in torch.cuda.get_device_capability(target))
            if target.type == "cuda"
            else None
        )
        return cls(
            plan=plan,
            device=str(target),
            compute_capability=capability,
            workspace_version=workspace_version,
            batch_layout=batch_layout or BatchLayout.serial(),
            stream_assignment=stream_assignment,
            rng_schedule=rng_schedule,
            trace_storage=trace_storage,
            implementation_version=implementation_version,
        )

    @property
    def cache_key(self) -> str:
        payload = {
            "plan": self.plan.cache_key,
            "device": self.device,
            "capability": self.compute_capability,
            "workspace": self.workspace_version,
            "batch": self.batch_layout.to_dict(),
            "streams": self.stream_assignment,
            "rng": self.rng_schedule,
            "trace": self.trace_storage,
            "implementation": self.implementation_version,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


__all__ = ["ExecutionSignature"]
