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

"""Device selection and backend capability contracts.

The numerical model is implemented with device-generic Torch operations.  This
module owns the small set of capabilities that genuinely differ between CPU
and CUDA so channel code does not infer them from device strings ad hoc.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class DeviceBackendCapabilities:
    """Execution facilities available on one resolved Torch device."""

    device: torch.device
    asynchronous: bool
    streams: bool
    graphs: bool
    device_timing: bool

    @classmethod
    def for_device(cls, device: torch.device | str) -> "DeviceBackendCapabilities":
        target = torch.device(device)
        is_cuda = target.type == "cuda"
        return cls(
            device=target,
            asynchronous=is_cuda,
            streams=is_cuda,
            graphs=is_cuda,
            device_timing=is_cuda,
        )


def resolve_execution_device(
    device: torch.device | str | None = None,
    *,
    require_available: bool = True,
) -> torch.device:
    """Resolve ``auto`` to CUDA when available and CPU otherwise.

    Explicit CPU selection never probes or initializes a CUDA context.  An
    explicit CUDA request remains fail-closed when CUDA is unavailable.
    """

    raw = "auto" if device is None else str(device).strip()
    if not raw or raw.lower() == "auto":
        raw = "cuda:0" if torch.cuda.is_available() else "cpu"
    target = torch.device(raw)
    if target.type != "cuda":
        return target
    if require_available:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {target} was requested, but CUDA is unavailable "
                "to this process"
            )
        count = torch.cuda.device_count()
        if target.index is not None and not 0 <= target.index < count:
            raise ValueError(
                f"CUDA device index {target.index} is outside the available "
                f"range 0..{count - 1}"
            )
    return target


__all__ = ["DeviceBackendCapabilities", "resolve_execution_device"]
