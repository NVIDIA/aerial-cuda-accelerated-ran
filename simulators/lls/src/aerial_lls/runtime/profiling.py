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

"""Opt-in low-overhead JSONL profiling for LLS acceleration work."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

PROFILE_ENV = "LLS_PROFILE_JSONL"


def _synchronize_device(enabled: bool) -> None:
    """Synchronize an active CUDA lane before recording a timing boundary."""

    if not enabled or not os.environ.get(PROFILE_ENV):
        return
    from .numerical_policy import resolve_device

    if resolve_device(require_available=False).type != "cuda":
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def profile_start(*, synchronize_device: bool = False) -> tuple[float, float]:
    """Return wall and process CPU timestamps for a later profile event."""

    _synchronize_device(synchronize_device)
    return time.perf_counter(), time.process_time()


def record_profile_event(
    name: str,
    started: tuple[float, float],
    *,
    synchronize_device: bool = False,
    **metadata: Any,
) -> None:
    """Append one event atomically when ``LLS_PROFILE_JSONL`` is configured."""

    destination = os.environ.get(PROFILE_ENV)
    if not destination:
        return
    _synchronize_device(synchronize_device)
    wall_started, cpu_started = started
    payload = {
        "event": str(name),
        "wall_seconds": time.perf_counter() - wall_started,
        "cpu_seconds": time.process_time() - cpu_started,
        "pid": os.getpid(),
        **metadata,
    }
    encoded = (json.dumps(payload, sort_keys=True, default=str) + "\n").encode("utf-8")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(descriptor, encoded)
    finally:
        os.close(descriptor)


__all__ = ["PROFILE_ENV", "profile_start", "record_profile_event"]
