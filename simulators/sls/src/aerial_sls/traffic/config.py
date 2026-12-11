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

"""Public traffic configuration."""

import math
from dataclasses import dataclass

from ..shared._validation import require_int_at_least

__all__ = ["Traffic"]


@dataclass(frozen=True)
class Traffic:
    """Configure full-buffer traffic or queued packets with Poisson arrival times.

    Args:
        model: ``"full_buffer"`` for continuously available data or
            ``"nfb"`` for queued packets with Poisson arrival times.
        arrival_lambda: Positive finite Poisson arrival rate in packets/s per UE;
            defaults to 50, giving a mean inter-arrival time of 20 ms. Each UE
            has an independent stream. Unused in full-buffer mode.
        file_size_bytes: Positive integer payload length in bytes, shared by
            every NFB packet across all UEs; defaults to 5,120 bytes (5 KiB).
            Unused in full-buffer mode. The simulator does not add protocol headers.

    Raises:
        ValueError: The model, arrival rate or packet size is invalid.
    """

    model: str = "full_buffer"
    """Offered-load model: ``"full_buffer"`` or ``"nfb"``."""
    arrival_lambda: float = 50.0
    """NFB Poisson arrival rate in packets/s per UE; 50 gives a 20-ms mean interval."""
    file_size_bytes: int = 5_120
    """Payload length in bytes for every NFB packet, shared across all UEs."""

    def __post_init__(self) -> None:  # noqa: D105
        if self.model not in {"full_buffer", "nfb"}:
            raise ValueError(f"model must be 'full_buffer' or 'nfb', got {self.model!r}")
        if not math.isfinite(self.arrival_lambda) or self.arrival_lambda <= 0:
            raise ValueError(f"arrival_lambda must be finite and > 0, got {self.arrival_lambda!r}")
        require_int_at_least("file_size_bytes", self.file_size_bytes, 1)
