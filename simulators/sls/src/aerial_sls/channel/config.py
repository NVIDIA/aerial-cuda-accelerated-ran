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

"""The user-facing ``channel`` config block."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..shared._validation import require_int_at_least

__all__ = ["DEFAULT_BACKEND", "Channel"]

DEFAULT_BACKEND = "auto"


def _default_backend() -> str:
    return DEFAULT_BACKEND


@dataclass(frozen=True)
class Channel:
    """User-facing channel config block."""

    backend: str = field(default_factory=_default_backend)
    """Channel implementation: ``"gpu3gpp"``, ``"native"``, or ``"auto"``."""
    model: str = "UMa"
    """Propagation scenario, currently ``"UMa"``."""
    release: int = 19
    """TR 38.901 UMa table release used by the native backend: 19 (V19.2.0, as gpu3gpp) or 18."""
    coherence_slots: int = 1
    """Number of slots for which one channel realization remains coherent."""
    freq_granularity: str = "subcarrier"
    """Channel frequency resolution: ``"subcarrier"``, ``"prb"``, or ``"prbg"``."""
    rbs_per_prbg: int | None = None
    """PRBG size in RBs, or ``None`` to use the scheduler allocation size."""

    def __post_init__(self) -> None:  # noqa: D105
        if self.backend not in {"auto", "native", "gpu3gpp"}:
            raise ValueError(f"backend must be 'auto', 'native' or 'gpu3gpp', got {self.backend!r}")
        require_int_at_least("coherence_slots", self.coherence_slots, 1)
        if self.release not in {18, 19}:
            raise ValueError(f"release must be 18 or 19, got {self.release!r}")
        if self.freq_granularity not in {"subcarrier", "prb", "prbg"}:
            raise ValueError(
                "freq_granularity must be 'subcarrier', 'prb' or 'prbg', "
                f"got {self.freq_granularity!r}"
            )
        if self.rbs_per_prbg is not None and self.rbs_per_prbg < 1:
            raise ValueError(f"rbs_per_prbg must be >= 1 or None, got {self.rbs_per_prbg!r}")
