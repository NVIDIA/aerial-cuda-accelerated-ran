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

"""Public PRACH UE transmitter boundary."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from aerial_lls.prach.tables import PrachDerivedConfig, PrachTables

from .config import PrachCarrierConfig, PrachOccasionConfig
from .sequence import generate_prach_grid
from .waveform import (
    PrachTimeWaveform,
    place_preamble_in_slots,
    prach_frequency_to_time,
)


@dataclass(frozen=True, slots=True)
class PrachUeTransmitResult:
    ue_index: int
    occasion_index: int
    frequency_grid: torch.Tensor
    time_preamble: PrachTimeWaveform
    root_index: int
    cyclic_shift: int
    stored_repetitions: int
    preamble_index: int


def transmit_prach(
    occasion: PrachOccasionConfig,
    derived: PrachDerivedConfig,
    tables: PrachTables,
    carrier: PrachCarrierConfig,
    *,
    ue_index: int,
    occasion_index: int,
    slot_count: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[PrachUeTransmitResult, torch.Tensor]:
    """Generate one UE preamble and its time-domain slot placement."""

    ue_occasion = replace(
        occasion,
        preamble_index=(occasion.preamble_index + ue_index * 3) % 64,
    )
    frequency, root, shift, stored_repetitions = generate_prach_grid(
        derived, ue_occasion, tables, device=device, dtype=dtype
    )
    preamble = prach_frequency_to_time(frequency[: derived.l_ra, 0], derived, carrier)
    local = place_preamble_in_slots(preamble, carrier, slot_count=slot_count)
    return (
        PrachUeTransmitResult(
            ue_index=ue_index,
            occasion_index=occasion_index,
            frequency_grid=frequency,
            time_preamble=preamble,
            root_index=root,
            cyclic_shift=shift,
            stored_repetitions=stored_repetitions,
            preamble_index=ue_occasion.preamble_index,
        ),
        local,
    )


__all__ = ["PrachUeTransmitResult", "transmit_prach"]
