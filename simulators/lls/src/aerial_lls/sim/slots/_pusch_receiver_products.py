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

"""Private PUSCH stage products borrowing the receiver's existing storage.

Frozen fields preserve the grouping, not the mutability of arrays or lists.
Their producers retain responsibility for snapshot and correction ordering.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

_PuschArray = np.ndarray | torch.Tensor
_PuschArraySeries = Sequence[_PuschArray] | _PuschArray
_PuschSymbols = Sequence[int] | np.ndarray


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschGridLayout:
    subcarrier_count: int
    prb_count: int
    start_prb_one_based: int
    aggregate_layer_count: int
    dmrs_symbols: _PuschSymbols
    dmrs_groups: Sequence[_PuschSymbols]


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschChannelProducts:
    estimates: _PuschArraySeries
    saved_estimates: _PuschArraySeries
    delay_mean_microseconds: _PuschArray | float
    delay_spread_microseconds: _PuschArray | float
    debug: Any


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschNoiseProducts:
    covariance: _PuschArray
    variance: _PuschArray
    variance_per_dmrs: _PuschArray


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschSynchronizationProducts:
    cfo_hz: _PuschArray
    cfo_phase: _PuschArray  # CFO in cycles per OFDM symbol; rotations apply 2π.
    cfo_rotation: _PuschArray
    timing: _PuschArray  # Delay × subcarrier spacing; cycles per subcarrier step.
    timing_microseconds: _PuschArray
    symbol_cfo_trajectory: _PuschArray | None  # Per-symbol CFO in cycles per symbol.


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschEqualizerOptions:
    tdi_mode: int
    additional_dmrs_position: int
    irc_enabled: bool
    torch_frontend: bool
    subslot_option: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschEqualizerTraces:
    coefficients: list[_PuschArray]
    residuals: list[_PuschArray]
    dmrs_weights: list[_PuschArray]


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschEqualizationProducts:
    weights: _PuschArraySeries
    residual_error: _PuschArray
    symbols: _PuschArray
    dmrs_weights: list[_PuschArray]
