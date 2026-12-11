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

"""Borrowed SRS measurements and resolved batch coordinates for accumulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

_SrsArray = np.ndarray | torch.Tensor
_SrsEnergy = _SrsArray | float | np.floating


@dataclass(frozen=True, slots=True, kw_only=True)
class _SrsMeasurements:
    """Energy estimates retain the producer's existing debias and normalization."""

    per_prb_signal_energy: _SrsArray
    noise_energy: _SrsEnergy
    signal_energy: _SrsArray
    subcarrier_correlation: _SrsArray
    used_cyclic_shift_energy: _SrsArray
    unused_cyclic_shift_energy: _SrsEnergy


@dataclass(frozen=True, slots=True, kw_only=True)
class _SrsBatchLayout:
    receive_antenna_count: int
    prb_starts: list[int]
    hop_start_prb: int
    contiguous_prbs: bool
    batch_size: int
