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

"""Resolved common PRACH conversion units; values are borrowed without normalization."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class _PrachSampleTiming:
    start_seconds: float
    preamble_cp_units: float
    basic_time_unit_seconds: float
    sample_period_seconds: float
    useful_duration_units: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _PrachFrequencyLayout:
    fft_length: int
    sample_rate_ratio: float
    carrier_frequency_offset: float
    preamble_frequency_offset: int
    subcarrier_spacing_hz: float
    sequence_length: int
