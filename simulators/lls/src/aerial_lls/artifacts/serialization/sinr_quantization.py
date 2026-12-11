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

"""Scalar FAPI SINR quantization shared by typed and translated adapters."""

from collections.abc import Callable

import numpy as np


def _round_sinr(value: float, round_value: Callable[[float], int]) -> int:
    return max(-32767, round_value(value))


def quantize_post_eq_sinr(
    value: float,
    round_value: Callable[[float], int],
    *,
    direct_rounding: bool,
    ldpc_64tr_sweep: bool,
) -> int:
    """Preserve the opposite residual directions of ordinary and 64TR estimates."""
    resolution_db = 0.002
    half_step_guard_db = 1.8e-5
    value = float(value)
    if not np.isfinite(value):
        return 0 if np.isnan(value) else (32767 if value > 0 else -32767)
    if direct_rounding:
        return _round_sinr(value / resolution_db, round_value)
    magnitude = abs(value) / resolution_db
    half_step = np.floor(magnitude) + 0.5
    if (
        ldpc_64tr_sweep
        and half_step - half_step_guard_db / resolution_db <= magnitude < half_step
    ):
        magnitude = half_step
    elif half_step <= magnitude <= half_step + half_step_guard_db / resolution_db:
        magnitude = np.nextafter(half_step, 0.0)
    return _round_sinr(magnitude if value >= 0 else -magnitude, round_value)


def quantize_sinr(
    value: float,
    round_value: Callable[[float], int],
    *,
    direct_rounding: bool,
    lower_half_to_zero: bool,
) -> int:
    """Apply the raw-SINR half-step guard after allocation-specific bypasses."""
    resolution_db = 0.002
    half_step_guard_db = 1e-5
    value = float(value)
    if not np.isfinite(value):
        return 0 if np.isnan(value) else (32767 if value > 0 else -32767)
    if direct_rounding:
        return _round_sinr(value / resolution_db, round_value)
    magnitude = abs(value) / resolution_db
    half_step = np.floor(magnitude) + 0.5
    if (
        lower_half_to_zero
        and half_step - half_step_guard_db / resolution_db <= magnitude <= half_step
    ):
        magnitude = np.nextafter(half_step, 0.0)
    elif abs(magnitude - half_step) <= half_step_guard_db / resolution_db:
        magnitude = half_step
    return _round_sinr(magnitude if value >= 0 else -magnitude, round_value)


def quantize_sinr_ehq(
    value: float,
    round_value: Callable[[float], int],
    *,
    subslot_processing: bool,
    small_mimo: bool,
    direct_rounding: bool,
    lower_half_to_zero: bool,
) -> int:
    """Apply early-quality overrides before falling back to raw-SINR guards."""
    value = float(value)
    if np.isfinite(value):
        if subslot_processing:
            return _round_sinr(value / 0.002, round_value)
        if small_mimo:
            magnitude = abs(value) / 0.002
            half_step = np.floor(magnitude) + 0.5
            if half_step < magnitude <= half_step + 1e-5 / 0.002:
                magnitude = np.nextafter(half_step, 0.0)
                return _round_sinr(magnitude if value >= 0 else -magnitude, round_value)
    return quantize_sinr(
        value,
        round_value,
        direct_rounding=direct_rounding,
        lower_half_to_zero=lower_half_to_zero,
    )
