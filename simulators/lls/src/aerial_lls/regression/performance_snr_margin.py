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

"""Shared LLS SNR-versus-error-rate margin reporting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class SnrMarginResult:
    case: int
    metric: str
    required_rate: float
    required_snr: float
    measured_rate: float
    interpolated_snr: float | None
    margin: float | None


def resolve_margin_target(
    snr_db_margin: float | None = None,
    snr_margin_tber: float | None = None,
) -> float | None:
    if (
        snr_db_margin is not None
        and snr_margin_tber is not None
        and float(snr_db_margin) != float(snr_margin_tber)
    ):
        raise ValueError(
            "--snr-db-margin and --snr-margin-tber specify different target rates"
        )
    return snr_db_margin if snr_db_margin is not None else snr_margin_tber


def validate_margin_request(
    target: float | None,
    offsets: list[float] | tuple[float, ...],
) -> float | None:
    if target is None:
        return None
    if isinstance(target, bool):
        raise ValueError("SNR dB margin target must be a number between 0 and 1")
    numeric_target = float(target)
    if not np.isfinite(numeric_target) or not 0.0 < numeric_target < 1.0:
        raise ValueError("SNR dB margin target must be a number between 0 and 1")
    numeric_offsets = np.asarray(offsets, dtype=np.float64)
    if not np.all(np.isfinite(numeric_offsets)):
        raise ValueError("SNR dB margin reporting requires finite SNR offsets")
    if np.any(np.isclose(numeric_offsets, 1000.0, rtol=0.0, atol=1e-12)):
        raise ValueError(
            "SNR dB margin reporting cannot include the TV-generation offset 1000"
        )
    if np.unique(numeric_offsets).size < 2:
        raise ValueError(
            "SNR dB margin reporting requires at least two distinct SNR offsets"
        )
    if np.count_nonzero(np.isclose(numeric_offsets, 0.0, rtol=0.0, atol=1e-12)) != 1:
        raise ValueError("SNR dB margin reporting requires exactly one zero SNR offset")
    return numeric_target


def isotonic_nonincreasing(
    values: list[float] | tuple[float, ...],
) -> NDArray[np.float64]:
    blocks: list[list[float | int]] = []
    for index, value in enumerate(np.asarray(values, dtype=np.float64)):
        blocks.append([index, index + 1, float(value), 1])
        while len(blocks) >= 2 and blocks[-2][2] < blocks[-1][2]:
            right = blocks.pop()
            left = blocks.pop()
            weight = int(left[3]) + int(right[3])
            mean = (
                float(left[2]) * int(left[3]) + float(right[2]) * int(right[3])
            ) / weight
            blocks.append([int(left[0]), int(right[1]), mean, weight])
    fitted = np.empty(len(values), dtype=np.float64)
    for start, stop, mean, _weight in blocks:
        fitted[int(start) : int(stop)] = float(mean)
    return fitted


def interpolate_target_snr(
    snrs: list[float] | tuple[float, ...],
    rates: list[float] | tuple[float, ...],
    target: float,
) -> float | None:
    order = np.argsort(snrs)
    x = np.asarray(snrs, dtype=np.float64)[order]
    y = np.asarray(rates, dtype=np.float64)[order]
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2 or np.unique(x).size < 2:
        return None
    unique_x, inverse = np.unique(x, return_inverse=True)
    if unique_x.size != x.size:
        sums = np.zeros(unique_x.size, dtype=np.float64)
        counts = np.zeros(unique_x.size, dtype=np.int64)
        np.add.at(sums, inverse, y)
        np.add.at(counts, inverse, 1)
        x, y = unique_x, sums / counts
    y = isotonic_nonincreasing(y.tolist())
    at_target = np.flatnonzero(np.isclose(y, target, rtol=0.0, atol=1e-12))
    if at_target.size:
        return float(x[int(at_target[0])])
    below = np.flatnonzero(y < target)
    if below.size == 0 or below[0] == 0:
        return None
    right = int(below[0])
    left = right - 1
    if not y[left] > target:
        return None
    fraction = (target - y[left]) / (y[right] - y[left])
    return float(x[left] + fraction * (x[right] - x[left]))


def margin_result(
    case: int,
    metric: str,
    required_rate: float,
    required_snr: float,
    offsets: list[float],
    rates: list[float],
) -> SnrMarginResult:
    zero_index = next(
        index for index, value in enumerate(offsets) if abs(value) <= 1e-12
    )
    snrs = [required_snr + offset for offset in offsets]
    interpolated = interpolate_target_snr(snrs, rates, required_rate)
    return SnrMarginResult(
        case=case,
        metric=metric,
        required_rate=required_rate,
        required_snr=required_snr,
        measured_rate=rates[zero_index],
        interpolated_snr=interpolated,
        margin=None if interpolated is None else required_snr - interpolated,
    )


def print_margin_report(results: list[SnrMarginResult], mode: int) -> None:
    print(f"PUSCH mode-{int(mode)} SNR margin report (dB):")
    print(
        "TC    Metric       Target rate  Required SNR (dB)  "
        "Measured rate @ Required SNR  Interpolated SNR (dB)  Margin (dB)"
    )
    print(
        "----  -----------  -----------  -----------------  "
        "----------------------------  ---------------------  -----------"
    )
    for result in results:
        interpolated = (
            "N/A"
            if result.interpolated_snr is None
            else f"{result.interpolated_snr:.3f}"
        )
        margin = "N/A" if result.margin is None else f"{result.margin:+.3f}"
        print(
            f"{result.case:4d}  {result.metric:>11}  "
            f"{result.required_rate:11.3g}  {result.required_snr:17.3f}  "
            f"{result.measured_rate:28.3g}  {interpolated:>21}  "
            f"{margin:>11}"
        )
    print("Positive margin means the target rate is reached below the required SNR.")
    print(
        "Interpolation uses a monotonic fit; N/A means the SNR sweep did not "
        "bracket the target.\n"
    )


__all__ = [
    "SnrMarginResult",
    "interpolate_target_snr",
    "isotonic_nonincreasing",
    "margin_result",
    "print_margin_report",
    "resolve_margin_target",
    "validate_margin_request",
]
