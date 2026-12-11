#!/usr/bin/env python3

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

"""Shared timing statistics for the text and customer-style KPI reports."""

import math
from collections import deque
from typing import Iterable, Optional, Sequence

TOL = 0.5


def stats(values: Sequence[float]) -> Optional[tuple]:
    if not values:
        return None
    count = len(values)
    mean = sum(values) / count
    stddev = math.sqrt(sum((value - mean) ** 2 for value in values) / count)
    absolute = sorted(abs(value) for value in values)
    p99 = absolute[min(count - 1, int(0.99 * count))]
    return (
        count,
        min(values),
        max(values),
        mean,
        stddev,
        max(values) - min(values),
        p99,
        absolute[-1],
    )


def mtie(values: Sequence[float], timestamps: Sequence[float],
         tau: float) -> Optional[float]:
    """Maximum peak-to-peak time error in any timestamp window of length tau."""
    if not values or timestamps[-1] - timestamps[0] < tau - TOL:
        return None
    best, end = 0.0, 0
    for start in range(len(values)):
        if timestamps[start] + tau - TOL > timestamps[-1]:
            break
        end = max(end, start)
        while (
            end + 1 < len(values)
            and timestamps[end + 1] - timestamps[start] <= tau + TOL
        ):
            end += 1
        window = values[start:end + 1]
        best = max(best, max(window) - min(window))
    return best


def logarithmic_taus(maximum: int) -> list[int]:
    """Return 1/2/3/5 decade points through maximum seconds."""
    if maximum < 1:
        return []
    values, decade = set(), 1
    while decade <= maximum:
        for multiplier in (1, 2, 3, 5):
            value = multiplier * decade
            if value <= maximum:
                values.add(value)
        decade *= 10
    return sorted(values)


def _sliding_peak_to_peak(values: Sequence[float], width: int) -> float:
    maxima: deque[int] = deque()
    minima: deque[int] = deque()
    best = 0.0
    for index, value in enumerate(values):
        while maxima and values[maxima[-1]] <= value:
            maxima.pop()
        while minima and values[minima[-1]] >= value:
            minima.pop()
        maxima.append(index)
        minima.append(index)
        first = index - width + 1
        while maxima and maxima[0] < first:
            maxima.popleft()
        while minima and minima[0] < first:
            minima.popleft()
        if first >= 0:
            best = max(best, values[maxima[0]] - values[minima[0]])
    return best


def mtie_curve(values: Sequence[float], taus: Iterable[int]) -> list[tuple[int, float]]:
    """MTIE curve for a contiguous one-Hz phase/time-error series."""
    result = []
    for tau in taus:
        width = tau + 1
        if width <= len(values):
            result.append((tau, _sliding_peak_to_peak(values, width)))
    return result


def tdev_curve(values: Sequence[float], taus: Iterable[int]) -> list[tuple[int, float]]:
    """TDEV for a contiguous one-Hz phase series, returned in input units.

    This is the standard modified-Allan time-deviation estimator:
      TDEV² = sum((sum_j (x[i+j+2m] - 2x[i+j+m] + x[i+j]))²)
                / (6 m² (N - 3m + 1))
    where m=tau for one-Hz samples.
    """
    count = len(values)
    result = []
    for tau in taus:
        windows = count - 3 * tau + 1
        if tau < 1 or windows < 1:
            continue
        second_difference = [
            values[index + 2 * tau]
            - 2 * values[index + tau]
            + values[index]
            for index in range(count - 2 * tau)
        ]
        prefix = [0.0]
        for value in second_difference:
            prefix.append(prefix[-1] + value)
        total = 0.0
        for start in range(windows):
            accumulated = prefix[start + tau] - prefix[start]
            total += accumulated * accumulated
        result.append((tau, math.sqrt(total / (6 * tau * tau * windows))))
    return result
