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

"""Raw-count reconstruction, interpolation and stable EESM/TB prediction."""

import bisect
import math
from collections.abc import Sequence
from itertools import pairwise


def reconstruct_curve(
    snr_db: Sequence[float], n_errors: Sequence[int], n_trials: Sequence[int]
) -> tuple[float, ...]:
    snr, errors, trials = tuple(snr_db), tuple(n_errors), tuple(n_trials)
    if not snr or len(snr) != len(errors) or len(snr) != len(trials):
        raise ValueError("curve arrays must have equal nonzero length")
    if any(not math.isfinite(s) for s in snr) or any(a >= b for a, b in pairwise(snr)):
        raise ValueError("SNR support must be finite and strictly increasing")
    blocks = []
    for index, (error, trial) in enumerate(zip(errors, trials, strict=True)):
        if type(error) is not int or type(trial) is not int:
            raise TypeError("counts must be built-in integers")
        if trial <= 0 or not 0 <= error <= trial:
            raise ValueError("counts must satisfy 0 <= errors <= positive trials")
        # Trial weights are intentional: do not substitute trial+1 posterior weights.
        blocks.append([index, index + 1, trial, trial * (error + 0.5) / (trial + 1)])
        while len(blocks) > 1:
            left, right = blocks[-2:]
            if left[3] / left[2] >= right[3] / right[2]:
                break
            blocks[-2:] = [[left[0], right[1], left[2] + right[2], left[3] + right[3]]]
    result = [0.0] * len(snr)
    for start, stop, weight, total in blocks:
        result[start:stop] = [total / weight] * (stop - start)
    return tuple(result)


def interpolate_bler(
    snr_db: Sequence[float], bler: Sequence[float], query_snr_db: float
) -> float:
    snr, probabilities = tuple(snr_db), tuple(bler)
    query = float(query_snr_db)
    if not snr or len(snr) != len(probabilities):
        raise ValueError("SNR and BLER arrays must have equal nonzero length")
    if not math.isfinite(query) or any(not math.isfinite(s) for s in snr):
        raise ValueError("SNR values must be finite")
    if any(a >= b for a, b in pairwise(snr)):
        raise ValueError("SNR support must be strictly increasing")
    if any(not math.isfinite(p) or not 0 < p < 1 for p in probabilities):
        raise ValueError("interpolated BLER must lie strictly inside (0, 1)")
    if not snr[0] <= query <= snr[-1]:
        raise ValueError(
            "requested SNR is outside measured support; extrapolation is unsupported"
        )
    index = bisect.bisect_left(snr, query)
    if snr[index] == query:
        return probabilities[index]
    left = index - 1
    fraction = (query - snr[left]) / (snr[index] - snr[left])
    logits = [
        math.log(p) - math.log1p(-p)
        for p in (probabilities[left], probabilities[index])
    ]
    logit = logits[0] + fraction * (logits[1] - logits[0])
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1 + exponential)


def code_block_bler(bundle, key, snr_db: float) -> float:
    try:
        curve = bundle.curves[key]
    except KeyError as error:
        raise ValueError(
            "exact key absent or unqualified; fallback is unsupported"
        ) from error
    return interpolate_bler(curve.snr_db, curve.bler, snr_db)


def effective_sinr(sinr_linear: Sequence[float], beta_linear: float) -> float:
    values = tuple(float(v) for v in sinr_linear)
    beta = float(beta_linear)
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(
            "SINR must be a nonempty sequence of finite nonnegative linear values"
        )
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and strictly positive in linear units")
    minimum = min(values)
    total = math.fsum(math.exp(-(v - minimum) / beta) for v in values)
    return minimum + beta * (math.log(len(values)) - math.log(total))


def transport_bler(
    cb_bler: float | Sequence[float], code_blocks: int | None = None
) -> float:
    """Compose independent CB events, either homogeneous or heterogeneous."""
    if code_blocks is not None:
        if type(code_blocks) is not int or code_blocks <= 0:
            raise ValueError("code_blocks must be a strictly positive integer")
        value = float(cb_bler)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("CB BLER must be finite and in [0, 1]")
        if value == 1:
            return 1.0
        return -math.expm1(code_blocks * math.log1p(-value))
    values = tuple(float(v) for v in cb_bler)
    if not values or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("CB BLER must be a nonempty sequence in [0, 1]")
    if 1.0 in values:
        return 1.0
    return -math.expm1(math.fsum(math.log1p(-v) for v in values))
