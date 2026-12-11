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

"""Construct AWGN code-BLER curves from measured counts and resolve curve keys."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

from .table_loader import AwgnCurveKey, RawAwgnCurve

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .table_loader import PhyAbstractionBundle


@dataclass(frozen=True, slots=True)
class KeyResolution:
    """Observable result of exact-first curve-key lookup.

    Attributes:
        requested: Original five-field curve key.
        selected: Exact or fallback key, or ``None`` for an unsupported family.
        policy: ``"exact"``, ``"lower_cbs"``, ``"nearest_cbs"``, or ``"unsupported"``.
        supported: Whether a runtime curve was selected.
        absolute_cbs_gap: Absolute CBS difference in bits, or ``None`` if unsupported.
        relative_cbs_gap: Absolute gap divided by requested CBS, or ``None``
            if unsupported.
    """

    requested: AwgnCurveKey
    selected: AwgnCurveKey | None
    policy: Literal["exact", "lower_cbs", "nearest_cbs", "unsupported"]
    supported: bool
    absolute_cbs_gap: int | None
    relative_cbs_gap: float | None


def jeffreys_probability(n_errors: int, n_trials: int) -> float:
    """Return the Jeffreys posterior-mean estimate for binomial counts.

    Args:
        n_errors: Number of failed code-block decodes, as a built-in integer.
        n_trials: Positive number of decode trials, as a built-in integer.

    Returns:
        Dimensionless error probability ``(n_errors + 0.5) / (n_trials + 1)``,
        strictly between zero and one, including at zero or all errors.

    Raises:
        TypeError: If either count is not a built-in integer, including booleans.
        ValueError: If trials are nonpositive or errors are outside ``[0, n_trials]``.
    """
    if type(n_errors) is not int or type(n_trials) is not int:
        raise TypeError("counts must be built-in integers")
    if n_trials <= 0 or n_errors < 0 or n_errors > n_trials:
        raise ValueError("counts must satisfy 0 <= errors <= positive trials")
    return (n_errors + 0.5) / (n_trials + 1.0)


def count_weighted_isotonic_decreasing(
    values: Sequence[float], weights: Sequence[int | float]
) -> tuple[float, ...]:
    """Fit a non-increasing sequence with weighted least-squares PAVA.

    Args:
        values: Nonempty sequence of finite observations in support order.
        weights: Finite positive weights, one per observation; curve
            reconstruction uses the measured trial counts.

    Returns:
        Tuple of fitted values in the original order and with the same length.
        Adjacent observations that violate monotonicity share a weighted mean.

    Raises:
        ValueError: If inputs are empty, lengths differ, values are nonfinite,
            or weights are nonfinite or nonpositive.
    """
    if not values or len(values) != len(weights):
        raise ValueError("values and weights must have the same nonzero length")
    blocks: list[list[float | int]] = []
    for index, (source_value, source_weight) in enumerate(zip(values, weights, strict=True)):
        value = float(source_value)
        weight = float(source_weight)
        if not math.isfinite(value):
            raise ValueError("isotonic values must be finite")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("isotonic weights must be finite and positive")
        blocks.append([index, index + 1, weight, weight * value])
        while len(blocks) >= 2:
            previous, current = blocks[-2:]
            previous_mean = float(previous[3]) / float(previous[2])
            current_mean = float(current[3]) / float(current[2])
            if previous_mean >= current_mean:
                break
            blocks[-2:] = [
                [
                    int(previous[0]),
                    int(current[1]),
                    float(previous[2]) + float(current[2]),
                    float(previous[3]) + float(current[3]),
                ]
            ]
    fitted = [0.0] * len(values)
    for start, stop, weight, weighted_value in blocks:
        mean = float(weighted_value) / float(weight)
        fitted[int(start) : int(stop)] = [mean] * (int(stop) - int(start))
    return tuple(fitted)


def reconstruct_curve(
    snr_db: Sequence[float], n_errors: Sequence[int], n_trials: Sequence[int]
) -> tuple[float, ...]:
    """Reconstruct one monotone Jeffreys curve from measured counts.

    Args:
        snr_db: Nonempty, finite, strictly increasing measured SNR support in dB.
        n_errors: Built-in integer failure counts, one per SNR point.
        n_trials: Positive built-in integer trial counts, one per SNR point,
            with each error count in ``[0, n_trials]``.

    Returns:
        Tuple of non-increasing code-block error probabilities, one per input
        SNR point, using Jeffreys estimates and trial-weighted PAVA.
        The measured support is preserved without adding synthetic points.

    Raises:
        TypeError: If a count is not a built-in integer, including booleans.
        ValueError: If arrays are empty or unequal in length, SNR support is
            nonfinite or not strictly increasing, or counts are invalid.
    """
    snr = tuple(float(value) for value in snr_db)
    errors = tuple(n_errors)
    trials = tuple(n_trials)
    if not snr or not (len(snr) == len(errors) == len(trials)):
        raise ValueError("SNR, error, and trial arrays must have equal nonzero length")
    if any(not math.isfinite(value) for value in snr):
        raise ValueError("SNR support must be finite")
    if any(left >= right for left, right in pairwise(snr)):
        raise ValueError("SNR support must be strictly increasing")
    estimates = tuple(
        jeffreys_probability(error, trial) for error, trial in zip(errors, trials, strict=True)
    )
    return count_weighted_isotonic_decreasing(estimates, trials)


def reconstruct_raw_curve(curve: RawAwgnCurve) -> tuple[float, ...]:
    """Reconstruct a parsed raw curve without changing its support.

    Args:
        curve: Parsed AWGN record containing measured SNRs in dB and integer
            decode-error and trial counts.

    Returns:
        Tuple of monotone code-block error probabilities aligned with
        ``curve.snr_db``; the record and its key are unchanged.

    Raises:
        TypeError: If a measured count is not a built-in integer.
        ValueError: If the record has invalid support, array lengths, or counts.
    """
    return reconstruct_curve(curve.snr_db, curve.n_errors, curve.n_trials)


def resolve_curve_key(
    requested: AwgnCurveKey,
    bundle: PhyAbstractionBundle,
) -> KeyResolution:
    """Resolve an exact key, then a warned CBS-only fallback within its key family.

    Args:
        requested: Five-field curve identity using zero-based MCS and a positive
            segmented code-block size (CBS) in bits, before filler bits.
        bundle: Loaded measurement bundle whose runtime keys are eligible for
            selection; stored validation-only curves are excluded.

    Returns:
        Resolution with the requested and selected keys, lookup policy, support
        flag, absolute CBS gap in bits, and gap divided by the requested CBS.
        Exact matches have zero gaps. Fallback chooses the largest lower CBS,
        or the nearest CBS if no lower one exists, without changing the table,
        MCS, layer count, or base graph. An absent family returns unsupported
        with no selected key or gaps. Each fallback emits a ``RuntimeWarning``.
    """
    if requested in bundle.runtime_keys:
        return KeyResolution(requested, requested, "exact", True, 0, 0.0)
    candidates = tuple(
        key
        for key in bundle.runtime_keys
        if (
            key.mcs_table,
            key.mcs,
            key.layers,
            key.base_graph,
        )
        == (
            requested.mcs_table,
            requested.mcs,
            requested.layers,
            requested.base_graph,
        )
    )
    if candidates:
        lower = tuple(key for key in candidates if key.cbs <= requested.cbs)
        if lower:
            selected = max(lower, key=lambda key: key.cbs)
            policy: Literal["lower_cbs", "nearest_cbs"] = "lower_cbs"
        else:
            selected = min(candidates, key=lambda key: (abs(key.cbs - requested.cbs), key.cbs))
            policy = "nearest_cbs"
        gap = abs(selected.cbs - requested.cbs)
        warnings.warn(
            f"PHY abstraction exact key {requested} is absent; using "
            f"{'lower-CBS' if policy == 'lower_cbs' else 'nearest-CBS'} fallback {selected}",
            RuntimeWarning,
            stacklevel=2,
        )
        return KeyResolution(
            requested,
            selected,
            policy,
            True,
            gap,
            gap / requested.cbs,
        )
    return KeyResolution(requested, None, "unsupported", False, None, None)
