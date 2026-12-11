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

"""Independent-drop dispersion and uncertainty for channel-estimation energy-ratio NMSE.

The aggregate estimator is sum(error_energy) / sum(reference_energy). Its
uncertainty differs from the dispersion of individual drop energy ratios. All
bootstrap draws resample whole drops; reuse the seed and drop ordering across
curves to retain their pairing. No simulation or global RNG state is involved.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

_TARGET_RELATIVE_SEM = 0.05
_BOOTSTRAP_INDEX_ELEMENTS = 262_144


def _energy(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} energy must be finite")
    if value < 0 or (positive and value == 0):
        raise ValueError(
            f"{name} energy must be {'positive' if positive else 'nonnegative'}"
        )
    return float(value)


def _decibels(value: float) -> float | None:
    return 10 * math.log10(value) if value > 0 else None


def _dispersion(ratios: NDArray[np.float64]) -> dict[str, Any]:
    variance = float(np.var(ratios, ddof=1)) if ratios.size > 1 else None
    quantiles = np.quantile(ratios, [0.05, 0.25, 0.5, 0.75, 0.95], method="linear")
    return {
        "mean": float(np.mean(ratios)),
        "sample_variance": variance,
        "sample_standard_deviation": math.sqrt(variance)
        if variance is not None
        else None,
        "minimum": float(np.min(ratios)),
        "maximum": float(np.max(ratios)),
        "quantiles": dict(
            zip(("p05", "p25", "p50", "p75", "p95"), map(float, quantiles), strict=True)
        ),
    }


def _bootstrap_interval(
    errors: NDArray[np.float64],
    references: NDArray[np.float64],
    *,
    seed: int,
    replicates: int,
) -> list[float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    count = errors.size
    chunk_size = max(1, _BOOTSTRAP_INDEX_ELEMENTS // count)
    bootstrap = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, chunk_size):
        stop = min(start + chunk_size, replicates)
        indices = rng.integers(0, count, size=(stop - start, count), dtype=np.int64)
        bootstrap[start:stop] = np.sum(errors[indices], axis=1) / np.sum(
            references[indices], axis=1
        )
    return list(map(float, np.quantile(bootstrap, [0.025, 0.975], method="linear")))


def _uncertainty(
    errors: NDArray[np.float64],
    references: NDArray[np.float64],
    aggregate: float,
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    count = errors.size
    result: dict[str, Any] = {
        "status": "insufficient_drops" if count < 2 else "available",
        "method": "independent-drop paired percentile bootstrap and ratio delta method",
        "delta_method_sem_linear": None,
        "relative_sem": None,
        "relative_sem_status": "insufficient_drops",
        "target_relative_sem": _TARGET_RELATIVE_SEM,
        "projected_sample_count_for_target_relative_sem": None,
        "projection_policy": "n * (relative_sem / target_relative_sem)**2; planning estimate, not a guarantee",
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
        "bootstrap_rng": "numpy.PCG64",
        "bootstrap_ci_95_linear": None,
        "bootstrap_ci_95_db": None,
    }
    if count < 2:
        return result
    # q_i has sample mean zero. Use its unbiased sample variance and divide by
    # n to estimate variance of the mean before applying the ratio derivative.
    residual = errors - aggregate * references
    sem = math.sqrt(float(np.var(residual, ddof=1)) / count) / float(
        np.mean(references)
    )
    relative = sem / aggregate if aggregate > 0 else None
    interval = _bootstrap_interval(errors, references, seed=seed, replicates=replicates)
    result.update(
        delta_method_sem_linear=sem,
        relative_sem=relative,
        relative_sem_status="available"
        if aggregate > 0
        else "undefined_zero_aggregate",
        projected_sample_count_for_target_relative_sem=(
            count * (relative / _TARGET_RELATIVE_SEM) ** 2
            if relative is not None
            else None
        ),
        bootstrap_ci_95_linear=interval,
        bootstrap_ci_95_db=[_decibels(bound) for bound in interval],
    )
    return result


def summarize_drop_statistics(
    per_drop: list[dict[str, Any]],
    *,
    seed: int,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    """Summarize finite drop energies with a deterministic 95% NMSE interval.

    ``seed`` owns an independent NumPy PCG64 stream. The same seed and number
    of ordered drops produce the same resample indices across estimators and
    SNRs, preserving comparisons on shared realizations. Bootstrap uncertainty
    conditions on these drops being independent; it does not cover model bias.

    At least two drops are needed for sample variance, SEM, and an interval.
    Undefined quantities are JSON null. Exact zero errors have a defined zero
    linear interval but undefined dB bounds and relative SEM. The projected
    count is the unrounded n*(relative SEM/0.05)**2 planning estimate; it can be
    below the observed count and is not a precision guarantee.
    """
    if not per_drop:
        raise ValueError("at least one independent drop is required")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 2:
        raise ValueError("bootstrap_replicates must be an integer of at least two")
    errors = np.array(
        [_energy(drop.get("error_energy"), "error") for drop in per_drop],
        dtype=np.float64,
    )
    references = np.array(
        [
            _energy(drop.get("reference_energy"), "reference", positive=True)
            for drop in per_drop
        ],
        dtype=np.float64,
    )
    # A common energy scale cancels from every ratio and SEM. Normalize before
    # squaring residuals to avoid underflow/overflow from channel path gain.
    energy_scale = float(np.max(references))
    errors = errors / energy_scale
    references = references / energy_scale
    aggregate = math.fsum(errors) / math.fsum(references)
    ratios = errors / references
    if not math.isfinite(aggregate) or not np.all(np.isfinite(ratios)):
        raise ValueError("drop energy ratios must be finite")
    return {
        "sample_count": len(per_drop),
        "status": "zero_error" if aggregate == 0 else "finite",
        "aggregate_nmse_linear": aggregate,
        "aggregate_nmse_db": _decibels(aggregate),
        "per_drop_nmse_linear": _dispersion(ratios),
        "aggregate_uncertainty": _uncertainty(
            errors, references, aggregate, seed=seed, replicates=bootstrap_replicates
        ),
    }
