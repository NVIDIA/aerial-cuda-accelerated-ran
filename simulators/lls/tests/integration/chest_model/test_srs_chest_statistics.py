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

"""Independent-drop SRS NMSE dispersion and ratio-estimator uncertainty."""

from __future__ import annotations

import importlib.util
import json
import math
from typing import Any

import numpy as np
import pytest
import torch


def _summarize(drops: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    assert importlib.util.find_spec("aerial_lls.chest_model.statistics") is not None, (
        "independent-drop statistics API must exist"
    )
    from aerial_lls.chest_model.statistics import summarize_drop_statistics

    return summarize_drop_statistics(drops, **kwargs)


def _drops(errors: list[float], references: list[float]) -> list[dict[str, Any]]:
    return [
        {"error_energy": error, "reference_energy": reference}
        for error, reference in zip(errors, references, strict=True)
    ]


def test_unequal_reference_energies_distinguish_ratio_and_drop_variance() -> None:
    summary = _summarize(_drops([1, 6, 9], [1, 2, 3]), seed=41)
    dispersion = summary["per_drop_nmse_linear"]
    uncertainty = summary["aggregate_uncertainty"]
    # Ratios are 1,3,3. Ratio of sums is 8/3, not their mean 7/3.
    assert summary["sample_count"] == 3
    assert summary["aggregate_nmse_linear"] == pytest.approx(8 / 3)
    assert summary["aggregate_nmse_db"] == pytest.approx(4.259687322722811)
    assert dispersion["mean"] == pytest.approx(7 / 3)
    assert dispersion["sample_variance"] == pytest.approx(4 / 3)
    assert dispersion["sample_standard_deviation"] == pytest.approx(math.sqrt(4 / 3))
    assert dispersion["minimum"] == 1
    assert dispersion["maximum"] == 3
    # q_i = E_i-(8/3)R_i gives [-5/3,2/3,1], sample variance 19/9.
    assert uncertainty["delta_method_sem_linear"] == pytest.approx(math.sqrt(19 / 108))
    assert uncertainty["relative_sem"] == pytest.approx(math.sqrt(19 / 768))
    assert uncertainty[
        "projected_sample_count_for_target_relative_sem"
    ] == pytest.approx(29.6875)
    assert uncertainty["bootstrap_ci_95_linear"] == pytest.approx([1.0, 3.0])
    assert uncertainty["status"] == "available"


def test_single_drop_reports_undefined_sampling_uncertainty() -> None:
    summary = _summarize(_drops([2], [4]), seed=9)
    assert summary["aggregate_nmse_linear"] == 0.5
    assert summary["per_drop_nmse_linear"]["sample_variance"] is None
    assert summary["per_drop_nmse_linear"]["sample_standard_deviation"] is None
    uncertainty = summary["aggregate_uncertainty"]
    assert uncertainty["status"] == "insufficient_drops"
    for key in (
        "delta_method_sem_linear",
        "relative_sem",
        "bootstrap_ci_95_linear",
        "bootstrap_ci_95_db",
        "projected_sample_count_for_target_relative_sem",
    ):
        assert uncertainty[key] is None
    json.dumps(summary, allow_nan=False)


def test_zero_error_has_zero_linear_interval_and_explicit_null_decibels() -> None:
    summary = _summarize(_drops([0, 0, 0], [1, 2, 4]), seed=0)
    assert summary["status"] == "zero_error"
    assert summary["aggregate_nmse_linear"] == 0
    assert summary["aggregate_nmse_db"] is None
    assert summary["per_drop_nmse_linear"]["sample_variance"] == 0
    uncertainty = summary["aggregate_uncertainty"]
    assert uncertainty["delta_method_sem_linear"] == 0
    assert uncertainty["relative_sem"] is None
    assert uncertainty["relative_sem_status"] == "undefined_zero_aggregate"
    assert uncertainty["projected_sample_count_for_target_relative_sem"] is None
    assert uncertainty["bootstrap_ci_95_linear"] == [0.0, 0.0]
    assert uncertainty["bootstrap_ci_95_db"] == [None, None]
    json.dumps(summary, allow_nan=False)


def test_bootstrap_resamples_energy_pairs_and_transforms_zero_boundary() -> None:
    uncertainty = _summarize(_drops([0, 6], [1, 2]), seed=123)["aggregate_uncertainty"]
    # The four equally probable resamples have ratios 0,2,2,3.
    assert uncertainty["bootstrap_ci_95_linear"] == [0.0, 3.0]
    assert uncertainty["bootstrap_ci_95_db"][0] is None
    assert uncertainty["bootstrap_ci_95_db"][1] == pytest.approx(4.771212547196624)


def test_bootstrap_reproducibility_preserves_cross_curve_pairing_and_global_rngs() -> (
    None
):
    drops = _drops(list(range(1, 1001)), [float(i % 5 + 1) for i in range(1000)])
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    first = _summarize(drops, seed=718, bootstrap_replicates=2000)
    again = _summarize(drops, seed=718, bootstrap_replicates=2000)
    scaled = _summarize(
        [{**drop, "error_energy": drop["error_energy"] * 7} for drop in drops],
        seed=718,
        bootstrap_replicates=2000,
    )
    assert first == again
    original_ci = first["aggregate_uncertainty"]["bootstrap_ci_95_linear"]
    scaled_ci = scaled["aggregate_uncertainty"]["bootstrap_ci_95_linear"]
    assert scaled_ci == pytest.approx([bound * 7 for bound in original_ci])
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0]
    np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    assert torch.equal(torch_before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "errors,references",
    [
        ([-1], [1]),
        ([math.nan], [1]),
        ([math.inf], [1]),
        ([1], [0]),
        ([1], [-1]),
        ([1], [math.nan]),
        ([1], [math.inf]),
    ],
)
def test_invalid_energies_are_rejected(
    errors: list[float], references: list[float]
) -> None:
    with pytest.raises(ValueError, match="energy"):
        _summarize(_drops(errors, references), seed=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"seed": True},
        {"seed": 1, "bootstrap_replicates": 1},
        {"seed": 1, "bootstrap_replicates": 2.5},
    ],
)
def test_invalid_resampling_configuration_is_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _summarize(_drops([1, 2], [1, 1]), **kwargs)


def test_empty_sample_is_rejected() -> None:
    with pytest.raises(ValueError, match="drop"):
        _summarize([], seed=1)


@pytest.mark.parametrize("energy_scale", [1e-200, 1e200])
def test_common_energy_scale_does_not_change_uncertainty(energy_scale: float) -> None:
    summary = _summarize(
        _drops(
            [energy_scale, 6 * energy_scale, 9 * energy_scale],
            [energy_scale, 2 * energy_scale, 3 * energy_scale],
        ),
        seed=41,
    )
    assert summary["aggregate_nmse_linear"] == pytest.approx(8 / 3)
    assert summary["aggregate_uncertainty"]["delta_method_sem_linear"] == pytest.approx(
        math.sqrt(19 / 108)
    )
    assert summary["aggregate_uncertainty"]["bootstrap_ci_95_linear"] == pytest.approx(
        [1, 3]
    )
    json.dumps(summary, allow_nan=False)
