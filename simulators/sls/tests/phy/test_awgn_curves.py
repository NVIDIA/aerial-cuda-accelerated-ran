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

from __future__ import annotations

import pytest

from aerial_sls.phy.awgn_curves import (
    count_weighted_isotonic_decreasing,
    jeffreys_probability,
    reconstruct_curve,
    resolve_curve_key,
)
from aerial_sls.phy.table_loader import AwgnCurveKey, load_phy_abstraction_bundle


@pytest.mark.parametrize(
    ("n_errors", "n_trials", "expected"),
    [
        (0, 10, 0.045454545454545456),
        (4, 10, 0.4090909090909091),
        (10, 10, 0.9545454545454546),
    ],
)
def test_jeffreys_probability_uses_half_count_prior(
    n_errors: int, n_trials: int, expected: float
) -> None:
    assert jeffreys_probability(n_errors, n_trials) == pytest.approx(expected, abs=1e-12, rel=1e-12)


def test_count_weighted_pava_pools_only_the_decreasing_violation() -> None:
    assert reconstruct_curve(
        (-1.0, 0.0, 1.0, 2.0),
        (90, 60, 70, 5),
        (100, 100, 100, 100),
    ) == pytest.approx(
        (
            0.8960396039603961,
            0.6485148514851484,
            0.6485148514851484,
            0.05445544554455446,
        ),
        abs=1e-12,
        rel=1e-12,
    )


def test_pava_uses_trial_counts_as_weights() -> None:
    assert count_weighted_isotonic_decreasing((0.2, 0.8), (1, 3)) == pytest.approx(
        (0.65, 0.65), abs=1e-12, rel=1e-12
    )


def test_key_resolution_selects_exact_key() -> None:
    bundle = load_phy_abstraction_bundle()
    requested = next(curve.key for curve in bundle.curves if curve.supported)

    result = resolve_curve_key(requested, bundle)

    assert result.selected == requested
    assert result.policy == "exact"
    assert result.supported is True
    assert result.absolute_cbs_gap == 0
    assert result.relative_cbs_gap == 0.0


@pytest.mark.parametrize(
    ("requested_cbs", "selected_cbs", "policy", "warning"),
    [(1001, 1000, "lower_cbs", "lower-CBS"), (1, 48, "nearest_cbs", "nearest-CBS")],
)
def test_missing_key_warns_and_falls_back_only_within_its_cbs_family(
    requested_cbs: int, selected_cbs: int, policy: str, warning: str
) -> None:
    bundle = load_phy_abstraction_bundle()
    requested = AwgnCurveKey(2, 0, 1, 2, requested_cbs)

    with pytest.warns(RuntimeWarning, match=f"{warning} fallback"):
        result = resolve_curve_key(requested, bundle)

    assert result.selected == AwgnCurveKey(2, 0, 1, 2, selected_cbs)
    assert result.policy == policy
    assert result.supported is True
    gap = abs(selected_cbs - requested_cbs)
    assert result.absolute_cbs_gap == gap
    assert result.relative_cbs_gap == pytest.approx(gap / requested_cbs)


@pytest.mark.parametrize(
    "requested",
    [
        AwgnCurveKey(3, 0, 1, 2, 1000),
        AwgnCurveKey(2, 99, 1, 2, 1000),
        AwgnCurveKey(2, 0, 3, 2, 1000),
        AwgnCurveKey(2, 27, 1, 2, 1000),
    ],
)
def test_key_resolution_does_not_cross_mcs_table_mcs_layer_or_base_graph(
    requested: AwgnCurveKey,
) -> None:
    bundle = load_phy_abstraction_bundle()

    result = resolve_curve_key(requested, bundle)

    assert result.selected is None
    assert result.policy == "unsupported"
    assert result.supported is False
