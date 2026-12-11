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

"""Small compatibility probes keep coding budgets and donor counts intact."""

import importlib

import pytest

from aerial_lls.phy_abstraction import CurveKey, load_bundle
from tests._paths import PROJECT_ROOT


@pytest.fixture(autouse=True)
def _tools_path(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "tools"))


def _tool():
    try:
        return importlib.import_module("smoke_phy_abstraction")
    except ModuleNotFoundError as error:
        if error.name == "smoke_phy_abstraction":
            pytest.fail("bounded AWGN compatibility tool is missing")
        raise


def test_smoke_selects_measured_waterfall_support_without_extrapolation():
    assert _tool().select_snr_support(
        (-6.0, -5.0, -4.0, -3.0, -2.0), (0.9, 0.7, 0.5, 0.3, 0.1)
    ) == (-6.0, -5.0, -4.0, -3.0, -2.0)


def test_smoke_rederives_three_exact_donor_budgets_with_fixed_small_trial_caps():
    bundle = load_bundle()
    specs = _tool().make_specs(bundle, trials=4096, numerical_mode="eager")
    assert [s.key for s in specs] == [
        CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=48),
        CurveKey(mcs_table=2, mcs=10, layers=1, base_graph=2, cbs=384),
        CurveKey(mcs_table=2, mcs=27, layers=2, base_graph=1, cbs=8448),
    ]
    assert [s.coding.rate_matched_bits for s in specs] == [284, 568, 327168]
    assert [s.code_blocks_per_transport for s in specs] == [1, 1, 36]
    for spec in specs:
        reference = bundle.curves[spec.key]
        assert 1 <= len(spec.snr_db) <= 5
        assert set(spec.snr_db) <= set(reference.snr_db)
        assert spec.max_trials == 4096
        assert spec.target_errors > spec.max_trials
        assert spec.rate_match_signature == tuple(
            reference.signature[f] for f in ("e_min", "e_max")
        )


def test_point_comparison_keeps_measured_counts_and_reports_uncertainty():
    point = _tool().compare_point(
        snr=-4.0, native_errors=40, native_trials=100, donor_errors=45, donor_trials=100
    )
    assert point["native_errors"] == 40
    assert point["native_trials"] == 100
    assert point["donor_errors"] == 45
    assert point["donor_trials"] == 100
    assert point["native_bler"] == 0.4
    assert point["donor_bler"] == 0.45
    assert point["absolute_bler_difference"] == pytest.approx(0.05)
    assert point["native_95pct_interval"][0] < 0.4 < point["native_95pct_interval"][1]
    assert point["intervals_overlap"] is True


@pytest.mark.parametrize(
    "errors,trials,expected",
    [
        (0, 100, (0.0, 0.03621669264517642)),
        (100, 100, (0.9637833073548236, 1.0)),
        (5, 10, (0.18708602844739855, 0.8129139715526015)),
    ],
)
def test_two_sided_95_percent_exact_binomial_intervals(errors, trials, expected):
    assert _tool().binomial_interval(errors, trials) == pytest.approx(
        expected, abs=1e-14
    )


@pytest.mark.parametrize(
    "errors,trials", [(-1, 10), (11, 10), (0, 0), (True, 10), (1.0, 10), (1, True)]
)
def test_invalid_raw_counts_cannot_receive_confidence_intervals(errors, trials):
    with pytest.raises((ValueError, TypeError)):
        _tool().binomial_interval(errors, trials)
