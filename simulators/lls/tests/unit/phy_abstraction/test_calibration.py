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

"""Measured EESM fitting; no protocol or campaign qualification."""

import importlib
import math
from dataclasses import replace

import pytest


def _fitting():
    try:
        module = importlib.import_module("aerial_lls.phy_abstraction.calibration")
    except ModuleNotFoundError:
        module = None
    assert module is not None, "native source-bound beta fitting is missing"
    return module


def _fit_bin(module, *, sinr=(1.0, 1.0), errors=20, split="train", role="fit"):
    from aerial_lls.phy_abstraction.curves import reconstruct_curve
    from aerial_lls.phy_abstraction.tables import CurveKey, CurveRecord

    snr = (-10.0, 0.0, 10.0)
    counts = (99, 50, 1)
    trials = (100,) * 3
    curve = CurveRecord(
        key=CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=48),
        snr_db=snr,
        n_errors=counts,
        n_trials=trials,
        bler=reconstruct_curve(snr, counts, trials),
        provenance=dict(source="synthetic fitting unit fixture"),
        signature=dict(e_min=4096, e_max=4096),
    )
    return module.CalibrationBin(
        channel_id="synthetic-channel",
        channel_seed=101,
        split=split,
        cbs_role=role,
        curve=curve,
        sinr_linear=sinr,
        errors=errors,
        trials=100,
        physical_code_blocks=1,
    )


def test_eq5_uses_raw_cb_counts_and_jeffreys_observation():
    module = _fitting()
    item = _fit_bin(module)
    result = module.eq5_objective(1.0, (item,))
    assert result.loss == pytest.approx(math.log10((20.5 / 101.0) / 0.5) ** 2)
    assert (result.used, result.censored) == (1, 0)


def test_fitting_reports_unsupported_coordinates_without_extrapolation():
    module = _fitting()
    result = module.eq5_objective(1.0, (_fit_bin(module, sinr=(0.001, 0.001)),))
    assert math.isinf(result.loss) and (result.used, result.censored) == (0, 1)


def test_continuous_beta_fit_refines_measured_interior_minimum():
    module = _fitting()
    fit, trace = module.continuous_fit((_fit_bin(module, sinr=(0.2, 2.0), errors=60),))
    assert 0.02 < fit.beta_linear < 1000.0 and not fit.boundary_seeking
    assert fit.objective < 1e-12 and len(trace) == 401
    assert all(row["used"] == 1 and row["censored"] == 0 for row in trace)


def test_fit_cannot_drop_bins_to_improve_candidate_support():
    module = _fitting()
    with pytest.raises(ValueError, match="support"):
        module.continuous_fit((_fit_bin(module, sinr=(0.001, 2.0)),))


@pytest.mark.parametrize(
    "split,role", [("test", "fit"), ("validation", "fit"), ("train", "heldout")]
)
def test_beta_training_cannot_consume_heldout_samples(split, role):
    module = _fitting()
    with pytest.raises(ValueError, match="training"):
        module.continuous_fit((_fit_bin(module, split=split, role=role),))


@pytest.mark.parametrize("coordinate", ["mcs", "layers"])
def test_beta_fitting_cannot_mix_mcs_or_rank_families(coordinate):
    module = _fitting()
    first = _fit_bin(module, sinr=(0.2, 2.0), errors=60)
    key = replace(first.curve.key, **{coordinate: 1 if coordinate == "mcs" else 3})
    second = replace(first, curve=replace(first.curve, key=key))
    with pytest.raises(ValueError, match="MCS.*rank"):
        module.continuous_fit((first, second))
