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

"""CPU numerical reference and flat installed table integrity."""

import hashlib
import importlib
import json
import math
import subprocess
import sys

import pytest


def _api():
    try:
        return importlib.import_module("aerial_lls.phy_abstraction")
    except ModuleNotFoundError as error:
        if error.name == "aerial_lls.phy_abstraction":
            pytest.fail("native PHY abstraction CPU reference is not implemented")
        raise


def test_scalar_api_does_not_import_native_measurement_dependencies():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import aerial_lls.phy_abstraction; "
            "assert not any(name in ('torch', 'numpy') "
            "or name.startswith('aerial_lls.pusch') for name in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_count_weighted_pava_matches_frozen_donor_golden():
    fitted = _api().reconstruct_curve(
        [0, 1, 2, 3], [90, 40, 50, 0], [100, 100, 100, 368]
    )
    assert fitted == pytest.approx(
        [
            0.8960396039603961,
            0.4504950495049505,
            0.4504950495049505,
            0.0013550135501355014,
        ],
        rel=1e-12,
        abs=1e-15,
    )


def test_pava_weights_are_trials_not_unweighted_or_posterior_denominators():
    # Increasing means 0.25 (n=1), 0.55 (n=9): trial-weighted pooled mean = 0.52.
    assert _api().reconstruct_curve([0, 1], [0, 5], [1, 9]) == pytest.approx(
        [0.52, 0.52]
    )


@pytest.mark.parametrize(
    "snr,errors,trials",
    [
        ([0], [0], [0]),
        ([0], [2], [1]),
        ([0], [-1], [2]),
        ([0], [True], [2]),
        ([0], [0.5], [2]),
        ([0, 0], [0, 0], [2, 2]),
        ([math.nan], [0], [2]),
        ([0, 1], [0], [2]),
        ([], [], []),
    ],
)
def test_invalid_raw_curve_is_rejected(snr, errors, trials):
    with pytest.raises((ValueError, TypeError)):
        _api().reconstruct_curve(snr, errors, trials)


def test_logit_interpolation_matches_golden():
    assert _api().interpolate_bler([0, 2], [0.8, 0.2], 1) == pytest.approx(
        0.5, abs=1e-15
    )
    assert _api().interpolate_bler([0, 2], [0.8, 0.2], 0) == 0.8


@pytest.mark.parametrize("query", [-0.01, 2.01, math.nan, math.inf])
def test_no_tail_extrapolation(query):
    with pytest.raises(ValueError):
        _api().interpolate_bler([0, 2], [0.8, 0.2], query)


def test_eesm_is_linear_and_stable_at_extreme_sinr():
    api = _api()
    assert api.effective_sinr([4, 4], 2) == pytest.approx(4)
    assert api.effective_sinr([0, 0], 2) == 0
    assert api.effective_sinr([1e6, 1e6], 1) == pytest.approx(1e6)
    assert api.effective_sinr([0, 10000], 1) == pytest.approx(math.log(2))


@pytest.mark.parametrize(
    "values,beta",
    [([], 1), ([-1], 1), ([math.inf], 1), ([1], 0), ([1], -2), ([1], math.nan)],
)
def test_invalid_eesm_inputs(values, beta):
    with pytest.raises(ValueError):
        _api().effective_sinr(values, beta)


def test_stable_homogeneous_and_heterogeneous_transport_bler():
    api = _api()
    assert api.transport_bler(0.1, 2) == pytest.approx(0.19)
    assert api.transport_bler([0.1, 0.2]) == pytest.approx(0.28)
    assert api.transport_bler(1e-20, 1000) == pytest.approx(1e-17, rel=1e-12, abs=0)
    assert api.transport_bler(0, 1000) == 0
    assert api.transport_bler(1, 1000) == 1


@pytest.mark.parametrize(
    "value,count",
    [(0.1, 0), (0.1, True), (0.1, 2.5), (-0.1, 2), (math.nan, 2), (1.1, 2)],
)
def test_invalid_transport_inputs(value, count):
    with pytest.raises((ValueError, TypeError)):
        _api().transport_bler(value, count)


def test_exact_bundle_lookup_raw_counts_and_metadata_are_immutable():
    api = _api()
    document = _document()
    bundle = api.CurveBundle.from_document(document)
    key = api.CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1000)
    assert api.code_block_bler(bundle, key, 1) == pytest.approx(0.5)
    assert bundle.curves[key].n_errors == (8, 2)
    document["curves"][0]["curve"]["n_errors"][0] = 0
    assert bundle.curves[key].n_errors == (8, 2)
    with pytest.raises(TypeError):
        bundle.curves[key] = None
    with pytest.raises(TypeError):
        bundle.metadata["estimator"]["synthetic_points"] = True
    with pytest.raises(ValueError, match="exact key"):
        api.code_block_bler(
            bundle,
            api.CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1001),
            1,
        )
    with pytest.raises(ValueError):
        api.code_block_bler(bundle, key, 2.1)


@pytest.mark.parametrize(
    "key",
    [
        (1, 0, 1, 2, 1000),
        (2, 28, 1, 2, 1000),
        (2, 0, 5, 2, 1000),
        (2, 0, 1, 3, 1000),
        (2, 0, 1, 2, 0),
        (2, 0, 1, 2, 1000.5),
        (2, False, 1, 2, 1000),
    ],
)
def test_invalid_key_coordinates_rejected(key):
    with pytest.raises((ValueError, TypeError)):
        _api().CurveKey(*key)


def test_key_conversion_uses_native_table_and_payload_cbs():
    from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
        _case_configs,
        _manifest,
    )

    config = _case_configs(_manifest(7206))[0]
    api = _api()
    assert api.key_from_pusch(config) == api.CurveKey(
        mcs_table=2, mcs=1, layers=3, base_graph=2, cbs=3728
    )
    with pytest.raises(ValueError, match="Table 2"):
        api.key_from_pusch(_case_configs(_manifest(7868))[0])


def test_installed_flat_bundle_derives_only_baseline_runtime_records():
    api = _api()
    bundle = api.load_bundle()
    assert len(bundle.curves) == 4807
    assert {key.layers for key in bundle.curves} == {1, 2}
    assert bundle.metadata["stored_curve_count"] == 6899
    assert set(bundle.metadata["beta_tables"]) == {"tdl_a", "uma"}
    assert bundle.metadata["calibration"]["production_eligible"] is False
    with pytest.raises(ValueError, match="exact key"):
        api.code_block_bler(
            bundle,
            api.CurveKey(mcs_table=2, mcs=1, layers=3, base_graph=2, cbs=3728),
            0,
        )


def test_loader_hashes_the_exact_bytes_it_decodes(monkeypatch):
    from aerial_lls import package_data

    original = package_data.read_binary_resource("awgn_curves.json")
    doc = json.loads(original)
    doc["curves"][0]["curve"]["n_errors"][0] = 0
    corrupted = json.dumps(doc).encode()
    assert (
        hashlib.sha256(corrupted).hexdigest()
        != package_data.resource_spec("awgn_curves.json").sha256
    )
    # Mock only the resource read: decoding and registry lookup remain real.
    monkeypatch.setattr(package_data, "read_binary_resource", lambda key: corrupted)
    with pytest.raises(ValueError, match="checksum"):
        _api().load_bundle()


def test_schema_number_must_not_accept_float_alias():
    doc = _document()
    doc["schema_version"] = 1.0
    with pytest.raises(ValueError, match="schema"):
        _api().CurveBundle.from_document(doc)


def _document():
    return dict(
        schema_version=1,
        kind="py6g-phy-abs-awgn-curves",
        mcs_table=2,
        estimator=dict(name="count-weighted-isotonic-jeffreys", synthetic_points=False),
        curve_count=1,
        curves=[
            dict(
                key=dict(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1000),
                curve=dict(snr_db=[0.0, 2.0], n_errors=[8, 2], n_trials=[10, 10]),
                provenance={},
            )
        ],
    )
