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

import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import pytest

from aerial_sls import RuntimeContext
from aerial_sls.phy.awgn_curves import reconstruct_raw_curve
from aerial_sls.phy.parameters import MCS_TABLE, build_phy_params
from aerial_sls.phy.segmentation import segment_transport_block, transport_block_size
from aerial_sls.phy.table_loader import (
    AwgnCurveKey,
    _load_phy_abstraction_bundle,
    load_phy_abstraction_bundle,
)


def _data_root() -> Path:
    return Path(__file__).resolve().parents[2] / "src" / "aerial_sls" / "phy" / "tables"


@pytest.fixture
def copied_data_root(tmp_path: Path) -> Path:
    destination = tmp_path / "data"
    shutil.copytree(_data_root(), destination)
    return destination


def test_default_bundle_is_the_complete_cuphy_all_prb_table() -> None:
    bundle = load_phy_abstraction_bundle()

    assert bundle.bundle_id == "phy_abs_cuphy_all_prb"
    assert len(bundle.curves) == 6899
    assert Counter(curve.key.layers for curve in bundle.curves) == {
        1: 3116,
        2: 2672,
        3: 558,
        4: 553,
    }
    assert len(bundle.runtime_keys) == 4807
    assert sum(curve.supported for curve in bundle.curves) == 4807
    assert {table.profile for table in bundle.beta_tables} == {
        "tdl_a",
        "uma",
    }
    assert all(
        table.path.startswith("beta_") and "/" not in table.path for table in bundle.beta_tables
    )
    assert all(len(table.records) == 28 for table in bundle.beta_tables)


def test_bundle_resolves_each_runtime_beta_profile_from_the_unified_directory() -> None:
    bundle = load_phy_abstraction_bundle()

    assert bundle.beta_table("tdl_a").records[0].beta_linear == pytest.approx(0.5881094014219229)
    assert bundle.beta_table("uma").records[0].beta_linear == pytest.approx(1.0533802953832299)
    with pytest.raises(ValueError, match="unknown EESM beta profile"):
        bundle.beta_table("missing")


def test_every_supported_all_prb_scheduling_case_has_an_exact_runtime_key() -> None:
    bundle = load_phy_abstraction_bundle()
    phy = build_phy_params(max_rbs_scheduled=273, runtime=RuntimeContext(device="cpu"))
    supported_curves = {curve.key: curve for curve in bundle.curves if curve.supported}
    curve_indices = phy.curve_index_by_prb_count.tolist()
    exact = phy.curve_exact_by_prb_count.tolist()
    curve_x = phy.bler_sinr_x.tolist()
    curve_y = phy.bler_sinr_y.tolist()
    lengths = phy.bler_sinr_len.tolist()
    for index, key in enumerate(phy.curve_keys):
        assert isinstance(key, AwgnCurveKey)
        raw = supported_curves[key]
        assert lengths[index] == len(raw.snr_db)
        padding = len(curve_x[index]) - lengths[index]
        expected_x = raw.snr_db + (raw.snr_db[-1],) * padding
        reconstructed = reconstruct_raw_curve(raw)
        expected_y = reconstructed + (reconstructed[-1],) * padding
        assert curve_x[index] == pytest.approx(expected_x, abs=1e-6)
        assert curve_y[index] == pytest.approx(expected_y, rel=1e-6, abs=1e-12)
    cases = 0
    for n_prb in range(1, 274):
        for layers in (1, 2):
            for mcs, row in enumerate(MCS_TABLE):
                code_rate = row[2] / 1024
                n_info = layers * 142 * n_prb * int(row[1]) * code_rate
                tbs = transport_block_size(n_info, code_rate)
                segmentation = segment_transport_block(tbs, code_rate)
                key = AwgnCurveKey(2, mcs, layers, segmentation.base_graph, segmentation.cbs_bits)
                curve_index = curve_indices[mcs][layers - 1][n_prb - 1]
                assert phy.curve_keys[curve_index] == key
                assert key in supported_curves
                assert exact[mcs][layers - 1][n_prb - 1]
                cases += 1
    assert cases == 15288


def test_packaged_tables_have_no_embedded_hashes_and_preserve_evidence() -> None:
    expected = {
        "awgn_curves.json": "648e6acb6173fb6892dffb0c758a7f8854c40f91267666c82fa99ccbf4bd9787",
        "beta_tdl_a.json": "bb9f5103d5b9a00289d75f631b63848a87b178299da7e754d05adfeaef475a7d",
        "beta_uma.json": "22feeffe7de6627e999b9a3cf6e224851c65066c3e7112d35dfcf3bb4d274a30",
    }

    for relative, digest in expected.items():
        payload = (_data_root() / relative).read_bytes()
        assert not re.search(rb'"[^"\n]*sha[-_]?256[^"\n]*"\s*:', payload, re.IGNORECASE)
        assert hashlib.sha256(payload).hexdigest() == digest


def test_loader_rejects_relabelled_curve_counts(copied_data_root: Path) -> None:
    path = copied_data_root / "awgn_curves.json"
    payload = json.loads(path.read_bytes())
    payload["curve_count"] -= 1
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    with pytest.raises(ValueError, match="AWGN curve count mismatch"):
        _load_phy_abstraction_bundle(copied_data_root)


def test_loader_rejects_relabelled_curve_estimator(copied_data_root: Path) -> None:
    bundle_root = copied_data_root
    curve_path = bundle_root / "awgn_curves.json"
    curves = json.loads(curve_path.read_bytes())
    curves["estimator"]["name"] = "different-estimator"
    curve_path.write_text(json.dumps(curves, separators=(",", ":")), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected AWGN estimator"):
        _load_phy_abstraction_bundle(copied_data_root)


def test_loader_rejects_duplicate_curve_keys(copied_data_root: Path) -> None:
    path = copied_data_root / "awgn_curves.json"
    payload = json.loads(path.read_bytes())
    payload["curves"].append(payload["curves"][1])
    payload["curve_count"] += 1
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate AWGN curve key"):
        _load_phy_abstraction_bundle(copied_data_root)


def test_loader_rejects_a_missing_required_curve(copied_data_root: Path) -> None:
    path = copied_data_root / "awgn_curves.json"
    payload = json.loads(path.read_bytes())
    payload["curves"].pop(1)
    payload["curve_count"] -= 1
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required AWGN curve"):
        _load_phy_abstraction_bundle(copied_data_root)


def test_loader_resolves_keys_independently_of_record_order(copied_data_root: Path) -> None:
    path = copied_data_root / "awgn_curves.json"
    payload = json.loads(path.read_bytes())
    payload["curves"].reverse()
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    bundle = _load_phy_abstraction_bundle(copied_data_root)
    index = dict(bundle.runtime_curve_indices)[AwgnCurveKey(2, 0, 1, 2, 48)]
    curve = bundle.curves[index]

    assert curve.supported
    assert curve.snr_db[0] == -6.2
    assert curve.n_errors[0] == 490
    assert curve.n_trials[0] == 512


def test_loader_rejects_beta_boolean_as_number(copied_data_root: Path) -> None:
    bundle_root = copied_data_root
    beta_path = bundle_root / "beta_tdl_a.json"
    beta = json.loads(beta_path.read_text(encoding="utf-8"))
    beta["records"][0]["beta_linear"] = True
    beta_path.write_text(json.dumps(beta, separators=(",", ":")), encoding="utf-8")

    with pytest.raises(TypeError, match="beta_linear must be a finite positive number"):
        _load_phy_abstraction_bundle(copied_data_root)
