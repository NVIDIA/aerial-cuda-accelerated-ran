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

"""LLS PUSCH UE cuPHY artifact writer tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from aerial_lls.artifacts import write_pusch_ue_cuphy
from aerial_lls.artifacts.pusch import _INVALID_FAPI_OVERRIDES, _receiver_uci_output
from aerial_lls.pusch import PuschCaseConfig, transmit_eager
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import _manifest
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def test_negative_fapi_overrides_match_lls_invalid_pdu_family() -> None:
    assert _INVALID_FAPI_OVERRIDES[7702] == {"pduBitmap": 4}
    assert _INVALID_FAPI_OVERRIDES[7703] == {"mcsIndex": 32, "mcsTable": 6}
    assert set(_INVALID_FAPI_OVERRIDES[7704].values()) == {0}
    assert _INVALID_FAPI_OVERRIDES[7705]["pduIndex"] == 2**32 - 1
    assert _INVALID_FAPI_OVERRIDES[7705]["csiPart2BitLength"] == 1707
    assert _INVALID_FAPI_OVERRIDES[7706] == {"csiPart2BitLength": 1707}
    assert _INVALID_FAPI_OVERRIDES[7707] == {"csiPart2BitLength": 0}
    assert _INVALID_FAPI_OVERRIDES[7708] == {"csiPart2BitLength": 255}
    assert _INVALID_FAPI_OVERRIDES[7712] == {"TBSize": 2**24}


def test_no_uci_multi_user_receiver_may_omit_uci_trace_keys() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7851))
    result = SimpleNamespace(
        receiver=SimpleNamespace(trace={}, effective_csi_part2_bit_length=0)
    )
    output = _receiver_uci_output(config, result)
    assert output["lengths"] == (0, 0, 0)
    assert output["statuses"] == (0, 0, 0)
    assert all(payload.size == 0 for payload in output["payloads"])


def test_writer_preserves_lls_ue_cuphy_schema(tmp_path: Path) -> None:
    manifest = json.loads(
        (
            ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_semantic_manifest.json"
        ).read_text()
    )
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    with np.load(
        ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_tx_trace.npz"
    ) as oracle:
        payload = torch.from_numpy(oracle["transport_block_crc"][:-24].copy())
    result = transmit_eager(config, payload)
    artifact = write_pusch_ue_cuphy(
        destination=tmp_path / "tc7201.h5",
        config=config,
        payload=payload,
        result=result,
    )
    with h5py.File(artifact) as value:
        assert set(value) == {"PM_W_tb0", "PuschParams_tb0", "X_tf", "x_payload_tb0"}
        assert value["X_tf"].shape == (4, 14, 3276)
        assert value["X_tf"].dtype == np.dtype([("re", "<f4"), ("im", "<f4")])
        assert value["x_payload_tb0"].shape == (1, 16136)
        assert value["PuschParams_tb0"]["C"][0] == 5
        assert value["PuschParams_tb0"]["K"][0] == 3520
        assert value["PuschParams_tb0"]["symIdx_data"][0] == 14335


def test_fapi_field_projection_preserves_input_and_csi2_insertion_order() -> None:
    from aerial_lls.artifacts.pusch_fapi import _override_pusch_fapi_pdu_fields

    source = [("known", "<u4", 1), ("DTXthreshold", "<f4", 0.5)]
    config = SimpleNamespace(
        csi_part2_bit_length=11,
        forced_csi2_bit_length=0,
        rank_bit_size=2,
        rank_bit_offset=3,
        artifact_profile=SimpleNamespace(
            pusch_invalid_fapi_overrides=(("known", 9), ("unknown", 7)),
        ),
    )
    projected = _override_pusch_fapi_pdu_fields(config, source)
    assert source == [("known", "<u4", 1), ("DTXthreshold", "<f4", 0.5)]
    assert projected == [
        ("known", "<f8", 9),
        ("csiPart2BitLength", "<u4", 515),
        ("DTXthreshold", "<f4", 0.5),
    ]
