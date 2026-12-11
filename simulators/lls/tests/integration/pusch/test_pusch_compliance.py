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

import numpy as np
import torch

from aerial_lls.compliance.matlab_session import MATLAB_REFGEN_ROOT
from aerial_lls.compliance.pusch import (
    _normalize_matlab_trailing_singleton,
    _tc7201_state,
)
from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import _manifest
from tests._paths import PROJECT_ROOT


def _config() -> PuschCaseConfig:
    manifest = json.loads(
        (
            PROJECT_ROOT
            / "tests"
            / "fixtures"
            / "tc7201"
            / "tc7201_lls_semantic_manifest.json"
        ).read_text()
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


def test_tc7201_matlab_state_matches_lls_contract() -> None:
    config = _config()
    payload = torch.zeros(config.coding.transport_block_size, dtype=torch.uint8)

    state = _tc7201_state(config, payload)
    pdu = state["pusch"]["pduList"][0]
    carrier = state["carrier"]
    table = state["table"]

    assert pdu["TBSize"] == 2017
    assert pdu["targetCodeRate"] == 1930
    assert pdu["qamModOrder"] == 2
    assert pdu["DmrsSymbPos"] == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert pdu["dmrsPorts"] == [0] * 15 + [1]
    assert len(pdu["payload"]) == config.coding.transport_block_size
    assert carrier == {
        "N_ID_CELL": 0,
        "N_grid_size_mu": 273,
        "N_grid_start_mu": 0,
        "N_sc": 3276,
        "N_slot_frame_mu": 20,
        "N_slot_subframe_mu": 2,
        "N_symb_slot": 14,
        "idxSlot": 1,
        "idxSubframe": 0,
        "mu": 1,
        "numTxAnt": 4,
    }
    assert table["McsTable2"][1] == [1, 2, 193]
    assert table["McsTable2"][27] == [27, 8, 948]
    assert table["McsTable3"][0] == [0, 2, 30]
    assert table["TBS_table"][-1] == 3824


def test_tc7587_matlab_state_carries_synthetic_harq_without_ulsch() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7587))
    state = _tc7201_state(config, torch.empty(0, dtype=torch.uint8))
    pdu = state["pusch"]["pduList"][0]
    assert pdu["pduBitmap"] == 2
    assert pdu["TBSize"] == 0
    assert pdu["payload"] == []
    assert pdu["harqAckBitLength"] == 0
    assert pdu["harqPayload"] == [0, 0]


def test_matlab_single_tx_grid_drops_only_the_trailing_singleton() -> None:
    candidate = np.zeros((3276, 14, 1), dtype=np.complex128)
    reference = np.zeros((3276, 14), dtype=np.complex128)

    normalized_candidate, normalized_reference = _normalize_matlab_trailing_singleton(
        candidate, reference
    )

    assert normalized_candidate.shape == normalized_reference.shape == (3276, 14)


def test_pusch_matlab_refgen_files_match_pinned_sources_and_extensions() -> None:
    expected = {
        # aerial_lls extends the pinned generator with LLS codebook-precoding
        # application so the persistent live oracle can validate TC7251.
        "hPUSCHGen.m": "6799a7e7b795fe56573f19a0a9f9e15b4c24eec82c4761d0d403f5ce4ee19082",
        "pxsch/derive_alloc_main.m": "9c89583bc6ac383403139e85ff86a9863f105a688401c27c92a61a2880aaf1fe",
        "pxsch/derive_coding_main.m": "b20ef7a7a24de4b6691e94ef61c7028ee46908d0edbf98064e476ef0690dcf95",
        "pxsch/derive_dmrs_main.m": "2c3db7aa4612586acac4d3f4e5a193a6fbc65d0330da05c0fa51a59504449401",
    }
    assert {
        name: hashlib.sha256((MATLAB_REFGEN_ROOT / name).read_bytes()).hexdigest()
        for name in expected
    } == expected
