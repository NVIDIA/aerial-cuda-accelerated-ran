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

"""TC7293 DFT-s-OFDM configuration, TX, channel, and RX closure gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.artifacts import (
    write_pusch_fapi_core,
    write_pusch_gnb_core,
    write_pusch_ue_cuphy,
)
from aerial_lls.compliance.pusch import _pusch_state
from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan
from aerial_lls.runtime import ExecutionPolicy

CASE_MANIFESTS = Path(__file__).parent / "fixtures" / "case_manifests"


def _config() -> PuschCaseConfig:
    manifest = json.loads(
        (CASE_MANIFESTS / "tc7293_semantic_manifest.json").read_text()
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


def _digest(value: torch.Tensor, *, artifact_grid: bool = False) -> str:
    array = value.detach().cpu().numpy()
    if artifact_grid:
        array = array.transpose(2, 1, 0).astype(np.complex64)
    array = np.ascontiguousarray(array)
    return hashlib.sha256(array.tobytes()).hexdigest()


def test_tc7293_manifest_and_matlab_state_match_lls() -> None:
    config = _config()
    assert config.case_id == 7293
    assert config.transform_precoding
    assert config.pusch_identity == 129
    assert config.group_or_sequence_hopping == 2
    assert config.dmrs.symbols == (3, 12)
    assert config.allocation.rb_size == 90
    assert config.coding.modulation == "16QAM"
    assert config.coding.transport_block_size == 24576
    assert config.coding.base_graph == 1
    assert config.coding.code_blocks == 3
    assert config.coding.lifting_size == 384
    assert config.coding.filler_bits == 224
    assert config.coding.rate_matched_bits == 51840
    state = _pusch_state(
        config, torch.zeros(config.coding.transport_block_size, dtype=torch.uint8)
    )
    pdu = state["pusch"]["pduList"][0]
    assert pdu["TransformPrecoding"] == 0
    assert pdu["groupOrSequenceHopping"] == 2
    assert pdu["puschIdentity"] == 129
    assert pdu["targetCodeRate"] == 4900


@pytest.mark.gpu
def test_tc7293_gpu_matches_frozen_lls_tx_rx_boundaries(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschCasePlan(
        _config(),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    assert _digest(result.payload) == (
        "e2fdd69e8ccd8538911b5010dc6340705ef599fb66ae208f084874e72917178b"
    )
    assert _digest(result.transmit.resource_grid, artifact_grid=True) == (
        "3a22dd31e2891e0bef1c9a6eece1847f359d894013526ee7e6cb3b6bd3db66e6"
    )
    assert _digest(result.receiver.receive_grid.to(torch.complex64)) == (
        "a2a1494a94709395d7ecddbc25c9ed2155a270c7cccf23b9c2dd1a7f2950ac7b"
    )
    assert torch.equal(result.receiver.decoded_transport_block, result.payload)
    assert int(result.receiver.transport_block_error) == 0
    assert tuple(result.receiver.trace["channel_estimate"].shape) == (4, 1, 3276, 2)
    assert tuple(result.receiver.trace["noise_covariance"].shape) == (4, 4, 90, 2)
    assert tuple(result.receiver.trace["soft_demapper_grid"].shape) == (8, 1, 1080, 12)
    assert {
        tensor.device.type
        for tensor in (
            result.payload,
            result.transmit.resource_grid,
            result.receiver.receive_grid,
            result.receiver.decoded_transport_block,
        )
    } == {"cuda"}

    ue = write_pusch_ue_cuphy(
        destination=tmp_path / "ue.h5",
        config=_config(),
        payload=result.payload,
        result=result.transmit,
    )
    gnb = write_pusch_gnb_core(tmp_path / "gnb.h5", _config(), result)
    fapi = write_pusch_fapi_core(tmp_path / "fapi.h5", _config(), result)
    with h5py.File(ue) as artifact:
        assert len(artifact) == 4
        assert artifact["X_tf"].shape == (4, 14, 3276)
        assert artifact["x_payload_tb0"].shape == (1, 24576)
    with h5py.File(gnb) as artifact:
        assert len(artifact) == 78
        assert artifact["DataRx"].shape == (4, 14, 3276)
        assert artifact["reference_H_est0"].shape == (2, 1080, 1, 4)
        assert artifact["reference_nCov0"].shape == (2, 90, 4, 4)
        assert artifact["reference_Eq_coef0"].shape == (1080, 4, 1, 2)
        assert artifact["reference_Ree0"].shape == (2, 1080, 1)
        assert artifact["reference_eqOutLLRs0"].shape == (12, 1080, 1, 8)
        assert artifact["tb_pars"][0]["enableTfPrcd"] == 1
        assert artifact["tb_pars"][0]["lowPaprGroupNumber"] == 9
        assert artifact["tb_pars"][0]["lowPaprSequenceNumber"] == 1
    with h5py.File(fapi) as artifact:
        assert len(artifact) == 88
        assert artifact["X_tf"].shape == (4, 14, 3276)
        assert np.array_equal(
            artifact["PDU1"][0]["beamIdx"],
            np.arange(1, 5, dtype=np.uint32),
        )
