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

"""TC7233 multi-UE/FDM GPU execution and artifact closure gates."""

from __future__ import annotations

import hashlib

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.artifacts import (
    write_pusch_fapi_core_multi,
    write_pusch_gnb_core_multi,
    write_pusch_ue_cuphy_multi,
)
from aerial_lls.pusch import PuschMultiUePlan
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)
from aerial_lls.runtime import ExecutionPolicy


def _digest(value: torch.Tensor) -> str:
    array = np.ascontiguousarray(value.detach().cpu().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def test_tc7233_resolves_both_lls_ues() -> None:
    configs = _case_configs(_manifest(7233))
    assert len(configs) == 2
    assert [config.rnti for config in configs] == [0, 1]
    assert [config.ue_index for config in configs] == [0, 1]
    assert [config.ue_group_index for config in configs] == [0, 1]
    assert [config.channel.rng_seed for config in configs] == [7233, 7234]
    assert [config.allocation.rb_start for config in configs] == [0, 100]
    assert [config.allocation.rb_size for config in configs] == [60, 60]


def test_separate_group_fdm_catalog_resolves_every_lls_pdu() -> None:
    expected = {
        7155: (3, [0, 91, 181], [2, 2, 2]),
        7233: (2, [0, 100], [1, 1]),
        7297: (4, [0, 20, 0, 20], [2, 2, 2, 2]),
        7329: (
            16,
            [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 210, 220, 230, 240, 250],
            [1, 2] * 8,
        ),
    }
    for case_id, (count, starts, layers) in expected.items():
        configs = _case_configs(_manifest(case_id))
        assert len(configs) == count
        assert [config.ue_index for config in configs] == list(range(count))
        assert [config.ue_group_index for config in configs] == list(range(count))
        assert [config.allocation.rb_start for config in configs] == starts
        assert [config.allocation.layers for config in configs] == layers


@pytest.mark.gpu
def test_tc7233_gpu_and_multi_pdu_artifacts_match_frozen_boundaries(
    tmp_path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    configs = _case_configs(_manifest(7233))
    result = PuschMultiUePlan(
        configs,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    assert [_digest(user.payload) for user in result.users] == [
        "730a1f629793cbbf4c535a8deedea1d280a76553d2ead3af8227b5589a4c05ac",
        "11702655f320ef4e5938bbe82bf9c4a61ada8ec074edf190c0c8aedfb74ed803",
    ]
    assert [_digest(user.transmit.resource_grid) for user in result.users] == [
        "fcd0746f738e4a7df5803b489f70fc994e07c14c949daa8ad8adbb323aa0bf88",
        "6b2930e7525e922340f6d5ccfd07427196695b4c655eed689a90708503a3633c",
    ]
    assert all(
        torch.equal(user.receiver.decoded_transport_block, user.payload)
        for user in result.users
    )
    assert all(int(user.receiver.transport_block_error) == 0 for user in result.users)
    assert {user.transmit.resource_grid.device.type for user in result.users} == {
        "cuda"
    }
    assert result.raw_receive_grid.device.type == "cuda"

    ue = write_pusch_ue_cuphy_multi(tmp_path / "ue.h5", configs, result)
    gnb = write_pusch_gnb_core_multi(tmp_path / "gnb.h5", configs, result)
    fapi = write_pusch_fapi_core_multi(tmp_path / "fapi.h5", configs, result)
    with h5py.File(ue) as artifact:
        assert len(artifact) == 4
        assert artifact["PuschParams_tb0"][0]["idxUE"] == 1
    with h5py.File(gnb) as artifact:
        assert len(artifact) == 110
        assert artifact["gnb_pars"][0]["nUserGroups"] == 2
        assert artifact["gnb_pars"][0]["numTb"] == 2
        assert artifact["ueGrp_pars"].shape == (2,)
        assert artifact["tb_pars"].shape == (2,)
        assert artifact["StartPrb"][()].tolist() == [[0, 100]]
        assert artifact["reference_cfoEst"].dtype == np.dtype("<f4")
        assert np.array_equal(
            artifact["reference_cfoEst"][()], np.ones((1, 14), dtype="<f4")
        )
    with h5py.File(fapi) as artifact:
        assert len(artifact) == 92
        assert artifact["nPdu"][0, 0] == 2
        assert artifact["PDU1"][0]["lastPuschPdu"] == 0
        assert artifact["PDU2"][0]["lastPuschPdu"] == 1
        assert artifact["PDU2"][0]["idxUE"] == 1
        assert artifact["IND2"][0]["idxPdu"] == 2
