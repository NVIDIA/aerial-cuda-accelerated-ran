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

"""TC7891 64-PDU, 16-group MU-MIMO GPU execution gates."""

from __future__ import annotations

import h5py
import pytest
import torch

from aerial_lls.artifacts import (
    write_pusch_fapi_core_multi,
    write_pusch_gnb_core_multi,
)
from aerial_lls.pusch import PuschMultiUePlan
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)
from aerial_lls.runtime import ExecutionPolicy


def test_tc7891_resolves_sixteen_four_ue_groups() -> None:
    configs = _case_configs(_manifest(7891))
    assert len(configs) == 64
    assert [config.ue_group_index for config in configs] == [
        group for group in range(16) for _ in range(4)
    ]
    assert all(config.allocation.layers == 2 for config in configs)
    assert [config.dmrs.port_indices for config in configs[:4]] == [
        (1, 2),
        (3, 4),
        (5, 6),
        (7, 8),
    ]
    assert configs[0].channel.matrix_rng_seed == 0
    assert configs[0].channel.matrix_rng_offset == 0


@pytest.mark.gpu
def test_tc7891_joint_groups_decode_and_serialize(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    configs = _case_configs(_manifest(7891))
    result = PuschMultiUePlan(
        configs,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    assert len(result.group_frontends) == 16
    assert all(
        frontend.receive_grid.shape[-1] == 8 for frontend in result.group_frontends
    )
    assert all(
        torch.equal(user.receiver.decoded_transport_block, user.payload)
        for user in result.users
    )
    assert all(int(user.receiver.transport_block_error) == 0 for user in result.users)

    gnb = write_pusch_gnb_core_multi(tmp_path / "gnb.h5", configs, result)
    fapi = write_pusch_fapi_core_multi(tmp_path / "fapi.h5", configs, result)
    with h5py.File(gnb) as artifact:
        assert len(artifact) == 723
        assert artifact["gnb_pars"][0]["nUserGroups"] == 16
        assert artifact["gnb_pars"][0]["numTb"] == 64
        assert artifact["gnb_pars"][0]["numBbuLayers"] == 8
        assert artifact["ueGrp_pars"].shape == (16,)
        assert artifact["ueGrp_pars"][0]["UePrmIdxs"].tolist() == [0, 1, 2, 3]
        assert artifact["ueGrp_pars"][-1]["UePrmIdxs"].tolist() == [60, 61, 62, 63]
        assert artifact["X_ULPIA_input_fp16"].shape == (8, 14, 3276)
        assert artifact["Ree_inv_ULPIA_input"].shape == (273, 8, 12)
        assert artifact["reference_H_est0"].shape == (144, 8, 8)
        assert artifact["reference_H_est15"].shape == (324, 8, 8)
    with h5py.File(fapi) as artifact:
        assert len(artifact) == 659
        assert artifact["nPdu"][0, 0] == 64
        assert artifact["DBT_real"].shape == (64, 1024)
