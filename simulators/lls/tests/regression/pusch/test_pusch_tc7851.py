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

"""TC7851 shared-group MU-MIMO GPU execution and artifact gates."""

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


def test_tc7851_resolves_four_ues_in_one_group() -> None:
    configs = _case_configs(_manifest(7851))
    assert len(configs) == 4
    assert [config.ue_index for config in configs] == [0, 1, 2, 3]
    assert [config.ue_group_index for config in configs] == [0, 0, 0, 0]
    assert [config.dmrs.port_indices for config in configs] == [
        (1,),
        (2,),
        (3,),
        (4,),
    ]
    assert [config.num_prgs for config in configs] == [137] * 4


@pytest.mark.gpu
def test_tc7851_joint_frontend_decodes_and_writes_one_group(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    configs = _case_configs(_manifest(7851))
    result = PuschMultiUePlan(
        configs,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    assert len(result.group_frontends) == 1
    assert result.group_frontends[0].equalizer.symbols.shape == (3276, 7, 4)
    assert all(
        torch.equal(user.receiver.decoded_transport_block, user.payload)
        for user in result.users
    )
    assert all(int(user.receiver.transport_block_error) == 0 for user in result.users)

    gnb = write_pusch_gnb_core_multi(tmp_path / "gnb.h5", configs, result)
    fapi = write_pusch_fapi_core_multi(tmp_path / "fapi.h5", configs, result)
    with h5py.File(gnb) as artifact:
        assert len(artifact) == 98
        assert artifact["gnb_pars"][0]["nUserGroups"] == 1
        assert artifact["gnb_pars"][0]["numTb"] == 4
        assert artifact["gnb_pars"][0]["numBbuLayers"] == 4
        assert artifact["ueGrp_pars"].shape == (1,)
        assert artifact["ueGrp_pars"][0]["UePrmIdxs"].tolist() == [0, 1, 2, 3]
        assert artifact["reference_H_est0"].shape == (3276, 4, 4)
        assert artifact["reference_Eq_coef0"].shape == (3276, 4, 4, 1)
        assert artifact["reference_X_est0"].shape == (4, 7, 3276)
    with h5py.File(fapi) as artifact:
        assert artifact["nPdu"][0, 0] == 4
        assert all(
            artifact[f"PDU{index}"][0]["numPRGs"] == 137 for index in range(1, 5)
        )
