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

"""TC7889 per-PRG channel-estimation and multi-group GPU gates."""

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


def test_tc7889_resolves_lls_per_prg_groups() -> None:
    configs = _case_configs(_manifest(7889))
    assert len(configs) == 3
    assert [config.ue_group_index for config in configs] == [0, 1, 1]
    assert [config.allocation.layers for config in configs] == [2, 1, 2]
    assert [config.allocation.rb_start for config in configs] == [0, 80, 80]
    assert [config.allocation.rb_size for config in configs] == [63, 63, 63]
    assert [config.prg_size for config in configs] == [2, 4, 4]
    assert [config.num_prgs for config in configs] == [32, 16, 16]
    assert all(config.per_prg_channel_estimation_enabled for config in configs)


@pytest.mark.gpu
def test_tc7889_gpu_decodes_and_writes_per_prg_abi(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    configs = _case_configs(_manifest(7889))
    result = PuschMultiUePlan(
        configs,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)

    assert len(result.group_frontends) == 1
    assert result.group_frontends[0].user_indices == (1, 2)
    assert [user.receiver.receive_grid.shape[-1] for user in result.users] == [2, 3, 3]
    assert all(user.physical_receive_grid.shape[-1] == 16 for user in result.users)
    assert all(
        torch.equal(user.receiver.decoded_transport_block, user.payload)
        for user in result.users
    )
    assert all(int(user.receiver.transport_block_error) == 0 for user in result.users)

    gnb = write_pusch_gnb_core_multi(tmp_path / "gnb.h5", configs, result)
    fapi = write_pusch_fapi_core_multi(tmp_path / "fapi.h5", configs, result)
    with h5py.File(gnb) as artifact:
        assert artifact["X_ULPIA_input_fp16"].shape == (3, 14, 3276)
        assert artifact["Noise_pwr"].shape == (63, 16, 16)
        assert artifact["gnb_pars"][0]["nUserGroups"] == 2
        assert artifact["gnb_pars"][0]["numTb"] == 3
        assert artifact["gnb_pars"][0]["enablePerPrgChEst"] == 1
        assert artifact["ueGrp_pars"]["prgSize"].tolist() == [2, 4]
        assert artifact["ueGrp_pars"]["enablePerPrgChEst"].tolist() == [1, 1]
    with h5py.File(fapi) as artifact:
        assert artifact["Alg_Config"][0]["enablePerPrgChEst"] == 1
        assert [artifact[f"PDU{index}"][0]["prgSize"] for index in range(1, 4)] == [
            2,
            4,
            4,
        ]
        assert all(
            artifact[f"PDU{index}"][0]["enable_prg_chest"] == 1 for index in range(1, 4)
        )
