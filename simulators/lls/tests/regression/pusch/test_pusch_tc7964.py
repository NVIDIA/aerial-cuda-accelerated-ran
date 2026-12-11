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

"""TC7964 eight-layer shared-group beamforming GPU execution gates."""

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


def test_tc7964_resolves_eight_layers_in_one_group() -> None:
    configs = _case_configs(_manifest(7964))
    assert len(configs) == 4
    assert [config.ue_group_index for config in configs] == [0] * 4
    assert [config.allocation.layers for config in configs] == [2] * 4
    assert [config.dmrs.port_indices for config in configs] == [
        (1, 2),
        (3, 4),
        (5, 6),
        (7, 8),
    ]
    assert all(config.static_dynamic_beamforming_enabled for config in configs)
    assert [config.channel.output_antennas for config in configs] == [16] * 4


@pytest.mark.gpu
def test_tc7964_joint_frontend_decodes_and_preserves_physical_grid(
    tmp_path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    configs = _case_configs(_manifest(7964))
    result = PuschMultiUePlan(
        configs,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    assert len(result.group_frontends) == 1
    frontend = result.group_frontends[0]
    assert frontend.receive_grid.shape == (3276, 14, 8)
    assert frontend.equalizer.symbols.shape == (3276, 10, 8)
    assert result.users[0].physical_receive_grid is not None
    assert result.users[0].physical_receive_grid.shape == (3276, 14, 16)
    assert all(
        torch.equal(user.receiver.decoded_transport_block, user.payload)
        for user in result.users
    )
    assert all(int(user.receiver.transport_block_error) == 0 for user in result.users)

    gnb = write_pusch_gnb_core_multi(tmp_path / "gnb.h5", configs, result)
    fapi = write_pusch_fapi_core_multi(tmp_path / "fapi.h5", configs, result)
    with h5py.File(gnb) as artifact:
        assert artifact["gnb_pars"][0]["nUserGroups"] == 1
        assert artifact["gnb_pars"][0]["numTb"] == 4
        assert artifact["gnb_pars"][0]["numBbuLayers"] == 8
        assert "X_tf" not in artifact
        assert artifact["X_ULPIA_input_fp16"].shape == (8, 14, 3276)
        assert artifact["reference_H_est0"].shape == (2, 3276, 8, 8)
        assert artifact["reference_Eq_coef0"].shape == (3276, 8, 8, 2)
        assert artifact["reference_Ree0"].shape == (2, 3276, 8)
        assert artifact["reference_X_est0"].shape == (8, 10, 3276)
    with h5py.File(fapi) as artifact:
        assert artifact["nPdu"][0, 0] == 4
        assert artifact["DBT_real"].shape == (64, 1024)
        assert all(
            artifact[f"PDU{index}"][0]["numPRGs"] == 137 for index in range(1, 5)
        )
