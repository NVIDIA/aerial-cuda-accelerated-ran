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

"""TC7713 aggregate-PDU GPU execution and artifact closure gates."""

from __future__ import annotations

import h5py
import pytest
import torch

from aerial_lls.artifacts import write_pusch_ue_cuphy_multi
from aerial_lls.pusch import PuschMultiUePlan, PuschWorkflowSpec
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)
from aerial_lls.runtime import EntityIds, ExecutionPolicy
from aerial_lls.sim.drivers.uplink.pusch import PuschWorkflowDriver


def test_tc7713_resolves_two_pdus_on_one_physical_ue() -> None:
    configs = _case_configs(_manifest(7713))
    assert len(configs) == 2
    assert [config.ue_index for config in configs] == [0, 0]
    assert [config.ue_group_index for config in configs] == [0, 1]
    assert [config.allocation.rb_start for config in configs] == [0, 137]
    assert [config.allocation.rb_size for config in configs] == [137, 136]
    assert [config.coding.transport_block_size for config in configs] == [
        1_277_992,
        622_760,
    ]


def test_tc7713_declares_one_fapi_configuration_per_pdu() -> None:
    configs = _case_configs(_manifest(7713))
    control = PuschWorkflowDriver().create_slot_control(
        PuschWorkflowSpec("multi_ue", configs),
        None,
        lambda _ue_index: EntityIds(),
    )
    assert tuple(value.config_id for value in control.fapi.configurations) == (
        "cfg-pusch-7713-0",
        "cfg-pusch-7713-1",
    )
    assert tuple(value.configuration_id for value in control.fapi.ul_tti_requests) == (
        "cfg-pusch-7713-0",
        "cfg-pusch-7713-1",
    )


@pytest.mark.gpu
def test_tc7713_uses_one_channel_and_writes_aggregate_ue_artifact(
    tmp_path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    configs = _case_configs(_manifest(7713))
    result = PuschMultiUePlan(
        configs,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    assert torch.equal(result.users[0].channel_matrix, result.users[1].channel_matrix)
    assert all(
        user.transmit.resource_grid.device.type == "cuda" for user in result.users
    )
    assert result.raw_receive_grid.device.type == "cuda"

    destination = write_pusch_ue_cuphy_multi(
        tmp_path / "TVnr_7713_PUSCH_UE_CUPHY_s0p1.h5",
        configs,
        result,
    )
    with h5py.File(destination) as artifact:
        assert set(artifact) == {
            "PM_W_tb0",
            "PM_W_tb1",
            "PuschParams_tb0",
            "PuschParams_tb1",
            "X_tf",
            "x_payload_tb0",
            "x_payload_tb1",
        }
        assert artifact["PuschParams_tb0"][0]["idxUE"] == 0
        assert artifact["PuschParams_tb1"][0]["idxUE"] == 0
        assert artifact["x_payload_tb0"].shape == (1, 1_277_992)
        assert artifact["x_payload_tb1"].shape == (1, 622_760)
