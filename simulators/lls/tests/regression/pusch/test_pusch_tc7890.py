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

"""High-density static/dynamic-beamforming PUSCH gates."""

from __future__ import annotations

import h5py
import pytest
import torch

from aerial_lls.artifacts import write_pusch_fapi_core_multi
from aerial_lls.artifacts.pusch import _quantize_sinr
from aerial_lls.pusch import PuschMultiUePlan
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)
from aerial_lls.runtime import ExecutionPolicy


def test_tc7890_tc7894_resolve_lls_high_density_groups() -> None:
    tc7890 = _case_configs(_manifest(7890))
    tc7892 = _case_configs(_manifest(7892))
    tc7893 = _case_configs(_manifest(7893))
    tc7894 = _case_configs(_manifest(7894))

    assert len(tc7890) == 16
    assert [config.ue_group_index for config in tc7890] == list(range(16))
    assert all(config.allocation.layers == 2 for config in tc7890)
    assert tc7890[0].channel.matrix_rng_seed == 1000
    assert tc7890[0].channel.matrix_rng_offset == 0

    assert len(tc7892) == 64
    assert len({config.ue_group_index for config in tc7892}) == 16
    assert {config.allocation.layers for config in tc7892} == {1, 2}

    assert [len(tc7893), len(tc7894)] == [2, 2]
    assert all(config.allocation.layers == 4 for config in (*tc7893, *tc7894))
    assert [
        tc7893[0].carrier.grid_resource_blocks,
        tc7894[0].carrier.grid_resource_blocks,
    ] == [
        106,
        106,
    ]
    assert [tc7893[0].allocation.rb_size, tc7894[0].allocation.rb_size] == [
        106,
        53,
    ]


def test_tc7890_uses_lls_multi_ue_sinr_half_step_rule() -> None:
    config = _case_configs(_manifest(7890))[0]
    value = (1000.5 - 0.002) * 0.002
    assert _quantize_sinr(value, config, ue_count=1) == 1001
    assert _quantize_sinr(value, config, ue_count=16) == 1000


@pytest.mark.gpu
def test_tc7890_gpu_decodes_and_serializes_final_fapi_sinr(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    configs = _case_configs(_manifest(7890))
    result = PuschMultiUePlan(
        configs,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)

    assert result.group_frontends == ()
    assert len(result.users) == 16
    assert all(
        torch.equal(user.receiver.decoded_transport_block, user.payload)
        for user in result.users
    )
    assert all(int(user.receiver.transport_block_error) == 0 for user in result.users)

    fapi = write_pusch_fapi_core_multi(tmp_path / "fapi.h5", configs, result)
    with h5py.File(fapi) as artifact:
        assert artifact["nPdu"][0, 0] == 16
        assert artifact["IND16"][0]["sinrdB"] == 21409
        assert artifact["IND16"][0]["sinrdB_ehq"] == 21409
