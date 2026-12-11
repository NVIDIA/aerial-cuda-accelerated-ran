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

"""Pinned LLS UL receive-beamforming closure for TC7339."""

from __future__ import annotations

import hashlib

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.artifacts import write_pusch_gnb_core_multi
from aerial_lls.pusch import PuschMultiUePlan
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)
from aerial_lls.runtime import ExecutionPolicy

DATA_RX_SHA256 = "c234ee44b7d67267acaa3f8c7e916ff7d5b945a0b32af6b154a3ac36113ca616"


def test_tc7339_resolves_physical_antennas_and_detector_streams() -> None:
    configs = _case_configs(_manifest(7339))
    assert len(configs) == 4
    assert all(config.ul_receive_beamforming_enabled for config in configs)
    assert all(config.channel.output_antennas == 32 for config in configs)
    assert all(config.cell_config_ports == 8 for config in configs)
    assert [config.allocation.layers for config in configs] == [1, 1, 2, 4]


@pytest.mark.gpu
def test_tc7339_gpu_rx_beamforming_matches_lls_received_iq(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    configs = _case_configs(_manifest(7339))
    result = PuschMultiUePlan(
        configs,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)

    assert result.raw_receive_grid.shape == (3276, 14, 8)
    assert all(user.channel_matrix.shape == (4, 32) for user in result.users)
    assert all(int(user.receiver.transport_block_error) == 0 for user in result.users)
    destination = write_pusch_gnb_core_multi(tmp_path / "tc7339.h5", configs, result)
    with h5py.File(destination) as artifact:
        received = np.ascontiguousarray(artifact["DataRx"][()])
        assert hashlib.sha256(received.tobytes()).hexdigest() == DATA_RX_SHA256
        assert artifact["gnb_pars"][0]["nRx"] == 8
