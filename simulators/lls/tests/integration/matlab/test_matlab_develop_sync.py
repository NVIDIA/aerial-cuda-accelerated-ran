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

"""Focused contracts for behavior ported from the develop MATLAB model."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from aerial_lls.channel.cdl_generator import _gen_cdl2, _get_optional_scalar
from aerial_lls.channel.genie import _genie_channel_numpy
from aerial_lls.pdsch.performance_config import configure_performance_cdl
from aerial_lls.pusch.config_catalog import CFG as PUSCH_CFG
from aerial_lls.sim.configuration.cfgChan import cfgChan


def test_genie_uses_snapshot_without_interpolating_between_batches() -> None:
    channel = SimpleNamespace(
        CDL_updateRateType="perSymbol",
        CDL2_runtimeModel="continuous-rays",
        chanMatrix=np.array([[[[1.0, 3.0, 5.0]]]], dtype=np.complex128),
        T_samp=1.0,
        NbatchSamp=1,
        delay=0.0,
        gain=1.0,
    )
    carrier = SimpleNamespace(Nfft=4, N_sc=4)

    response = _genie_channel_numpy(
        Chan=channel,
        current_time=0.0,
        carrier=carrier,
        centers=np.array([0.0, 1.5, 2.5]),
    )

    assert response.shape == (4, 3, 1, 1)
    np.testing.assert_array_equal(response[0, :, 0, 0], [1.0, 3.0, 5.0])


def test_cdl_los_phase_must_be_a_real_scalar() -> None:
    channel = SimpleNamespace(CDL2_LOSInitialPhase=37.0 + 1.0j)
    with pytest.raises(ValueError, match="finite real scalar"):
        _get_optional_scalar(channel, "CDL2_LOSInitialPhase", 0.0)


def test_cdl_rejects_array_geometry_inconsistent_with_link_antennas() -> None:
    channel = cfgChan()
    channel.type = "CDL"
    channel.link_direction = "Downlink"
    channel.f_samp = 1e6
    channel.T_samp = 1e-6
    channel.Nin = 5
    channel.Nout = 2
    system = SimpleNamespace(SimCtrl=SimpleNamespace(N_frame=0.001))

    with pytest.raises(ValueError, match="array geometry yields"):
        _gen_cdl2(channel, system, torch_device=None)


def test_mmimo_cdl_ue_array_matches_matlab_topology() -> None:
    one_user = SimpleNamespace(type="CDLA30-10")
    two_users = SimpleNamespace(type="CDLA30-10")

    configure_performance_cdl(one_user, customized=False, users=1)
    configure_performance_cdl(two_users, customized=False, users=2)

    assert one_user.UE_AntArraySize == [1, 1, 2]
    assert two_users.UE_AntArraySize == [1, 1, 1]


def test_pusch_7419_uses_develop_mcs_25() -> None:
    row = next(row for row in PUSCH_CFG if row[0] == 7419)
    assert row[2] == 25


def test_multi_slot_rejects_mixed_configuration_seeds(monkeypatch, tmp_path) -> None:
    multi_slot = importlib.import_module("aerial_lls.sim.runsim.multi_slot")
    monkeypatch.setattr(
        multi_slot, "_validate_runtime_document", lambda _document, _system: None
    )
    (tmp_path / "first.yaml").write_text("SimCtrl:\n  seed: 1\n")
    (tmp_path / "second.yaml").write_text("SimCtrl:\n  seed: 2\n")
    schedule = tmp_path / "schedule.yaml"
    schedule.write_text(
        "SCHED:\n  - config:\n      - channels: [first.yaml, second.yaml]\n"
    )

    with pytest.raises(ValueError, match="same seed"):
        multi_slot.runSim_multiSlot(schedule)
