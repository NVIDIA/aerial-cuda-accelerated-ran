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

"""Actual CDL producers keep borrowed random state, units and path-level records."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aerial_lls.channel import cdl_generator as cdl
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.sim.configuration.cfgChan import cfgChan


def _cdl_inputs(profile, explicit):
    channel = cfgChan()
    channel.type = "CDL"
    channel.DelayProfile = profile
    channel.link_direction = "Downlink"
    channel.f_samp = 1e6
    channel.T_samp = 1e-6
    channel.Nin = channel.Nout = 2
    channel.gNB_AntArraySize = [1, 1, 2]
    channel.UE_AntArraySize = [1, 1, 2]
    channel.CDL2_updateRateHz = 100000
    channel.CDL2_savePathGains = True
    if explicit:
        dpa, _, _ = cdl._load_profile(channel, profile)
        count = dpa.shape[0]
        channel.CDL2_InitialPhases = np.linspace(-170, 170, count * 20 * 4).reshape(
            count, 20, 4
        )
        channel.CDL2_RayCoupling = np.broadcast_to(
            np.arange(1, 21)[None, :, None], (count, 20, 3)
        ).copy()
        channel.CDL2_LOSInitialPhase = 37.0
    system = struct(
        SimCtrl=struct(N_frame=0.01, matlabRngStream=np.random.RandomState(42))
    )
    return channel, system


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
@pytest.mark.parametrize("profile", ["CDL-A", "CDL-D"])
@pytest.mark.parametrize("explicit", [False, True])
def test_cdl_records_reuse_real_random_buffers_and_units(
    monkeypatch, backend, profile, explicit
):
    if backend == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    channel, system = _cdl_inputs(profile, explicit)
    random_buffers = []
    common_records = []
    producer = cdl._resolve_random_state

    def resolve(**kwargs):
        result = producer(**kwargs)
        random_buffers.append(result)
        return result

    monkeypatch.setattr(cdl, "_resolve_random_state", resolve)
    entry_name = (
        "_generate_cdl_diffuse_coefficients"
        if backend == "numpy"
        else "_generate_cdl2_realization"
    )
    entry = getattr(cdl, entry_name)

    def observe(**kwargs):
        initialization = kwargs["initialization"]
        assert initialization.phase_radians is random_buffers[0][0]
        assert initialization.ray_coupling is random_buffers[0][1]
        records = tuple(
            kwargs[k] for k in ("clusters", "initialization", "sampling", "motion")
        )
        if common_records:
            assert all(
                left is right
                for left, right in zip(records, common_records[0], strict=True)
            )
        common_records.append(records)
        assert kwargs["sampling"].time_seconds.dtype == np.float64
        return entry(**kwargs)

    monkeypatch.setattr(cdl, entry_name, observe)
    los_observed = []
    if backend != "numpy":
        los_entry = cdl._generate_cdl_los_tensor_coefficients

        def observe_los(**kwargs):
            arrays = kwargs["arrays"]
            expected = torch.deg2rad(
                torch.tensor(
                    channel.gNB_AntPolarizationAngles,
                    device=backend,
                    dtype=torch.float64,
                )
            )
            torch.testing.assert_close(
                arrays.bs_slant_radians, expected, rtol=0, atol=0
            )
            assert arrays.bs_positions.device.type == (
                "cuda" if backend == "cuda:0" else "cpu"
            )
            assert kwargs["motion"].velocity_direction.shape == (3,)
            los_observed.append(arrays)
            return los_entry(**kwargs)

        monkeypatch.setattr(cdl, "_generate_cdl_los_tensor_coefficients", observe_los)
    with RuntimeConfig.create(
        device="cpu" if backend == "numpy" else backend,
        fidelity="exact",
        precision="fp64",
    ).activated():
        result = cdl._gen_cdl2(
            channel,
            system,
            torch_device=None if backend == "numpy" else torch.device(backend),
        )
    assert result is channel
    assert len(random_buffers) == 1
    assert common_records
    assert channel.chanMatrix.shape[:2] == (2, 2)
    assert channel.CDL2_pathGains.shape[0] == 10
    assert bool(los_observed) is (backend != "numpy" and profile == "CDL-D")
