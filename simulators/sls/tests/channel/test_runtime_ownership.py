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

"""Channel tensor kernels preserve their owners' device and precision."""

from __future__ import annotations

import math

import pytest
import torch

from aerial_sls import Channel, Phy, Scene, Simulation
from aerial_sls.channel.gpu3gpp.channel import Gpu3gppChannel
from aerial_sls.channel.native.antenna import gcs_to_lcs, upa_array_factor
from aerial_sls.channel.native.generation import LinkState, update_cir_accel
from aerial_sls.channel.native.pathloss import los_probability, los_probability_value
from aerial_sls.channel.native.uma import NativeUMaModel
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.runtime import RuntimeContext


def test_antenna_factors_preserve_input_precision() -> None:
    angles = torch.tensor([0.2, 0.8], dtype=torch.float64)
    field, steering = upa_array_factor(2, 2, angles, angles + 1, 0.3, 2, 12, 1, 0.5)
    assert field.dtype == torch.float64
    assert steering.dtype == torch.complex128
    converted = gcs_to_lcs(angles + 1, angles, 0.3, 0.2, 0.1)
    assert all(t.dtype == torch.float64 for t in converted)


def test_cir_evolution_preserves_cached_link_precision() -> None:
    link = LinkState(
        max_doppler_freq=1.0,
        n_cl=1,
        m_r=1,
        n_taps=1,
        expv=torch.tensor([[0.5]], dtype=torch.float64),
        pg=torch.ones(1, dtype=torch.float64),
        kp=torch.ones(1, 1, 1, 1, dtype=torch.complex128),
        subcl_taps=torch.zeros(3, 2, dtype=torch.long),
        cl_taps=torch.zeros(1, dtype=torch.long),
        tap_assign=torch.zeros(1, 1, dtype=torch.long),
        has_los=False,
    )
    evolved = update_cir_accel(link, False, 0.1)
    assert evolved.dtype == torch.complex128
    torch.testing.assert_close(
        evolved[0, 0, 0], torch.exp(torch.tensor(0.1j * torch.pi, dtype=torch.complex128))
    )


def test_los_probability_preserves_input_precision() -> None:
    probability = los_probability_value(
        torch.tensor([100.0], dtype=torch.float64),
        torch.tensor([1.5], dtype=torch.float64),
    )
    assert probability.dtype == torch.float64


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32, torch.float64])
def test_los_draw_promotes_integer_distances_and_preserves_floating_stream(
    dtype: torch.dtype,
) -> None:
    distances = torch.full((64,), 36, dtype=dtype)
    heights = torch.full((64,), 1.5)
    generator = torch.Generator().manual_seed(42)
    reference_generator = torch.Generator().manual_seed(42)
    draw_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    probability = 0.5 + 0.5 * math.exp(-1)
    expected = torch.rand(64, generator=reference_generator, dtype=draw_dtype) < probability

    actual = los_probability(distances, heights, "UMi", generator=generator)

    assert actual.dtype == torch.bool
    assert actual.device == distances.device
    assert torch.equal(actual, expected)
    assert torch.equal(generator.get_state(), reference_generator.get_state())


def _small_simulation(
    dtype: torch.dtype, backend: str = "native", device: str = "cpu"
) -> Simulation:
    return Simulation(
        Scene(num_tiers=0, num_ues_cell=1, bs_ant=(1, 1), bs_subarray=(1, 1), ue_ant=(1, 1)),
        channel=Channel(
            backend=backend, freq_granularity="prbg" if backend == "gpu3gpp" else "subcarrier"
        ),
        phy=Phy(bandwidth_mhz=10),
        runtime=RuntimeContext(device=device, dtype=dtype),
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:1",
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2, reason="needs second CUDA device"
            ),
        ),
    ],
)
def test_native_models_keep_their_precision_after_another_model_runs(device: str) -> None:
    first = _small_simulation(torch.float64, device=device)
    second = _small_simulation(torch.float32, device=device)
    first.gen_drop(seed=17)
    assert first.drop is not None
    assert isinstance(first._channel_model, NativeUMaModel)
    before = first._channel_model.gen_slot(first.drop.states, 3).clone()
    second.gen_drop(seed=23)
    assert second.drop is not None
    assert second._channel_model is not None
    second._channel_model.gen_slot(second.drop.states, 3)
    assert first._channel_model is not None
    after = first._channel_model.gen_slot(first.drop.states, 3)
    assert before.dtype == after.dtype == torch.complex128
    assert first.runtime is not None
    assert after.device == first.runtime.device
    for simulation in (first, second):
        assert isinstance(simulation._channel_model, NativeUMaModel)
        assert simulation.drop is not None

        cached = simulation._channel_model._batched_state
        assert cached is not None
        assert simulation.runtime is not None
        assert cached.kp.dtype == simulation.runtime.complex_dtype
        assert cached.expv.dtype == simulation.runtime.real_dtype
        assert cached.kp.device == cached.expv.device == simulation.runtime.device
        for states in simulation.drop.states:
            for link in states:
                if link is not None:
                    assert link.kp.dtype == simulation.runtime.complex_dtype
                    assert link.expv.dtype == simulation.runtime.real_dtype
                    assert link.kp.device == link.expv.device == simulation.runtime.device
    tolerance = {"rtol": 0, "atol": 0} if device == "cpu" else {}
    torch.testing.assert_close(
        after, before, rtol=tolerance.get("rtol"), atol=tolerance.get("atol")
    )


@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gpu_backend_keeps_compute_device_when_current_device_changes(
    device: str, dtype: torch.dtype
) -> None:
    pytest.importorskip("gpu3gppchan")
    cp = pytest.importorskip("cupy")
    simulation = _small_simulation(dtype, backend="gpu3gpp", device=device)
    p = simulation.build_params()
    generator = torch.Generator(device="cpu").manual_seed(7)
    bs = place_base_station_sites(p.num_tiers, p.isd, runtime=p.runtime)
    placement = place_user_equipment(p, bs, generator=generator)
    with torch.cuda.device(1), cp.cuda.Device(1):
        model = Gpu3gppChannel.for_scenario("UMa", p)
    with torch.cuda.device(0), cp.cuda.Device(0):
        drop = model.gen_drop(placement, bs, generator=generator)
        output = model.gen_slot(drop.states, islot=2)
        assert torch.cuda.current_device() == 0
        assert cp.cuda.runtime.getDevice() == 0
    assert output.device == p.runtime.device
    assert output.dtype == p.runtime.complex_dtype
    assert torch.isfinite(output).all()
    assert model._state is not None
    assert model._state.cfr_buf is not None
    assert all(buffer.device.id == 1 for buffer in model._state.cfr_buf)
