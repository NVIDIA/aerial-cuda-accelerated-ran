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

from __future__ import annotations

import copy
import multiprocessing
import pickle
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Barrier, Event
from typing import Any, cast

import pytest
import torch

import aerial_sls as sls
from aerial_sls.api import _params_builder
from aerial_sls.api import simulation as simulation_module
from aerial_sls.channel.model import ChannelDrop
from aerial_sls.channel.native.generation import LinkState as NativeLinkState
from aerial_sls.channel.native.uma import NativeUMaModel
from aerial_sls.feedback.codebook import Codebooks
from aerial_sls.geometry.ue import UePlacement
from aerial_sls.phy import default_phy_params
from aerial_sls.phy.eesm import _effective_sinr
from aerial_sls.scheduler import offload
from aerial_sls.sim_params import SimParams


@pytest.fixture(autouse=True)
def _thread_budget() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_runtime_pairs_and_immutability() -> None:
    context_type = getattr(sls, "RuntimeContext", None)
    assert context_type is not None, "simulation-owned runtime is missing"
    runtime = context_type(device="cpu", dtype=torch.float64)
    assert runtime.device == torch.device("cpu")
    assert runtime.real_dtype == torch.float64
    assert runtime.complex_dtype == torch.complex128
    with pytest.raises(FrozenInstanceError):
        runtime.dtype = torch.float32


def test_runtime_rejects_unsupported_precision() -> None:
    context_type = getattr(sls, "RuntimeContext", None)
    assert context_type is not None, "simulation-owned runtime is missing"
    with pytest.raises(ValueError, match="float32.*float64"):
        context_type(device="cpu", dtype=torch.float16)


def test_none_runtime_resolves_at_simulation_construction() -> None:
    context_type = getattr(sls, "RuntimeContext", None)
    assert context_type is not None, "simulation-owned runtime is missing"
    first = sls.Simulation(runtime=None)
    second = sls.Simulation()
    assert isinstance(first.runtime, context_type)
    assert first.runtime is not second.runtime
    assert first.runtime.real_dtype == torch.float32
    assert first.runtime.device.type == ("cuda" if torch.cuda.is_available() else "cpu")
    if first.runtime.device.type == "cuda":
        assert first.runtime.device.index is not None
    with pytest.raises(AttributeError, match="runtime"):
        first.runtime = context_type(device="cpu")


def test_phy_cache_builders_consume_owned_context() -> None:

    single = sls.RuntimeContext(device="cpu")
    double = sls.RuntimeContext(device="cpu", dtype=torch.float64)
    first = default_phy_params(single)
    second = default_phy_params(double)
    assert first is default_phy_params(single)
    assert first is not second
    assert first.bler_sinr_x.dtype == torch.float32
    assert second.bler_sinr_x.dtype == torch.float64
    assert second.tbs.dtype == torch.float64


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_seeded_runtime_matches_calibrated_snapshot(dtype: torch.dtype) -> None:
    expected = {
        torch.float32: (
            [
                6.887577056884766,
                1.9336602687835693,
                12.444873809814453,
                13.72946834564209,
                11.40100383758545,
                -3.204697370529175,
            ],
            [24072.0, 66600.0, 0.0, 29704.0, 99896.0, 9736.0],
        ),
        torch.float64: (
            [
                7.408787816336392,
                22.96885502476279,
                29.49138335226158,
                19.487884104932657,
                3.8190632013294206,
                -1.706906367667761,
            ],
            [40464.0, 0.0, 67632.0, 60448.0, 69120.0, 19976.0],
        ),
    }
    simulation = _small_simulation(dtype)
    results = simulation.run()
    sinr, tbs = expected[dtype]
    # Stored SINR allows platform roundoff while transport-block sizes remain exact.
    sinr_atol = 1e-5 if dtype == torch.float32 else 1e-12
    assert simulation.drop is not None
    torch.testing.assert_close(
        simulation.drop.geometry_sinr, torch.tensor(sinr, dtype=dtype), rtol=0, atol=sinr_atol
    )
    torch.testing.assert_close(results.user_tbs, torch.tensor([tbs], dtype=dtype), rtol=0, atol=0)
    assert simulation.scene.ues is None


def _small_simulation(
    dtype: torch.dtype, *, device: str = "cpu", scene: sls.Scene | None = None
) -> sls.Simulation:
    return sls.Simulation(
        scene=scene or sls.Scene(num_tiers=0, num_ues_cell=2),
        channel=sls.Channel(backend="native"),
        phy=sls.Phy(bandwidth_mhz=10),
        sim=sls.SimConfig(seed=41, num_slots=3),
        runtime=sls.RuntimeContext(device=device, dtype=dtype),
    )


@pytest.mark.slow
def test_different_precision_simulations_overlap_without_cross_contamination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    references = []
    for dtype in (torch.float32, torch.float64):
        simulation = _small_simulation(dtype)
        results = simulation.run()
        assert simulation.drop is not None
        assert simulation._generator is not None
        references.append(
            (
                simulation.drop.geometry_sinr.clone(),
                results.user_tbs.clone(),
                simulation._generator.get_state().clone(),
            )
        )
    barrier = Barrier(2, timeout=60)
    builder = _params_builder.build_codebooks

    def overlapped_codebooks(*args: Any, **kwargs: Any) -> Codebooks:
        barrier.wait()
        return builder(*args, **kwargs)

    monkeypatch.setattr(_params_builder, "build_codebooks", overlapped_codebooks)
    scene = sls.Scene(num_tiers=0, num_ues_cell=2)
    simulations = [
        _small_simulation(dtype, scene=scene) for dtype in (torch.float32, torch.float64)
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda simulation: simulation.run(), simulations))
    for simulation, result, (sinr, tbs, rng) in zip(simulations, results, references, strict=True):
        assert simulation.runtime is not None
        assert result.user_tbs.dtype == simulation.runtime.real_dtype
        assert simulation.drop is not None
        torch.testing.assert_close(simulation.drop.geometry_sinr, sinr, rtol=0, atol=0)
        torch.testing.assert_close(result.user_tbs, tbs, rtol=0, atol=0)
        assert simulation._generator is not None
        assert torch.equal(simulation._generator.get_state(), rng)
    assert scene.ues is None
    assert simulations[0]._placement_scene is not None
    assert simulations[1]._placement_scene is not None
    assert simulations[0]._placement_scene.ues is not simulations[1]._placement_scene.ues


@pytest.mark.parametrize("method", ["pickle", "deepcopy"])
@pytest.mark.parametrize("with_drop", [False, True])
def test_simulation_serialization_preserves_runtime_and_results(
    method: str, with_drop: bool
) -> None:
    scene = sls.Scene(num_tiers=0, num_ues_cell=1, bs_ant=(1, 1), bs_subarray=(1, 1), ue_ant=(1, 1))
    simulation = _small_simulation(torch.float64, scene=scene)
    if with_drop:
        simulation.gen_drop(seed=41)
    restored = (
        pickle.loads(pickle.dumps(simulation)) if method == "pickle" else copy.deepcopy(simulation)
    )

    assert restored.runtime == simulation.runtime
    assert restored.scene is not simulation.scene
    with pytest.raises(AttributeError, match="runtime"):
        restored.runtime = sls.RuntimeContext(device="cpu")
    expected = simulation.run()
    actual = restored.run()
    torch.testing.assert_close(actual.user_tbs, expected.user_tbs, rtol=0, atol=0)
    assert restored.drop is not None
    assert simulation.drop is not None
    torch.testing.assert_close(
        restored.drop.geometry_sinr, simulation.drop.geometry_sinr, rtol=0, atol=0
    )
    assert restored._generator is not None
    assert simulation._generator is not None
    assert torch.equal(restored._generator.get_state(), simulation._generator.get_state())


def _run_simulation_in_spawn_worker(simulation: sls.Simulation) -> torch.Tensor:
    torch.set_num_threads(2)
    return simulation.run().user_tbs


@pytest.mark.slow
def test_simulations_run_in_spawn_process_pool() -> None:
    simulations = [_small_simulation(dtype) for dtype in (torch.float32, torch.float64)]
    # A second run continues the first run's generator, so workers get unrun copies.
    unrun = [copy.deepcopy(simulation) for simulation in simulations]
    expected = [simulation.run().user_tbs.clone() for simulation in simulations]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(_run_simulation_in_spawn_worker, sim) for sim in unrun]
        actual = [future.result(timeout=60) for future in futures]
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_compiled_tensor_boundary_preserves_precision(dtype: torch.dtype, backend: str) -> None:
    from torch._dynamo.exc import BackendCompilerFailed  # noqa: PLC0415
    from torch._inductor.exc import InvalidCxxCompiler  # noqa: PLC0415

    samples = torch.tensor([[1.0, 2.0, 4.0]], dtype=dtype)
    betas = torch.tensor([2.0, 3.0], dtype=dtype)
    try:
        compiled = torch.compile(_effective_sinr, backend=backend, fullgraph=True)
        actual = compiled(samples, betas)
    except (InvalidCxxCompiler, BackendCompilerFailed) as exc:
        if not isinstance(getattr(exc, "inner_exception", exc), InvalidCxxCompiler):
            raise
        pytest.skip("Inductor requires a working C++ compiler")
    torch.testing.assert_close(actual, _effective_sinr(samples, betas))


def test_explicit_context_ignores_torch_ambient_defaults() -> None:
    runtime = sls.RuntimeContext(device="cpu", dtype=torch.float64)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with torch.device("meta"):
            simulation = sls.Simulation(runtime=runtime)
            params = simulation.build_params()
            sites = simulation.scene.bs_positions
        assert params.phy is not None
        assert params.phy.tbs.device.type == "cpu"
        assert params.phy.tbs.dtype == torch.float64
        assert params.codebooks is not None
        assert params.codebooks.rank1.device.type == "cpu"
        assert params.codebooks.rank1.dtype == torch.complex128
        assert params.subcarrier_inds.device.type == "cpu"
        assert sites.device.type == "cpu"
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.usefixtures("_fixed_native_channel")
def test_cpu_simulation_overlaps_paused_cuda_scheduler_offload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu_reference = _small_simulation(torch.float32)
    expected_cpu = cpu_reference.run().user_tbs.clone()
    cuda_reference = _small_simulation(torch.float32, device="cuda")
    expected_cuda = cuda_reference.run().user_tbs.clone()
    paused = Event()
    release = Event()
    original = offload._scheduler_host_copy

    def paused_copy(value: object) -> object:
        staged = original(value)
        if not paused.is_set():
            paused.set()
            assert release.wait(timeout=60)
        return staged

    monkeypatch.setattr(offload, "_scheduler_host_copy", paused_copy)
    cpu = _small_simulation(torch.float32)
    cuda = _small_simulation(torch.float32, device="cuda")
    with ThreadPoolExecutor(max_workers=2) as pool:
        cuda_future = pool.submit(cuda.run)
        assert paused.wait(timeout=60)
        try:
            cpu_result = pool.submit(cpu.run).result(timeout=60)
            assert cuda.runtime is not None
            probe = torch.ones(8, device=cuda.runtime.device, dtype=cuda.runtime.real_dtype)
            assert probe.device == cuda.runtime.device
            torch.testing.assert_close(cpu_result.user_tbs, expected_cpu, rtol=0, atol=0)
        finally:
            release.set()
        cuda_result = cuda_future.result(timeout=60)
    torch.testing.assert_close(cuda_result.user_tbs, expected_cuda, rtol=0, atol=0)


@pytest.fixture
def _fixed_native_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _small_simulation(torch.float32)
    source.gen_drop(seed=41)
    assert source.drop is not None
    assert source._channel_model is not None
    channels = [
        source._channel_model.gen_slot(source.drop.states, slot).clone()
        for slot in range(1, source.sim.num_slots + 1)
    ]
    assert source._generator is not None
    rng_state = source._generator.get_state().clone()

    def fixed_drop(
        model: NativeUMaModel,
        ue_placement: UePlacement,
        bs_position: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        keep_channel: bool = False,
    ) -> ChannelDrop:
        assert generator is not None
        generator.set_state(rng_state)
        assert isinstance(model._runtime.device, torch.device)
        return cast(
            ChannelDrop,
            offload.move_tensors_to_device(copy.deepcopy(source.drop), model._runtime.device),
        )

    def fixed_slot(
        model: NativeUMaModel, states: list[list[NativeLinkState | None]], islot: int
    ) -> torch.Tensor:
        return channels[islot - 1].to(
            device=model._runtime.device, dtype=model._runtime.complex_dtype, copy=True
        )

    def fixed_chunks(
        model: NativeUMaModel,
        states: list[list[NativeLinkState | None]],
        islot: int,
        *,
        chunk: int | None = None,
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        channel = fixed_slot(model, states, islot)
        yield list(range(channel.shape[0])), channel

    monkeypatch.setattr(NativeUMaModel, "gen_slot_chunks", fixed_chunks)

    # Replay CPU channel inputs to isolate offload ownership from CUDA channel variability.
    monkeypatch.setattr(NativeUMaModel, "gen_drop", fixed_drop)
    monkeypatch.setattr(NativeUMaModel, "gen_slot", fixed_slot)


def test_failed_drop_preserves_existing_placement_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    simulation = _small_simulation(torch.float32)
    simulation.gen_drop(seed=41)
    previous_drop = simulation.drop
    previous_scene = simulation._placement_scene

    def fail_preflight(_params: SimParams, **_kwargs: Any) -> None:
        raise MemoryError("injected preflight failure")

    monkeypatch.setattr(simulation_module, "check_run_memory", fail_preflight)
    with pytest.raises(MemoryError, match="injected"):
        simulation.gen_drop(seed=42)
    assert simulation.drop is previous_drop
    assert simulation._placement_scene is previous_scene
