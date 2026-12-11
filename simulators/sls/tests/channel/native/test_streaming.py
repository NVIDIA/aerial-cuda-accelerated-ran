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

"""Native channel residency and seeded equivalence across real UE chunks."""

from __future__ import annotations

import weakref
from dataclasses import replace
from weakref import ReferenceType

import pytest
import torch

import aerial_sls as sls
from aerial_sls import Simulation, engine, memory
from aerial_sls.channel.native import uma
from aerial_sls.channel.native.generation import LinkState, build_batched_link_state
from aerial_sls.channel.native.uma import AttachPrep, NativeUMaModel
from aerial_sls.feedback.warmup import warmup_channel
from aerial_sls.sim_params import SimParams

# Under perfect CSI some drops deliver nothing in three slots, so throughput checks pin one that does.
_DELIVERING_DROP_SEED = 10


def _simulation(
    device: str = "cpu", dtype: torch.dtype = torch.float32, coherence: int = 1
) -> Simulation:
    return sls.Simulation(
        sls.Scene(num_tiers=0, num_ues_cell=2, bs_ant=(2, 2), bs_subarray=(1, 1)),
        channel=sls.Channel(backend="native", coherence_slots=coherence),
        phy=sls.Phy(bandwidth_mhz=10),
        scheduler=sls.Scheduler(num_threads=1),
        sim=sls.SimConfig(num_slots=3, seed=7),
        runtime=sls.RuntimeContext(device=device, dtype=dtype),
    )


@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", torch.float32), ("cpu", torch.float64), ("cuda", torch.float32)],
)
def test_chunks_preserve_dense_values_without_calling_dense_generation(
    monkeypatch: pytest.MonkeyPatch, device: str, dtype: torch.dtype
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    simulation = _simulation(device, dtype)
    simulation.gen_drop(seed=7)
    model = simulation._channel_model
    assert isinstance(model, NativeUMaModel)
    assert model is not None
    assert simulation.drop is not None
    reference = model.gen_slot(simulation.drop.states, 7)

    def reject_dense(*args: object, **kwargs: object) -> None:
        pytest.fail("streaming allocated the dense channel first")

    monkeypatch.setattr(model, "gen_slot", reject_dense)
    chunks = list(model.gen_slot_chunks(simulation.drop.states, 7, chunk=4))
    assert [ids for ids, _ in chunks] == [[0, 1, 2, 3], [4, 5]]
    actual = torch.cat([h for _, h in chunks])
    assert actual.dtype == reference.dtype and actual.device == reference.device
    if device == "cuda":
        tolerance = {"rtol": 1e-5, "atol": 2e-6}
    else:
        # CPU thread splits leave a few products to ATen's scalar tail, which rounds unlike SIMD.
        peak = float(reference.abs().max())
        tolerance = {"rtol": 0, "atol": 8 * torch.finfo(dtype).eps * peak}
    torch.testing.assert_close(actual, reference, rtol=tolerance["rtol"], atol=tolerance["atol"])


def test_drop_streams_by_default_and_retention_is_explicit() -> None:
    streamed, retained = _simulation(), _simulation()
    streamed.gen_drop(seed=7)
    retained.gen_drop(seed=7, keep_channel=True)
    assert streamed.drop is not None
    assert streamed.drop.H == []
    assert retained.drop is not None
    assert len(retained.drop.H) == 6
    for field in ("geometry_sinr", "coupling_loss", "serving_cell"):
        torch.testing.assert_close(getattr(streamed.drop, field), getattr(retained.drop, field))
    assert retained._channel_model is not None
    assert streamed._channel_model is not None
    torch.testing.assert_close(
        streamed._channel_model.gen_slot(streamed.drop.states, 5),
        retained._channel_model.gen_slot(retained.drop.states, 5),
        rtol=0,
        atol=0,
    )


@pytest.fixture
def ample_host_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "_available_host_bytes", lambda: 1 << 30)


def _record_initial_channels(monkeypatch: pytest.MonkeyPatch) -> list[ReferenceType[torch.Tensor]]:
    channels = []
    generate = uma.generate_cirs_ue_accel

    def record(
        p: SimParams,
        prep: AttachPrep,
        ue: int,
        *,
        islot: int = 1,
        select_strong_interferers: bool = False,
        strong_interferers: torch.Tensor | None = None,
        serving_cell: int | None = None,
        generator: torch.Generator | None = None,
        ofdm_convention: bool = True,
        link_chunk: int = 0,
    ) -> tuple[torch.Tensor, list[LinkState | None]]:
        channel, states = generate(
            p,
            prep,
            ue,
            islot=islot,
            select_strong_interferers=select_strong_interferers,
            strong_interferers=strong_interferers,
            serving_cell=serving_cell,
            generator=generator,
            ofdm_convention=ofdm_convention,
            link_chunk=link_chunk,
        )
        channels.append(weakref.ref(channel))
        return channel, states

    monkeypatch.setattr(uma, "generate_cirs_ue_accel", record)
    return channels


def _channel_bytes(reference: ReferenceType[torch.Tensor]) -> int:
    channel = reference()
    assert channel is not None
    return channel.numel() * channel.element_size()


def test_cpu_warmup_reuses_attachment_channels_and_releases_them(
    monkeypatch: pytest.MonkeyPatch, ample_host_memory: None
) -> None:
    channels = _record_initial_channels(monkeypatch)
    simulation = _simulation()
    simulation.gen_drop()
    assert simulation.drop is not None
    assert simulation.drop.H == []
    observed = []

    def reject_regeneration(*args: object, **kwargs: object) -> None:
        pytest.fail("initial CSI regenerated the attachment channels")

    monkeypatch.setattr(simulation._channel_model, "gen_slot_chunks", reject_regeneration)

    def collect(
        params: SimParams,
        ue: int,
        range_loss: torch.Tensor,
        channel: torch.Tensor,
        serving_cell: int,
    ) -> None:
        assert channel is channels[ue]()
        assert simulation.drop is not None
        torch.testing.assert_close(range_loss, simulation.drop.range_loss[:, ue])
        assert serving_cell == int(simulation.drop.serving_cell[ue])
        observed.append(ue)

    assert simulation._channel_model is not None
    warmup_channel(
        simulation.build_params(), simulation.drop, simulation._channel_model, feedback_fn=collect
    )
    assert observed == list(range(6))
    expected_bytes = sum(_channel_bytes(ref) for ref in channels)
    assert simulation.drop.release_channel() == expected_bytes
    assert simulation.drop.release_channel() == 0
    assert all(ref() is None for ref in channels)


@pytest.mark.parametrize(("margin_bytes", "cache_fits"), [(-1024, False), (1024, True)])
def test_cpu_warmup_cache_applies_one_memory_safety_margin(
    monkeypatch: pytest.MonkeyPatch, margin_bytes: int, cache_fits: bool
) -> None:
    channels = _record_initial_channels(monkeypatch)
    simulation = _simulation()
    params = simulation.build_params()
    estimate = memory.estimate_run_memory(params, chunk=params.num_ues)
    cache_bytes = params.num_ues * memory.per_ue_channel_bytes(params)
    available = estimate.total_bytes + int(memory.MEMORY_SAFETY_FACTOR * cache_bytes) + margin_bytes
    monkeypatch.setattr(memory, "_available_host_bytes", lambda: available)
    simulation.gen_drop()
    assert simulation.drop is not None
    assert bool(simulation.drop._warmup_channels) is cache_fits
    assert all((ref() is not None) == cache_fits for ref in channels)


def test_cpu_warmup_cache_does_not_crowd_out_the_run_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _record_initial_channels(monkeypatch)
    simulation = _simulation()
    params = simulation.build_params()
    available = memory.estimate_run_memory(params, chunk=params.num_ues).total_bytes + 1024
    monkeypatch.setattr(memory, "_available_host_bytes", lambda: available)
    assert memory.channel_chunk_size(params) == params.num_ues
    simulation.gen_drop(seed=_DELIVERING_DROP_SEED)
    assert all(ref() is None for ref in channels)
    assert simulation.run().user_tbs.sum() > 0


def test_coherent_cpu_warmup_uses_the_existing_slot_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    channels = _record_initial_channels(monkeypatch)
    simulation = _simulation(coherence=4)
    simulation.gen_drop()
    assert all(ref() is None for ref in channels)
    model = simulation._channel_model
    assert isinstance(model, NativeUMaModel)
    assert model is not None
    assert simulation.drop is not None
    first = next(model.gen_slot_chunks(simulation.drop.states, 1))[1]
    second = next(model.gen_slot_chunks(simulation.drop.states, 2))[1]
    assert second is first


@pytest.mark.parametrize("failure_stage", [None, "init_sim_state", "_initialize_feedback"])
def test_cpu_run_releases_initial_channels_even_if_setup_fails(
    monkeypatch: pytest.MonkeyPatch, failure_stage: str | None, ample_host_memory: None
) -> None:
    channels = _record_initial_channels(monkeypatch)
    simulation = _simulation()
    simulation.gen_drop(seed=_DELIVERING_DROP_SEED)
    assert all(ref() is not None for ref in channels)
    if failure_stage:

        def fail(*args: object, **kwargs: object) -> None:
            raise ValueError("injected feedback failure")

        monkeypatch.setattr(engine, failure_stage, fail)
        with pytest.raises(ValueError, match="injected feedback failure"):
            simulation.run()
    else:
        assert simulation.run().user_tbs.sum() > 0
    assert all(ref() is None for ref in channels)


def test_more_slots_can_release_optional_channels_to_pass_preflight(
    monkeypatch: pytest.MonkeyPatch, ample_host_memory: None
) -> None:
    channels = _record_initial_channels(monkeypatch)
    simulation = _simulation()
    simulation.gen_drop()
    cached_bytes = sum(_channel_bytes(ref) for ref in channels)
    monkeypatch.setattr(
        memory,
        "_available_host_bytes",
        lambda: 2_000_000_000 + (cached_bytes if all(ref() is None for ref in channels) else 0),
    )

    class ReadyToRunError(Exception):
        pass

    def stop_before_allocations(*args: object, **kwargs: object) -> None:
        raise ReadyToRunError

    monkeypatch.setattr(
        "aerial_sls.api.simulation.run_attached_simulation", stop_before_allocations
    )
    with pytest.raises(ReadyToRunError):
        simulation.run(num_slots=2_601_753)
    assert simulation.drop is not None
    assert simulation.drop.H == []
    assert all(ref() is None for ref in channels)


def test_implicit_drop_reserves_the_overridden_run_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    channels = _record_initial_channels(monkeypatch)
    simulation = _simulation()
    simulation.phy = sls.Phy(bandwidth_mhz=100)

    def available() -> int:
        resident = sum(_channel_bytes(ref) for ref in channels if ref() is not None)
        return 2_000_000_000 - resident

    monkeypatch.setattr(memory, "_available_host_bytes", available)

    class ReadyToRunError(Exception):
        pass

    def stop_before_allocations(params: SimParams, *args: object, **kwargs: object) -> None:
        memory.check_run_memory(params, channel_state_allocated=True)
        raise ReadyToRunError

    monkeypatch.setattr(
        "aerial_sls.api.simulation.run_attached_simulation", stop_before_allocations
    )
    with pytest.raises(ReadyToRunError):
        simulation.run(num_slots=264_574)
    assert channels and all(ref() is None for ref in channels)


def test_new_drop_can_discard_the_previous_optional_channel_cache(
    monkeypatch: pytest.MonkeyPatch, ample_host_memory: None
) -> None:
    channels = _record_initial_channels(monkeypatch)
    simulation = _simulation()
    simulation.gen_drop(seed=7)
    first_drop = simulation.drop
    cached_bytes = sum(_channel_bytes(ref) for ref in channels)
    minimum = memory.estimate_run_memory(simulation.build_params(), chunk=1).total_bytes
    monkeypatch.setattr(
        memory,
        "_available_host_bytes",
        lambda: minimum - 1024 + (cached_bytes if all(ref() is None for ref in channels) else 0),
    )
    simulation.gen_drop(seed=17)
    assert simulation.drop is not first_drop
    assert all(ref() is None for ref in channels)


def test_automatic_chunking_and_preflight_share_the_host_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _simulation()
    params = simulation.build_params()
    minimum = memory.estimate_run_memory(params, chunk=1).total_bytes
    monkeypatch.setattr(memory, "_available_host_bytes", lambda: minimum)
    assert memory.channel_chunk_size(params) == 1
    assert memory.check_run_memory(params).total_bytes <= minimum
    simulation.gen_drop(seed=_DELIVERING_DROP_SEED)
    resident_minimum = memory.estimate_run_memory(
        params, chunk=1, channel_state_allocated=True
    ).total_bytes
    monkeypatch.setattr(memory, "_available_host_bytes", lambda: resident_minimum)
    assert simulation.drop is not None
    assert simulation._channel_model is not None
    chunks = list(simulation._channel_model.gen_slot_chunks(simulation.drop.states, 1))
    assert len(chunks) == params.num_ues
    assert all(len(ids) == h.shape[0] == 1 for ids, h in chunks)
    result = simulation.run()
    assert result.user_tbs.sum() > 0


def test_chunks_preserve_coherence_and_inactive_ue_rows() -> None:
    simulation = _simulation(coherence=2)
    simulation.gen_drop()
    model = simulation._channel_model
    assert isinstance(model, NativeUMaModel)
    assert simulation.drop is not None
    states = [list(row) for row in simulation.drop.states]
    states[2] = [None] * len(states[2])
    states[4][1] = None
    model._batched_state = build_batched_link_state(states, model._p.size_fft)
    assert model is not None
    first = torch.cat([h for _, h in model.gen_slot_chunks(states, 1, chunk=1)])
    second = torch.cat([h for _, h in model.gen_slot_chunks(states, 2, chunk=4)])
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert torch.count_nonzero(first[2]) == 0
    assert torch.count_nonzero(first[4, 1]) == 0
    model._p = replace(model._p, channel_coherence_slots=1)
    assert model is not None
    third = torch.cat([h for _, h in model.gen_slot_chunks(states, 3, chunk=4)])
    assert not torch.equal(first, third)


def test_nonpositive_chunk_is_rejected() -> None:
    simulation = _simulation()
    simulation.gen_drop()
    assert simulation.drop is not None
    assert simulation._channel_model is not None
    with pytest.raises(ValueError, match="chunk"):
        list(simulation._channel_model.gen_slot_chunks(simulation.drop.states, 1, chunk=0))


def test_explicit_dense_retention_respects_memory_check_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _simulation()

    def reject_memory(*args: object, **kwargs: object) -> None:
        raise MemoryError("injected low memory")

    monkeypatch.setattr("aerial_sls.api.simulation.check_run_memory", reject_memory)
    with pytest.raises(MemoryError, match="injected low memory"):
        simulation.gen_drop(keep_channel=True)
    simulation.gen_drop(keep_channel=True, skip_memory_check=True)
    assert simulation.drop is not None
    assert len(simulation.drop.H) == simulation.build_params().num_ues


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_native_cuda_peak_fits_chunk_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    simulation = sls.Simulation(
        sls.Scene(num_tiers=1, num_ues_cell=2),
        channel=sls.Channel(backend="native"),
        phy=sls.Phy(bandwidth_mhz=100),
        scheduler=sls.Scheduler(num_threads=1),
        sim=sls.SimConfig(num_slots=2, seed=7),
        runtime=sls.RuntimeContext(device="cuda"),
    )
    params = simulation.build_params()
    estimate = memory.estimate_run_memory(params, chunk=1)
    original_size = memory.channel_chunk_size
    selected = []

    def constrained_size(p: SimParams, *, channel_state_allocated: bool = False) -> int:
        budget = memory.estimate_run_memory(
            p, chunk=1, channel_state_allocated=channel_state_allocated
        ).total_bytes
        size = original_size(
            p, available_bytes=budget, channel_state_allocated=channel_state_allocated
        )
        selected.append(size)
        return size

    monkeypatch.setattr("aerial_sls.channel.native.uma.channel_chunk_size", constrained_size)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    simulation.gen_drop()
    simulation.run()
    torch.cuda.synchronize()
    assert selected and set(selected) == {1}
    assert torch.cuda.max_memory_allocated() <= estimate.total_bytes


def test_coherence_cache_is_reused_when_all_ues_fit_and_released_for_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _simulation(coherence=4)
    simulation.gen_drop()
    model = simulation._channel_model
    assert isinstance(model, NativeUMaModel)
    assert simulation.drop is not None
    states = simulation.drop.states
    assert model is not None
    first = next(model.gen_slot_chunks(states, 1, chunk=len(states)))[1]

    def reject_dense(*args: object, **kwargs: object) -> None:
        pytest.fail("coherence cache was not reused")

    monkeypatch.setattr(model, "gen_slot", reject_dense)
    second = next(model.gen_slot_chunks(states, 2, chunk=len(states)))[1]
    assert second is first
    streamed = torch.cat([h for _, h in model.gen_slot_chunks(states, 3, chunk=1)])
    torch.testing.assert_close(streamed, first, rtol=0, atol=0)
    assert model._slot_block_cache is None


def test_automatic_selection_reuses_valid_cache_after_available_ram_decreases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _simulation(coherence=4)
    simulation.gen_drop()
    model = simulation._channel_model
    assert isinstance(model, NativeUMaModel)
    params = simulation.build_params()
    assert simulation.drop is not None
    states = simulation.drop.states
    available = (
        memory.estimate_run_memory(
            params, chunk=params.num_ues, channel_state_allocated=True
        ).total_bytes
        + 1024
    )
    monkeypatch.setattr(memory, "_available_host_bytes", lambda: available)
    assert model is not None
    first = next(model.gen_slot_chunks(states, 1))[1]
    assert first.shape[0] == params.num_ues

    available -= first.numel() * first.element_size()
    assert memory.channel_chunk_size(params, channel_state_allocated=True) < params.num_ues
    second = next(model.gen_slot_chunks(states, 2))[1]
    assert second is first

    following_block = torch.cat([h for _, h in model.gen_slot_chunks(states, 5)])
    assert model._slot_block_cache is None
    assert not torch.equal(following_block, first)
