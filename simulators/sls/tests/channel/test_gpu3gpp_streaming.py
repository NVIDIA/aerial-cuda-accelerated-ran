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

"""GPU tests for chunked gpu3gpp generation."""

from __future__ import annotations

from typing import Literal, overload

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import memory as mem
from aerial_sls.channel.gpu3gpp import channel as channel_mod
from aerial_sls.channel.gpu3gpp.channel import Gpu3gppChannel, _Gpu3gppDropState
from aerial_sls.channel.model import ChannelDrop, _compute_attach_fields
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.memory import MEMORY_SAFETY_FACTOR
from aerial_sls.runtime import RuntimeContext
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams

if not torch.cuda.is_available():  # pragma: no cover - environment gate
    pytest.skip("gpu3gpp backend needs a CUDA GPU", allow_module_level=True)

pytest.importorskip("gpu3gppchan")
cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.slow


@overload
def _model_and_states(
    num_ues_cell: int = 4, *, with_drop: Literal[False] = False, keep_channel: bool = False
) -> tuple[Gpu3gppChannel, list[list[_Gpu3gppDropState]], SimParams]: ...


@overload
def _model_and_states(
    num_ues_cell: int = 4, *, with_drop: Literal[True], keep_channel: bool = False
) -> tuple[Gpu3gppChannel, list[list[_Gpu3gppDropState]], SimParams, ChannelDrop]: ...


def _model_and_states(
    num_ues_cell: int = 4, *, with_drop: bool = False, keep_channel: bool = False
) -> (
    tuple[Gpu3gppChannel, list[list[_Gpu3gppDropState]], SimParams]
    | tuple[Gpu3gppChannel, list[list[_Gpu3gppDropState]], SimParams, ChannelDrop]
):
    p = sim_params(
        runtime=RuntimeContext(device="cuda"),
        num_tiers=0,
        num_ues_cell=num_ues_cell,
        bw_dl_mhz=10,
        ue_speed_kmh=3.0,
        channel_coherence_slots=1,
        build_codebook=False,
        build_phy=False,
    )
    model = Gpu3gppChannel.for_scenario("UMa", p)
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    g = make_generator(7, "cpu")
    placement = place_user_equipment(p, bs_pos, generator=g)
    drop = model.gen_drop(placement, bs_pos, generator=g, keep_channel=keep_channel)
    return (model, drop.states, p, drop) if with_drop else (model, drop.states, p)


@pytest.mark.parametrize("chunk", [1, 2, 6, 12])
def test_chunks_reassemble_to_match_gen_slot(chunk: int) -> None:
    model, states, p = _model_and_states()
    reference = model.gen_slot(states, islot=3)

    got = torch.zeros_like(reference)
    seen = []
    for ue_ids, h_chunk in model.gen_slot_chunks(states, islot=3, chunk=chunk):
        assert h_chunk.shape[0] == len(ue_ids)
        got[ue_ids] = h_chunk
        seen.extend(ue_ids)

    assert sorted(seen) == list(range(p.num_ues)), "chunks must cover every UE exactly once"
    assert seen == sorted(seen), "chunks must be emitted in ascending UE order"
    torch.testing.assert_close(got, reference, rtol=2e-5, atol=2e-10)


def test_gen_slot_signature_and_shape_unchanged() -> None:
    model, states, p = _model_and_states()
    h = model.gen_slot(states, islot=1)
    assert h.shape == (p.num_ues, p.num_cells, p.size_fft, p.num_rx, p.num_tx)
    assert h.is_cuda


def test_chunk_iterator_live_buffers_scale_with_chunk() -> None:
    model, states, _ = _model_and_states()
    pool = cp.get_default_memory_pool()

    sizes = {}
    for chunk in (2, 12):
        model.release_buffers()
        pool.free_all_blocks()
        for _ue_ids, _h in model.gen_slot_chunks(states, islot=2, chunk=chunk):
            pass
        sizes[chunk] = pool.used_bytes()

    assert sizes[2] < sizes[12], f"live cupy allocations did not scale with chunk: {sizes}"


def test_gen_slot_holds_only_one_dense_channel() -> None:
    model, states, _p = _model_and_states()

    model.gen_slot(states, islot=1)  # warm the cupy buffers out of the measurement
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()

    h = model.gen_slot(states, islot=2)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    dense = h.element_size() * h.nelement()

    assert peak < 1.5 * dense, f"gen_slot peaked at {peak / dense:.2f}x its dense output"


def test_gen_slot_refuses_a_dense_channel_that_will_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, states, p = _model_and_states()
    h = model.gen_slot(states, islot=1)
    assert h.shape[0] == p.num_ues

    half = h.element_size() * h.nelement() // 2
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a, **_k: (half, 40 * 1024**3))
    with pytest.raises(MemoryError, match="gen_slot_chunks"):
        model.gen_slot(states, islot=1)


def test_gen_drop_keep_channel_refuses_a_channel_that_will_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _model, _states, p, drop = _model_and_states(with_drop=True, keep_channel=True)
    assert len(drop.H) == p.num_ues  # un-patched: the guard must not trip here

    dense = p.num_ues * drop.H[0].element_size() * drop.H[0].nelement()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a, **_k: (dense // 2, 40 * 1024**3))
    with pytest.raises(MemoryError, match="keep_channel"):
        _model_and_states(with_drop=True, keep_channel=True)


def test_gen_drop_keep_channel_charges_the_cfr_buffer_too(monkeypatch: pytest.MonkeyPatch) -> None:
    model, states, p, drop = _model_and_states(with_drop=True, keep_channel=True)
    per_ue = drop.H[0].element_size() * drop.H[0].nelement()
    dense = p.num_ues * per_ue

    free = int(MEMORY_SAFETY_FACTOR * dense) + per_ue // 2
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a, **_k: (free, 40 * 1024**3))
    assert model._auto_chunk(states[0][0], use_cache=False) == 1
    assert MEMORY_SAFETY_FACTOR * dense <= free, "fake free VRAM must clear the channel on its own"

    with pytest.raises(MemoryError, match="keep_channel"):
        _model_and_states(with_drop=True, keep_channel=True)


def test_gen_slot_sizes_its_own_chunk_after_allocating_the_dense_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, states, _p = _model_and_states()
    st = states[0][0]

    for _ue_ids, _h in model.gen_slot_chunks(states, islot=2):
        pass
    cached = st.chunk
    assert cached, "the streaming path must populate the per-drop chunk cache"

    calls = []
    real_choose = mem.choose_chunk

    def spy(num_ues: int, per_ue_bytes: int, budget_bytes: int) -> int:
        calls.append(torch.cuda.memory_allocated())
        return real_choose(num_ues, per_ue_bytes, budget_bytes)

    monkeypatch.setattr(channel_mod, "choose_chunk", spy)

    before = torch.cuda.memory_allocated()
    h = model.gen_slot(states, islot=2)

    assert calls, "gen_slot reused the cached chunk instead of re-deriving it"
    assert calls[0] >= before + h.element_size() * h.nelement(), (
        "gen_slot sized its chunk before allocating the dense output"
    )
    assert st.chunk == cached, "gen_slot must not clobber the streaming cache"


def test_doppler_evolution_survives_chunking() -> None:
    model, states, _ = _model_and_states()
    h1 = torch.cat([h for _i, h in model.gen_slot_chunks(states, islot=1, chunk=2)])
    h9 = torch.cat([h for _i, h in model.gen_slot_chunks(states, islot=9, chunk=2)])
    assert not torch.equal(h1, h9), "channel did not evolve between slots"


def test_attach_fields_identical_chunked_vs_whole() -> None:
    model, states, p = _model_and_states()
    h_full = model.gen_slot(states, islot=1)
    prop_loss = torch.zeros(p.num_cells, p.num_ues)

    whole = _compute_attach_fields(p, [(list(range(p.num_ues)), h_full)], prop_loss, states)
    chunked = _compute_attach_fields(
        p,
        [(ids, h_full[ids]) for ids in ([0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11])],
        prop_loss,
        states,
    )

    for key in ("serving_cell", "geometry_sinr", "coupling_loss", "rsrp_serving", "r_cov_weak"):
        assert torch.equal(whole[key], chunked[key]), f"{key} differs across chunking"


def test_gen_drop_leaves_h_empty_by_default() -> None:
    _model, _states, _p, drop = _model_and_states(with_drop=True)
    assert drop.H == []
    assert drop.serving_cell.shape == (_p.num_ues,)
    assert torch.isfinite(drop.geometry_sinr).all()


def test_keep_channel_survives_chunk_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(channel_mod, "choose_chunk", lambda *_a, **_k: 3)

    model, _states, p, drop = _model_and_states(with_drop=True, keep_channel=True)
    assert drop.states[0][0].chunk == 3, "the forced chunk did not reach gen_drop"
    assert len(drop.H) == p.num_ues
    torch.testing.assert_close(
        torch.stack(drop.H),
        model.gen_slot(drop.states, 1),
        rtol=2e-5,
        atol=2e-10,
    )


def test_dense_guard_empties_the_cache_before_refusing(monkeypatch: pytest.MonkeyPatch) -> None:
    model, states, p = _model_and_states()
    h = model.gen_slot(states, islot=1)
    dense = h.element_size() * h.nelement()
    del h

    emptied = []
    real_empty_cache = torch.cuda.empty_cache
    reads = []

    def fake_mem_get_info(*_a: object, **_k: object) -> tuple[int, int]:
        reads.append(len(reads))
        return (dense // 2 if len(reads) == 1 else 40 * 1024**3, 40 * 1024**3)

    def spy_empty_cache() -> None:
        emptied.append(True)
        real_empty_cache()

    monkeypatch.setattr(torch.cuda, "empty_cache", spy_empty_cache)
    monkeypatch.setattr(torch.cuda, "mem_get_info", fake_mem_get_info)

    h2 = model.gen_slot(states, islot=1)
    assert h2.shape[0] == p.num_ues
    assert emptied, "the guard refused without first releasing torch's cached blocks"
