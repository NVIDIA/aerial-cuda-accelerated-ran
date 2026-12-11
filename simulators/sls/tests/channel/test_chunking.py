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

"""CPU-only tests for channel chunk sizing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from aerial_sls import Csi, Harq, Scheduler, SimConfig, Simulation
from aerial_sls import memory as mem
from aerial_sls.api.scene import Scene
from aerial_sls.channel import Channel
from aerial_sls.channel.gpu3gpp.channel import (
    Gpu3gppChannel,
    _Gpu3gppDropState,
    _StatisticalChannel,
)
from aerial_sls.memory import (
    _CHANNEL_MULTIPLIER,
    MEMORY_SAFETY_FACTOR,
    choose_chunk,
    complex_itemsize,
    per_ue_channel_bytes,
    per_ue_chunk_bytes,
)
from aerial_sls.runtime import RuntimeContext
from aerial_sls.sim_params import SimParams


def test_whole_network_when_budget_is_ample() -> None:
    assert choose_chunk(210, per_ue_bytes=176_000_000, budget_bytes=10**12) == 210


def test_chunk_divides_num_ues_exactly() -> None:
    chunk = choose_chunk(210, per_ue_bytes=176_000_000, budget_bytes=12 * 10**9)
    assert 210 % chunk == 0, f"chunk={chunk} leaves a ragged tail"


def test_chunk_fits_the_budget() -> None:
    budget = 12 * 10**9
    per_ue = 176_000_000
    chunk = choose_chunk(210, per_ue_bytes=per_ue, budget_bytes=budget)
    assert chunk * per_ue <= budget


def test_smaller_budget_never_returns_a_larger_chunk() -> None:
    per_ue = 176_000_000
    sizes = [
        choose_chunk(210, per_ue_bytes=per_ue, budget_bytes=b)
        for b in (2 * 10**9, 6 * 10**9, 20 * 10**9, 40 * 10**9)
    ]
    assert sizes == sorted(sizes), sizes


def test_returns_one_rather_than_zero_when_budget_is_tiny() -> None:
    assert choose_chunk(210, per_ue_bytes=176_000_000, budget_bytes=1000) == 1


def test_single_ue_network() -> None:
    assert choose_chunk(1, per_ue_bytes=176_000_000, budget_bytes=10**12) == 1


def test_rejects_nonsense_inputs() -> None:
    with pytest.raises(ValueError):
        choose_chunk(0, per_ue_bytes=1, budget_bytes=1)
    with pytest.raises(ValueError):
        choose_chunk(10, per_ue_bytes=0, budget_bytes=1)


@pytest.mark.parametrize("granularity", ["subcarrier", "prb", "prbg"])
@pytest.mark.parametrize(
    "real_dtype,complex_dtype",
    [(torch.float32, torch.complex64), (torch.float64, torch.complex128)],
)
def test_channel_byte_helpers_match_materialized_rows_and_exact_chunk_budget(
    granularity: str, real_dtype: torch.dtype, complex_dtype: torch.dtype
) -> None:
    p = SimpleNamespace(
        num_cells=3,
        size_fft=32,
        n_freq=7,
        num_rx=2,
        num_tx=4,
        freq_granularity=granularity,
        runtime=RuntimeContext(device="cpu", dtype=real_dtype),
    )
    bins = 32 if granularity == "subcarrier" else 7
    row = torch.empty(3, bins, 2, 4, dtype=complex_dtype)
    measured = row.numel() * row.element_size()
    assert complex_itemsize(p.runtime) == row.element_size()
    assert per_ue_channel_bytes(cast(SimParams, p)) == measured
    assert per_ue_chunk_bytes(cast(SimParams, p)) == int(_CHANNEL_MULTIPLIER["gpu3gpp"] * measured)
    resident_per_ue = per_ue_chunk_bytes(cast(SimParams, p))
    assert choose_chunk(12, resident_per_ue, 3 * resident_per_ue) == 3
    assert choose_chunk(12, resident_per_ue, 3 * resident_per_ue - 1) == 2
    assert MEMORY_SAFETY_FACTOR > 1


def test_per_ue_chunk_bytes_is_the_calibrated_multiple_of_the_channel_row() -> None:
    class Params:
        runtime = RuntimeContext(device="cpu")
        num_cells = 21
        num_rx = 1
        num_tx = 4
        size_fft = 4096
        n_freq = 3072
        freq_granularity = "subcarrier"

    p = Params()
    base = per_ue_channel_bytes(cast(SimParams, p))
    copies = _CHANNEL_MULTIPLIER["gpu3gpp"]
    assert per_ue_chunk_bytes(cast(SimParams, p)) == int(copies * base)
    assert copies >= 3.0


def _model_and_state(
    *, tiers: int = 0, ue_cell: int = 10, runtime: RuntimeContext | None = None
) -> tuple[Gpu3gppChannel, SimParams, _Gpu3gppDropState]:
    sc = Scene(num_tiers=tiers, num_ues_cell=ue_cell)
    sc.drop_ues(seed=42)
    p = sc._build_params(
        channel=Channel(backend="gpu3gpp", freq_granularity="subcarrier"),
        runtime=runtime or RuntimeContext(device="cpu"),
    )
    st = _Gpu3gppDropState(
        chan=cast(_StatisticalChannel, None),
        num_cells=int(p.num_cells),
        num_ues=int(p.num_ues),
        size_fft=int(p.size_fft),
        num_rx=int(p.num_rx),
        num_tx=int(p.num_tx),
        n_bs_ant=int(p.num_tx),
        n_ut_ant=int(p.num_rx),
        active_cell=list(range(int(p.num_cells))),
        n_freq=int(p.size_fft),
        granularity="subcarrier",
        n_prbg_full=int(p.size_fft),
        prbg_slice=slice(0, int(p.size_fft)),
    )
    return Gpu3gppChannel(p, "UMa"), p, st


def _reserved(p: SimParams) -> int:
    return (
        mem._BASELINE_BYTES
        + int(p.num_cells) * mem._PER_CELL_BASELINE_BYTES
        + int(p.num_ues) * mem._PER_UE_STATE_BYTES
        + mem._cuda_workspace_bytes(p)
    )


@pytest.fixture
def fake_free_vram(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:

    def _set(free_bytes: int) -> None:
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda *a, **k: (int(free_bytes), int(free_bytes))
        )

    return _set


def test_auto_chunk_fits_the_free_vram_it_measured(fake_free_vram: Callable[[int], None]) -> None:
    model, p, st = _model_and_state()
    per_ue = per_ue_chunk_bytes(p)
    free = _reserved(p) + 8 * per_ue
    fake_free_vram(free)

    chunk = model._auto_chunk(st)
    assert 1 <= chunk < st.num_ues, f"chunk {chunk} ignored the constrained budget"
    assert st.num_ues % chunk == 0, f"chunk {chunk} leaves a ragged tail"
    assert chunk * per_ue + _reserved(p) <= free


def test_auto_chunk_leaves_headroom_below_what_it_could_afford(
    fake_free_vram: Callable[[int], None],
) -> None:
    model, p, st = _model_and_state()
    fake_free_vram(_reserved(p) + st.num_ues * per_ue_chunk_bytes(p))

    chunk = model._auto_chunk(st)
    assert chunk < st.num_ues, f"chunk {chunk} spent the entire nominal budget"


def test_auto_chunk_shrinks_with_free_vram(fake_free_vram: Callable[[int], None]) -> None:
    model, p, st = _model_and_state()
    per_ue = per_ue_chunk_bytes(p)
    sizes = []
    for ues in (2, 8, 20, 200):
        fake_free_vram(_reserved(p) + ues * per_ue)
        sizes.append(model._auto_chunk(st, use_cache=False))
    assert sizes == sorted(sizes), sizes


def test_auto_chunk_returns_one_when_free_vram_is_below_the_reserve(
    fake_free_vram: Callable[[int], None],
) -> None:
    model, p, st = _model_and_state()
    fake_free_vram(_reserved(p) // 2)
    assert model._auto_chunk(st) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA estimate")
def test_auto_chunk_and_the_estimate_agree_on_the_chunk(
    monkeypatch: pytest.MonkeyPatch, fake_free_vram: Callable[[int], None]
) -> None:
    model, p, st = _model_and_state(runtime=RuntimeContext(device="cuda"))
    free = _reserved(p) + 8 * per_ue_chunk_bytes(p)
    fake_free_vram(free)

    est = mem.estimate_run_memory(p)
    assert est.all_ue_channel_bytes == model._auto_chunk(st) * est.per_ue_channel_bytes


@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
def test_cpu_gpu3gpp_chunk_is_independent_of_slot_count(
    granularity: str, fake_free_vram: Callable[[int], None]
) -> None:
    p = Simulation(
        Scene(num_tiers=1, num_ues_cell=10),
        runtime=RuntimeContext(device="cpu"),
        channel=Channel(backend="gpu3gpp", freq_granularity=granularity),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        scheduler=Scheduler(algorithm="baseline"),
        harq=Harq(mode="chase"),
        sim=SimConfig(duplex="TDD", tdd_pattern="DDDSU", num_slots=1000),
    ).build_params()
    assert p.runtime.device is not None
    assert isinstance(p.runtime.device, torch.device)
    assert p.runtime.device.type == "cpu"
    initial = mem.estimate_run_memory(p, chunk=30)
    fake_free_vram(initial.total_bytes + initial.scheduler_history_bytes)
    state = SimpleNamespace(num_ues=p.num_ues, chunk=0)
    chunks = []
    host_estimates = []

    for slots in (1000, 5000, 10000):
        params = replace(p, num_slots=slots)
        model = Gpu3gppChannel(params, "UMa")
        chunks.append(model._auto_chunk(cast(_Gpu3gppDropState, state), use_cache=False))
        host_estimates.append(mem.estimate_run_memory(params, chunk=30).host_bytes)

    assert chunks[0] > 1
    assert chunks == [chunks[0]] * len(chunks)
    assert host_estimates[0] < host_estimates[1] < host_estimates[2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA estimate")
def test_auto_sized_estimate_does_not_block_its_own_chunk(
    monkeypatch: pytest.MonkeyPatch, fake_free_vram: Callable[[int], None]
) -> None:
    model, p, st = _model_and_state(runtime=RuntimeContext(device="cuda"))
    for ues in (8, 20, 200):
        free = _reserved(p) + ues * per_ue_chunk_bytes(p)
        fake_free_vram(free)
        assert model._auto_chunk(st, use_cache=False) >= 1
        est = mem.estimate_run_memory(p)
        assert est.total_bytes <= free, (
            f"budget of {ues} UEs: estimate {est.total_bytes / 1e9:.2f} GB exceeds the "
            f"{free / 1e9:.2f} GB it sized the chunk against — check_run_memory would "
            "block a run the autosizer just declared fits"
        )


def test_auto_chunk_caches_per_drop_and_use_cache_false_re_derives(
    fake_free_vram: Callable[[int], None],
) -> None:
    model, p, st = _model_and_state()
    per_ue = per_ue_chunk_bytes(p)
    fake_free_vram(_reserved(p) + 40 * per_ue)
    first = model._auto_chunk(st)
    assert st.chunk == first

    fake_free_vram(_reserved(p) + 2 * per_ue)
    assert model._auto_chunk(st) == first, "cached chunk must not change mid-drop"
    assert model._auto_chunk(st, use_cache=False) < first
    assert st.chunk == first, "use_cache=False must not clobber the cache"
