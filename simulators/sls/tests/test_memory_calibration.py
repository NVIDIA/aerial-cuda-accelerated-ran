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

"""Calibration: the memory estimate must bracket what a real run actually allocates.

``tests/test_memory_estimate.py`` only checks the estimate against fixed thresholds,
which is why a 4x under-prediction shipped unnoticed: nothing compared it to a run.
These tests do the comparison end-to-end on CUDA.

The invariant is one-sided by design. Under-estimating is a bug — the pre-flight
check passes and the run then dies with a raw ``torch.cuda.OutOfMemoryError``, which
is exactly what :mod:`aerial_sls.memory` exists to prevent. Over-estimating merely
costs headroom, so the upper bound is loose.
"""

from __future__ import annotations

import importlib.util
from typing import cast

import pytest
import torch

from aerial_sls import Csi, RuntimeContext, SimConfig
from aerial_sls import memory as mem
from aerial_sls.api.scene import Scene
from aerial_sls.api.simulation import Simulation
from aerial_sls.channel import Channel
from aerial_sls.channel.model import ChannelModel
from aerial_sls.engine import _warmup_uplink

cu3 = importlib.util.find_spec("gpu3gppchan") is not None
gpu = torch.cuda.is_available()

pytestmark = pytest.mark.skipif(not (cu3 and gpu), reason="needs CUDA + gpu3gppchan")

if cu3 and gpu:
    import cupy

#: CUDA context, cuBLAS handles and gpu3gpp's non-pool allocations — VRAM neither
#: torch's allocator nor the cupy pool reports, so it must be added back by hand.
#: Measured as device VRAM minus (torch peak + cupy pool): 0.88 GB at 3 cells,
#: 1.55 GB at 21 cells. Same shape as the estimator's own baseline, measured
#: independently of it.
_CONTEXT_FIXED_BYTES = 750_000_000
_CONTEXT_PER_CELL_BYTES = 40_000_000


@pytest.fixture
def cuda_fp32() -> RuntimeContext:
    """Return this run's CUDA float32 context."""
    return RuntimeContext(device="cuda")


def _run_and_measure(
    granularity: str,
    ue_cell: int,
    slots: int = 2,
    tiers: int = 0,
    *,
    expected_chunk: int | None = None,
    runtime: RuntimeContext | None = None,
) -> tuple[int, int]:
    """Return (estimate_bytes, observed_peak_bytes) for a small gpu3gpp run.

    The observed peak is torch's peak **plus the cupy pool** plus the CUDA
    context allowance. ``torch.cuda.max_memory_allocated()`` alone is not enough:
    gpu3gpp writes its CFR buffer through cupy, which torch's allocator never sees,
    so torch stats report ~1.2x the channel where the GPU actually holds ~2.6x —
    the under-estimate this file exists to catch would sail through.

    Device-wide ``mem_get_info`` sampling would capture all of it, but it also
    captures every *other* process on the GPU (the xdist workers running the rest
    of this suite), so it is not usable as a test measurement.
    """
    sc = Scene(num_tiers=tiers, num_ues_cell=ue_cell)
    sc.drop_ues(seed=42, runtime=runtime)
    sim = Simulation(
        sc, channel=Channel(backend="gpu3gpp", freq_granularity=granularity), runtime=runtime
    )
    p = sim.build_params(num_slots=slots)
    est = mem.estimate_run_memory(p)

    pool = cupy.get_default_memory_pool()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    pool.free_all_blocks()
    sim.gen_drop(seed=0, skip_memory_check=True)
    if expected_chunk is not None:
        assert sim.drop is not None
        assert sim.drop.states[0][0].chunk == expected_chunk
    sim.run(num_slots=slots, verbose=False, skip_memory_check=True)
    context = _CONTEXT_FIXED_BYTES + p.num_cells * _CONTEXT_PER_CELL_BYTES
    observed = torch.cuda.max_memory_allocated() + pool.total_bytes() + context
    return est.total_bytes, observed


@pytest.mark.slow
@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
def test_estimate_is_not_exceeded_by_a_real_run(
    cuda_fp32: RuntimeContext, granularity: str
) -> None:
    """The estimate must be >= what the run actually allocates. Under is a bug."""
    est, observed = _run_and_measure(granularity, ue_cell=10, runtime=cuda_fp32)
    assert est >= observed, (
        f"{granularity}: estimate {est / 1e9:.2f} GB UNDER-predicts observed "
        f"{observed / 1e9:.2f} GB — check_run_memory would pass a run that then OOMs"
    )


@pytest.mark.slow
def test_estimate_is_not_exceeded_at_tier1(cuda_fp32: RuntimeContext) -> None:
    """Tier-1 prbg: 21 cells, and almost all of the run is the per-cell baseline.

    Tier-0 cannot catch a wrong per-cell term (3 cells x 40 MB is noise); here it
    is 0.84 GB of a ~1.9 GB run. Kept at 2 UEs/cell so the subcarrier sibling of
    this config — which needs ~17 GB — is not required to fit in CI.
    """
    est, observed = _run_and_measure("prbg", ue_cell=2, tiers=1, runtime=cuda_fp32)
    assert est >= observed, (
        f"tier-1 prbg: estimate {est / 1e9:.2f} GB UNDER-predicts observed "
        f"{observed / 1e9:.2f} GB — the per-cell baseline term is too small"
    )


@pytest.mark.slow
def test_streaming_estimate_is_not_exceeded_at_tier1_subcarrier(cuda_fp32: RuntimeContext) -> None:
    est, observed = _run_and_measure("subcarrier", ue_cell=2, tiers=1, runtime=cuda_fp32)
    assert est >= observed, (
        f"tier-1 subcarrier: estimate {est / 1e9:.2f} GB UNDER-predicts observed "
        f"{observed / 1e9:.2f} GB — the chunk residency term is too small"
    )


@pytest.mark.slow
def test_estimate_is_not_exceeded_when_chunking_actually_engages(
    cuda_fp32: RuntimeContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mem, "choose_chunk", lambda *_a, **_k: 14)
    monkeypatch.setattr("aerial_sls.channel.gpu3gpp.channel.choose_chunk", lambda *_a, **_k: 14)
    est, observed = _run_and_measure(
        "subcarrier", ue_cell=2, tiers=1, expected_chunk=14, runtime=cuda_fp32
    )
    assert est >= observed, (
        f"chunked subcarrier: estimate {est / 1e9:.2f} GB UNDER-predicts observed "
        f"{observed / 1e9:.2f} GB — _CHANNEL_MULTIPLIER['gpu3gpp'] is too small"
    )


@pytest.mark.slow
@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
def test_tdd_sounding_attachment_fits_streaming_estimate(
    cuda_fp32: RuntimeContext, monkeypatch: pytest.MonkeyPatch, granularity: str
) -> None:
    monkeypatch.setattr(mem, "choose_chunk", lambda *_args: 1)
    monkeypatch.setattr("aerial_sls.channel.gpu3gpp.channel.choose_chunk", lambda *_args: 1)
    simulation = Simulation(
        Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(backend="gpu3gpp", freq_granularity=granularity),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        sim=SimConfig(duplex="TDD", direction="dl", tdd_pattern="DDDSU"),
        runtime=cuda_fp32,
    )
    p = simulation.build_params(num_slots=1)
    estimate = mem.estimate_run_memory(p, chunk=1)
    pool = cupy.get_default_memory_pool()
    torch.cuda.empty_cache()
    pool.free_all_blocks()
    torch.cuda.reset_peak_memory_stats()

    with torch.device("cuda"):
        simulation.gen_drop(seed=0, skip_memory_check=True)
        assert simulation.drop is not None
        assert simulation.drop.states[0][0].chunk == 1
        reports = _warmup_uplink(p, simulation.drop, cast(ChannelModel, simulation._channel_model))
    torch.cuda.synchronize()

    context = _CONTEXT_FIXED_BYTES + p.num_cells * _CONTEXT_PER_CELL_BYTES
    observed = torch.cuda.max_memory_allocated() + pool.total_bytes() + context
    assert estimate.total_bytes >= observed
    assert reports["srs"].channel_estimate is None
    assert simulation.drop.r_cov_ul is not None
    assert torch.isfinite(simulation.drop.r_cov_ul).all()


@pytest.mark.slow
def test_estimate_stays_within_an_order_of_magnitude(cuda_fp32: RuntimeContext) -> None:
    """Guard the other direction: a wildly loose estimate false-blocks valid runs."""
    est, observed = _run_and_measure("subcarrier", ue_cell=10, runtime=cuda_fp32)
    assert est <= 10 * observed, (
        f"estimate {est / 1e9:.2f} GB is >10x the observed {observed / 1e9:.2f} GB; "
        "recalibrate _CHANNEL_MULTIPLIER rather than shipping a guard nobody can pass"
    )


def test_subcarrier_channel_sized_on_size_fft_not_n_freq(cuda_fp32: RuntimeContext) -> None:
    """The emitted subcarrier channel is on the FFT grid, not the occupied subcarriers.

    Regression test for the specific bug: sizing on ``n_freq`` (3072) rather than
    ``size_fft`` (4096) under-counted the largest tensor in the run by 33%.
    """
    sc = Scene(num_tiers=0, num_ues_cell=4)
    sc.drop_ues(seed=42, runtime=cuda_fp32)
    p = Simulation(
        sc, channel=Channel(backend="gpu3gpp", freq_granularity="subcarrier"), runtime=cuda_fp32
    ).build_params()
    assert p.size_fft != p.n_freq, "config no longer distinguishes the two axes"
    assert mem._channel_freq_bins(p) == p.size_fft

    cb = torch.empty(0, dtype=torch.complex64).element_size()
    expected = p.num_cells * p.size_fft * p.num_rx * p.num_tx * cb
    assert mem.estimate_run_memory(p).per_ue_channel_bytes == expected


def test_prbg_channel_sized_on_n_freq(cuda_fp32: RuntimeContext) -> None:
    """In prb/prbg the channel really is emitted at the band granularity."""
    sc = Scene(num_tiers=0, num_ues_cell=4)
    sc.drop_ues(seed=42, runtime=cuda_fp32)
    p = Simulation(
        sc, channel=Channel(backend="gpu3gpp", freq_granularity="prbg"), runtime=cuda_fp32
    ).build_params()
    assert mem._channel_freq_bins(p) == p.n_freq
