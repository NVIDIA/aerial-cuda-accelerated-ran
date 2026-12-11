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

"""Channel-coherence knob: K=1 is bit-exact; K>1 freezes within a block."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

import aerial_sls as asls
from aerial_sls.channel.gpu3gpp.channel import Gpu3gppChannel
from aerial_sls.channel.native.generation import LinkState
from aerial_sls.channel.native.uma import NativeUMaModel
from aerial_sls.loader import load_blocks
from aerial_sls.results import SimResults
from aerial_sls.runtime import RuntimeContext


def _same_channel_realization(first: torch.Tensor, second: torch.Tensor, *, backend: str) -> bool:
    """Compare one UE's channels across cells under the backend's precision contract."""
    if backend != "gpu3gpp":
        return torch.equal(first, second)
    # GPU3GPP accumulates virtual antenna elements in float32 before any dtype conversion.
    roundoff = 8 * torch.finfo(torch.float32).eps
    link_peak = first.abs().amax(dim=(-3, -2, -1), keepdim=True)
    error = (first - second).abs()
    return bool((torch.isfinite(error) & (error <= roundoff * link_peak)).all())


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("scale", [1e-6, 1e-12])
def test_gpu3gpp_coherence_comparison_tolerates_float32_roundoff(
    dtype: torch.dtype, scale: float
) -> None:
    first = torch.full((2, 4, 1, 1), 1 + 2j, dtype=dtype) * scale
    second = first.clone()
    second[0, 0, 0, 0] *= 1 + 3e-7

    assert _same_channel_realization(first, second, backend="gpu3gpp")


def test_gpu3gpp_coherence_comparison_rejects_changes_in_weak_links() -> None:
    first = torch.zeros(2, 4, 1, 1, dtype=torch.complex64)
    first[0] = 1e-6
    first[1] = 1e-12
    second = first.clone()
    second[1] *= 1.001

    assert not _same_channel_realization(first, second, backend="gpu3gpp")


def test_gpu3gpp_coherence_comparison_keeps_zero_links_exact() -> None:
    first = torch.zeros(2, 4, 1, 1, dtype=torch.complex64)
    first[0] = 1e-6
    second = first.clone()
    second[1] = 1e-16

    assert not _same_channel_realization(first, second, backend="gpu3gpp")


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_gpu3gpp_coherence_comparison_rejects_nonfinite_channels(value: float) -> None:
    first = torch.full((2, 4, 1, 1), value, dtype=torch.complex64)
    second = torch.zeros_like(first)

    assert not _same_channel_realization(first, second, backend="gpu3gpp")


def test_native_coherence_comparison_requires_exact_channels() -> None:
    first = torch.full((2, 4, 1, 1), 1e-6, dtype=torch.complex64)
    second = first.clone()
    second[0, 0, 0, 0] *= 1 + 3e-7

    assert not _same_channel_realization(first, second, backend="native")


def _overrides(k: int) -> dict[str, int]:
    return {
        "scene.num_tiers": 0,
        "scene.num_ues_cell": 4,
        "simulation.num_slots": 8,
        "simulation.seed": 1000,
        "channel.coherence_slots": k,
    }


def _run(overrides: dict[str, int]) -> SimResults:
    blocks, sim_cfg, _ = load_blocks(None, overrides=overrides)
    sim = asls.Simulation(**blocks, sim=sim_cfg, runtime=RuntimeContext(device="cpu"))
    if sim_cfg.seed is not None:
        sim.gen_drop(seed=sim_cfg.seed)
    return sim.run(num_slots=sim_cfg.num_slots)


@pytest.mark.slow
def test_coherence_k1_is_bit_exact_with_default() -> None:
    base = {
        "scene.num_tiers": 0,
        "scene.num_ues_cell": 4,
        "simulation.num_slots": 8,
        "simulation.seed": 1000,
    }
    default = _run(base)
    k1 = _run(_overrides(1))
    assert torch.equal(default.user_tbs, k1.user_tbs)
    assert torch.equal(default.cell_tbs, k1.cell_tbs)


@pytest.mark.slow
@pytest.mark.parametrize("backend,coherence", [("native", 4), ("auto", 5)])
def test_simulation_reuses_channel_within_a_block_and_refreshes_the_next(
    monkeypatch: pytest.MonkeyPatch, backend: str, coherence: int
) -> None:
    overrides = _overrides(coherence) | {
        # The run must schedule a UE in every slot, so it needs a drop where one is.
        "simulation.seed": 13,
        "scene.num_ues_cell": 1,
        "channel.backend": backend,
        "simulation.num_slots": 2 * coherence,
        "phy.bandwidth_mhz": 10,
    }
    blocks, sim_cfg, _ = load_blocks(None, overrides=overrides)
    sim = asls.Simulation(**blocks, sim=sim_cfg, runtime=RuntimeContext(device="cpu"))
    sim.gen_drop(seed=sim_cfg.seed)
    model = sim._channel_model
    assert isinstance(model, (NativeUMaModel, Gpu3gppChannel))
    resolved_backend = model._p.channel_backend
    assert model is not None
    generate_chunks = model.gen_slot_chunks
    seen = []

    def record_chunks(
        states: list[list[LinkState | None]], islot: int, *, chunk: int | None = None
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        for ue_ids, channel in generate_chunks(states, islot, chunk=chunk):
            seen.append((islot, ue_ids, channel, channel.clone()))
            yield ue_ids, channel

    monkeypatch.setattr(model, "gen_slot_chunks", record_chunks)

    result = sim.run(num_slots=sim_cfg.num_slots)

    expected_ues = set(range(result.user_tbs.shape[-1]))
    snapshots = {}
    for islot, ue_ids, _, snapshot in seen:
        assert ue_ids and set(ue_ids) <= expected_ues
        slot = snapshots.setdefault(islot, {})
        for row, ue in enumerate(ue_ids):
            if ue in slot:
                assert islot == 1
                assert _same_channel_realization(slot[ue], snapshot[row], backend=resolved_backend)
            slot[ue] = snapshot[row]
    assert set(snapshots) == set(range(1, 2 * coherence + 1))
    assert all(set(slot) == expected_ues for slot in snapshots.values())
    for start in (1, coherence + 1):
        for islot in range(start, start + coherence):
            for ue in expected_ues:
                assert _same_channel_realization(
                    snapshots[start][ue], snapshots[islot][ue], backend=resolved_backend
                )
    assert all(
        not _same_channel_realization(
            snapshots[1][ue], snapshots[coherence + 1][ue], backend=resolved_backend
        )
        for ue in expected_ues
    )
    if model._p.channel_backend == "native":
        assert [islot for islot, _, _, _ in seen] == [1, *range(1, 2 * coherence + 1)]
        seen = seen[1:]
        for start in (0, coherence):
            assert all(
                channel is seen[start][2] for _, _, channel, _ in seen[start : start + coherence]
            )
        assert seen[0][2] is not seen[coherence][2]
    assert torch.isfinite(result.user_tbs).all()
