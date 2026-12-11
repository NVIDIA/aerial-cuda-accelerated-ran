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

"""Tests for the ChannelModel ABC and ChannelDrop dataclass."""

from __future__ import annotations

import dataclasses
import gc
import math
import weakref
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.channel.backend import NativeChannelBackend, get_channel_backend
from aerial_sls.channel.model import (
    ChannelDrop,
    ChannelModel,
    _compute_attach_fields,
    _compute_ul_attach_fields,
    _ul_interference_channel_power,
)
from aerial_sls.channel.native.generation import LinkState
from aerial_sls.channel.native.uma import NativeUMaModel
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.runtime import RuntimeContext
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams

COMPLEX = torch.complex64


def test_channel_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        ChannelModel()  # ty: ignore[abstract-class-instantiation] - Exercise abstract interface enforcement.


def test_channel_model_subclass_must_implement_all() -> None:
    class Partial(ChannelModel):
        @classmethod
        def from_params(cls: type[ChannelModel], p: SimParams) -> ChannelModel:
            return cls()

    with pytest.raises(TypeError):
        Partial()  # ty: ignore[abstract-class-instantiation] - Exercise abstract interface enforcement.


def test_native_uma_model_wrong_scenario_raises() -> None:
    p = sim_params()

    bad_p = SimpleNamespace(**{k: getattr(p, k) for k in dir(p) if not k.startswith("__")})
    bad_p.scenario = "UMi"
    with pytest.raises(NotImplementedError):
        NativeUMaModel.from_params(cast(SimParams, bad_p))


@pytest.mark.parametrize("construction", ["direct", "backend", "factory"])
def test_native_uma_model_drop_shape(construction: str) -> None:
    p = sim_params(num_tiers=0, num_ues_cell=2, bw_dl_mhz=10, build_codebook=False, build_phy=False)
    g = make_generator(42)
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    if construction == "direct":
        model = NativeUMaModel.from_params(p)
    elif construction == "backend":
        model = NativeChannelBackend().make_channel_model(p)
    else:
        model = get_channel_backend("native").make_channel_model(p)
    assert isinstance(model, NativeUMaModel)
    assert isinstance(model, ChannelModel)
    ue_placement = place_user_equipment(p, bs_pos, generator=make_generator(1))
    drop = model.gen_drop(ue_placement, bs_pos, generator=g, keep_channel=True)
    assert isinstance(drop, ChannelDrop)
    assert len(drop.H) == p.num_ues
    H0 = drop.H[0]
    assert H0.shape == (p.num_cells, p.size_fft, p.num_rx, p.num_tx)
    assert H0.dtype == COMPLEX
    assert drop.prop_loss.shape == (p.num_cells, p.num_ues)
    assert len(drop.states) == p.num_ues
    assert len(drop.states[0]) == p.num_cells
    reflected = {field.name: getattr(drop, field.name) for field in dataclasses.fields(drop)}
    tx_gain = p.tx_power_dl - 10 * math.log10(12 * p.max_rbs_allowed)
    torch.testing.assert_close(reflected["range_loss"], drop.prop_loss + tx_gain)
    for ue, h in enumerate(drop.H):
        occupied = h[:, p.subcarrier_inds]
        power = occupied.abs().square().mean(dim=(1, 2, 3))
        coupling = drop.prop_loss[:, ue] + 10 * torch.log10(power)
        serving = int(coupling.argmax())
        assert int(reflected["serving_cell"][ue]) == serving
        signal = 10 ** ((tx_gain + float(coupling[serving])) / 10)
        interferers = [cell for cell in range(p.num_cells) if cell != serving]
        interference = sum(10 ** ((tx_gain + float(coupling[cell])) / 10) for cell in interferers)
        assert float(reflected["rsrp_serving"][ue]) == pytest.approx(
            tx_gain + float(coupling[serving]), abs=1e-4
        )
        for field, denominator in (
            ("geometry_snr", p.noise_floor_sc),
            ("geometry_sir", interference),
            ("geometry_sinr", interference + p.noise_floor_sc),
        ):
            assert float(reflected[field][ue]) == pytest.approx(
                10 * math.log10(signal / denominator), abs=1e-4
            )
        assert reflected["strong_interferers"][ue].tolist() == interferers
    assert torch.count_nonzero(reflected["r_cov_weak"]) == 0
    assert reflected["r_cov_pow_cell_nfb"] is None
    shared = dataclasses.replace(drop)
    assert shared.H is drop.H
    assert shared.prop_loss is drop.prop_loss
    assert shared.states is drop.states
    expected_bytes = sum(h.numel() * h.element_size() for h in drop.H)
    assert shared.release_channel() == expected_bytes
    assert shared.H == [] and len(drop.H) == p.num_ues
    assert shared.release_channel() == 0


def test_downlink_tdd_drop_skips_uplink_attachment() -> None:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bw_dl_mhz=10,
        simulation_mode=3,
        tdd_pattern="DDDSUUDDDD",
        build_codebook=False,
        build_phy=False,
    )
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    model = NativeUMaModel.from_params(p)
    placement = place_user_equipment(p, bs_pos, generator=make_generator(1))

    drop = model.gen_drop(placement, bs_pos, generator=make_generator(42))

    assert drop.range_loss_ul is None
    assert drop.tx_powers_ul is None
    assert drop.r_cov_ul_weak is None
    assert drop.r_cov_ul is None


def test_gen_drop_returns_full_channel_drop() -> None:
    """gen_drop now returns a ChannelDrop that includes attach geometry."""

    p = sim_params(num_tiers=0, num_ues_cell=2, bw_dl_mhz=10, build_codebook=False, build_phy=False)
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    model = NativeUMaModel.from_params(p)
    g = make_generator(42)

    placement = place_user_equipment(p, bs_pos, generator=make_generator(1))
    drop = model.gen_drop(placement, bs_pos, generator=g)

    assert isinstance(drop, ChannelDrop)
    assert drop.serving_cell.shape == (p.num_ues,)
    assert drop.range_loss.shape == (p.num_cells, p.num_ues)
    assert len(drop.strong_interferers) == p.num_ues


def _tiny_params_with_phy() -> SimParams:
    """Minimal SimParams for gen_slot tests (needs PHY for gen_drop)."""
    return sim_params(
        num_tiers=0, num_ues_cell=1, bw_dl_mhz=10, build_codebook=False, build_phy=False
    )


def test_gen_slot_shape() -> None:
    p = _tiny_params_with_phy()
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    model = get_channel_backend("native").make_channel_model(p)
    placement = place_user_equipment(p, bs_pos)
    drop = model.gen_drop(placement, bs_pos)

    h = model.gen_slot(drop.states, islot=1)

    assert h.shape == (p.num_ues, p.num_cells, p.size_fft, p.num_rx, p.num_tx)
    assert h.dtype == COMPLEX


@pytest.mark.parametrize(
    ("real_dtype", "complex_dtype"),
    [
        (torch.float32, torch.complex64),
        (torch.float64, torch.complex128),
    ],
)
def test_gen_slot_uses_configured_complex_dtype(
    real_dtype: torch.dtype, complex_dtype: torch.dtype
) -> None:
    p = dataclasses.replace(
        _tiny_params_with_phy(), runtime=RuntimeContext(device="cpu", dtype=real_dtype)
    )
    bs_pos = place_base_station_sites(p.num_tiers, p.isd, runtime=p.runtime)
    model = get_channel_backend("native").make_channel_model(p)
    placement = place_user_equipment(p, bs_pos)
    drop = model.gen_drop(placement, bs_pos)
    slot = model.gen_slot(drop.states, islot=1)
    assert slot.dtype == complex_dtype


def test_gen_slot_same_islot_returns_same_h() -> None:
    p = _tiny_params_with_phy()
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    model = get_channel_backend("native").make_channel_model(p)
    placement = place_user_equipment(p, bs_pos)
    drop = model.gen_drop(placement, bs_pos)

    h1 = model.gen_slot(drop.states, islot=1)
    h2 = model.gen_slot(drop.states, islot=1)
    torch.testing.assert_close(h1, h2)


def test_default_gen_slot_chunks_regenerates_once_per_coherence_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coherence = 4
    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bw_dl_mhz=10,
        build_codebook=False,
        build_phy=False,
        channel_coherence_slots=coherence,
    )
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    model = get_channel_backend("native").make_channel_model(p)
    drop = model.gen_drop(place_user_equipment(p, bs_pos), bs_pos)

    calls = []
    real_gen_slot = model.gen_slot

    def spy(states: list[list[LinkState | None]], islot: int) -> torch.Tensor:
        calls.append(islot)
        return real_gen_slot(states, islot)

    monkeypatch.setattr(model, "gen_slot", spy)

    seen = []
    for islot in range(1, 2 * coherence + 1):
        ((ue_ids, h),) = ChannelModel.gen_slot_chunks(model, drop.states, islot)
        assert ue_ids == list(range(p.num_ues))
        seen.append(h)

    assert len(calls) == 2, f"gen_slot ran {len(calls)}x over 2 coherence blocks: {calls}"
    for h in seen[:coherence]:
        torch.testing.assert_close(h, seen[0])
    for h in seen[coherence:]:
        torch.testing.assert_close(h, seen[coherence])
    assert not torch.equal(seen[0], seen[coherence]), "the channel must still evolve per block"


def test_default_gen_slot_chunks_cache_is_invalidated_by_a_new_drop() -> None:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bw_dl_mhz=10,
        build_codebook=False,
        build_phy=False,
        channel_coherence_slots=8,
    )
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    model = get_channel_backend("native").make_channel_model(p)

    drop_a = model.gen_drop(place_user_equipment(p, bs_pos), bs_pos, generator=make_generator(1))
    ((_ids, h_a),) = ChannelModel.gen_slot_chunks(model, drop_a.states, 1)
    drop_b = model.gen_drop(place_user_equipment(p, bs_pos), bs_pos, generator=make_generator(2))
    ((_ids, h_b),) = ChannelModel.gen_slot_chunks(model, drop_b.states, 1)

    assert not torch.equal(h_a, h_b), "the cache outlived the drop it was built for"


def _probe_previous_tensor_liveness(
    coherence: int, num_slots: int
) -> tuple[ChannelModel, ChannelDrop, list[tuple[int, bool]]]:
    """Record whether the prior tensor is alive when each new one is allocated."""

    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bw_dl_mhz=10,
        build_codebook=False,
        build_phy=False,
        channel_coherence_slots=coherence,
    )
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    model = get_channel_backend("native").make_channel_model(p)
    drop = model.gen_drop(place_user_equipment(p, bs_pos), bs_pos)

    prev_ref: list = [None]
    alive: list[tuple[int, bool]] = []
    real_gen_slot = model.gen_slot

    def spy(states: list[list[LinkState | None]], islot: int) -> torch.Tensor:
        if prev_ref[0] is not None:
            gc.collect()
            alive.append((islot, prev_ref[0]() is not None))
        h = real_gen_slot(states, islot)
        prev_ref[0] = weakref.ref(h)
        return h

    model.gen_slot = spy
    for islot in range(1, num_slots + 1):
        for _ue_ids, h_chunk in ChannelModel.gen_slot_chunks(model, drop.states, islot):
            del h_chunk
    model.gen_slot = real_gen_slot
    return model, drop, alive


def test_default_gen_slot_chunks_never_holds_two_all_ue_tensors() -> None:
    _m1, _d1, alive_k1 = _probe_previous_tensor_liveness(coherence=1, num_slots=8)
    assert alive_k1 == [(i, False) for i in range(2, 9)], f"K=1: {alive_k1}"

    _m4, _d4, alive_k4 = _probe_previous_tensor_liveness(coherence=4, num_slots=8)
    assert alive_k4 == [(5, False)], f"K=4: {alive_k4}"


def test_default_gen_slot_chunks_stores_nothing_at_coherence_one() -> None:
    model, drop, _alive = _probe_previous_tensor_liveness(coherence=1, num_slots=3)
    assert getattr(model, "_slot_block_cache", None) is None
    assert drop is not None


def test_release_slot_cache_unpins_the_last_block() -> None:
    model, drop, _alive = _probe_previous_tensor_liveness(coherence=4, num_slots=2)
    cached = getattr(model, "_slot_block_cache", None)
    assert cached is not None, "K>1 must cache the block"
    ref = weakref.ref(cached[2])
    del cached

    model.release_slot_cache()
    gc.collect()
    assert ref() is None, "release_slot_cache left the block channel pinned"
    assert drop is not None


def test_attach_fields_are_independent_of_channel_chunking() -> None:
    p = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        num_cells=3,
        num_ues=4,
        num_tx=2,
        noise_floor_sc=1e-12,
        select_strong_interferers=0,
        traffic_model=0,
        tx_power_dl=46.0,
        max_rbs_allowed=273,
        simulation_mode=1,
        needs_ul_measurements=False,
        freq_granularity="subcarrier",
        subcarrier_inds=torch.arange(2),
    )
    generator = torch.Generator().manual_seed(23)
    h = torch.complex(
        torch.randn(4, 3, 2, 1, 2, generator=generator),
        torch.randn(4, 3, 2, 1, 2, generator=generator),
    ).to(COMPLEX)
    prop_loss = torch.tensor(
        [
            [-80.0, -90.0, -100.0, -85.0],
            [-95.0, -75.0, -90.0, -100.0],
            [-100.0, -95.0, -70.0, -90.0],
        ]
    )

    full = _compute_attach_fields(cast(SimParams, p), [(range(4), h)], prop_loss, [])
    chunked = _compute_attach_fields(
        cast(SimParams, p),
        [([0, 1], h[:2]), ([2, 3], h[2:])],
        prop_loss,
        [],
    )

    for field in (
        "serving_cell",
        "range_loss",
        "coupling_loss",
        "geometry_sinr",
        "geometry_snr",
        "geometry_sir",
        "rsrp_serving",
        "r_cov_weak",
    ):
        assert torch.equal(full[field], chunked[field])
    for full_cells, chunked_cells in zip(
        full["strong_interferers"], chunked["strong_interferers"], strict=True
    ):
        assert torch.equal(full_cells, chunked_cells)


@pytest.mark.parametrize("select_strong", [0, 1])
def test_uplink_weak_covariance_respects_strong_interferer_selection(select_strong: int) -> None:
    p = cast(
        SimParams,
        SimpleNamespace(
            runtime=RuntimeContext(device="cpu"),
            num_cells=3,
            num_ues=1,
            sched_alloc_size=1,
            select_strong_interferers=select_strong,
            subcarrier_inds=torch.arange(12),
            size_fft=12,
            max_power_ul=23.0,
            pc_p0=-96.0,
            pc_alpha=0.8,
            noise_floor_sc_ul=1e-12,
        ),
    )
    h = [torch.ones(3, 12, 1, 1, dtype=COMPLEX)]
    prop_loss = torch.full((3, 1), -80.0)
    fields = _compute_ul_attach_fields(
        p,
        _ul_interference_channel_power(p, h[0])[:, None],
        prop_loss,
        torch.ones(3, 1),
        torch.tensor([0]),
        [torch.tensor([1])],
    )

    weak = fields["r_cov_ul_weak"][:, 0]
    assert weak[0] == 0
    assert weak[1] == 0
    assert bool(weak[2] > 0) is bool(select_strong)


def test_uplink_attach_accepts_allocation_granular_channels() -> None:
    p = cast(
        SimParams,
        SimpleNamespace(
            runtime=RuntimeContext(device="cpu"),
            num_cells=3,
            num_ues=1,
            sched_alloc_size=1,
            select_strong_interferers=0,
            subcarrier_inds=torch.arange(12),
            freq_samples_per_prbg=1,
            size_fft=12,
            max_power_ul=23.0,
            pc_p0=-96.0,
            pc_alpha=0.8,
            noise_floor_sc_ul=1e-12,
        ),
    )

    fields = _compute_ul_attach_fields(
        p,
        _ul_interference_channel_power(p, torch.ones(3, 1, 1, 1, dtype=COMPLEX))[:, None],
        torch.full((3, 1), -80.0),
        torch.ones(3, 1),
        torch.tensor([0]),
        [torch.tensor([1, 2])],
    )

    assert torch.isfinite(fields["r_cov_ul"]).all()
