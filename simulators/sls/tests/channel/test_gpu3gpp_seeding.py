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

"""gpu3gpp large-scale state must follow the per-drop generator seed."""

from __future__ import annotations

import importlib.util
import itertools

import pytest
import torch

import aerial_sls as sls
from aerial_sls.channel.gpu3gpp.channel import _RAND_SEED_MAX, _rand_seed_from, _splitmix64
from aerial_sls.runtime import RuntimeContext

cu3 = importlib.util.find_spec("gpu3gppchan") is not None
gpu = torch.cuda.is_available()
needs_backend = pytest.mark.skipif(not (cu3 and gpu), reason="needs CUDA + gpu3gppchan")


def test_rand_seed_follows_the_generator_seed() -> None:
    """A seeded drop is reproducible: same seed in, same gpu3gpp seed out."""
    g1, g2 = torch.Generator(), torch.Generator()
    g1.manual_seed(7)
    g2.manual_seed(7)
    assert _rand_seed_from(g1) == _rand_seed_from(g2)


def test_rand_seed_separates_different_generator_seeds() -> None:
    """Different drop seeds must not collapse onto one gpu3gpp realisation."""
    seeds = []
    for s in range(64):
        g = torch.Generator()
        g.manual_seed(s)
        seeds.append(_rand_seed_from(g))
    assert len(set(seeds)) == 64, "distinct drop seeds collapsed onto a shared gpu3gpp seed"


def test_rand_seed_varies_when_unseeded() -> None:
    """An unseeded drop must vary run to run, not fall back to gpu3gpp's default 0."""
    draws = {_rand_seed_from(None) for _ in range(32)}
    assert len(draws) > 1, "unseeded drops produced a constant gpu3gpp seed"
    assert 0 not in draws or len(draws) > 1


def test_rand_seed_is_in_range() -> None:
    g = torch.Generator()
    g.manual_seed(2**63 - 1)  # torch allows a 64-bit seed; gpu3gpp wants a small int
    assert 0 <= _rand_seed_from(g) < _RAND_SEED_MAX


def test_seed_mixer_is_splitmix64() -> None:
    assert _splitmix64(0) == 0xE220A8397B1DCDAF
    assert _splitmix64(1) == 0x910A2DEC89025CC1


def _mapped(seed: int) -> int:
    return _rand_seed_from(torch.Generator().manual_seed(seed))


def test_round_drop_seeds_do_not_share_gpu3gpp_random_streams() -> None:
    """gpu3gpp seeds thread ``tid`` with ``rand_seed + 1000 * tid``.

    Two rand_seeds a multiple of 1000 apart therefore reuse each other's streams,
    shifted by whole threads.
    """
    assert (_mapped(1000) - _mapped(0)) % 1000 != 0
    seeds = [*range(10), *range(1000, 10_001, 1000)]
    for a, b in itertools.combinations(seeds, 2):
        assert (_mapped(a) - _mapped(b)) % 1000 != 0, (a, b)


def _shadow_fading(drop_seed: int) -> torch.Tensor:
    """Per-link shadow fading [dB] for fixed UE positions under a chosen drop seed."""
    scene = sls.Scene(
        num_tiers=1, num_ues_cell=10, wrap_around=False, bs_ant=(4, 8), bs_subarray=(1, 1)
    )
    scene.drop_ues(seed=3)
    sim = sls.Simulation(
        scene,
        channel=sls.Channel(backend="gpu3gpp", model="UMa", freq_granularity="prbg"),
        csi=sls.Csi(type="perfect"),
        phy=sls.Phy(bandwidth_mhz=20),
        runtime=RuntimeContext(device="cpu"),
    )
    sim.gen_drop(seed=drop_seed, skip_memory_check=True)
    assert sim.drop is not None
    assert sim.drop.states[0][0] is not None
    assert sim.drop.states[0][0].chan is not None
    links = sim.drop.states[0][0].chan.get_link_params_host()
    return torch.tensor([link.SF for link in links], dtype=torch.float64)


@needs_backend
@pytest.mark.slow
def test_drop_seeds_1000_apart_draw_unrelated_shadow_fading() -> None:
    corr = torch.corrcoef(torch.stack([_shadow_fading(0), _shadow_fading(1000)]))[0, 1]
    assert abs(corr) < 0.2, f"drop seeds 0 and 1000 share shadow fading (corr {corr:+.3f})"


def _coupling(ue_seed: int, drop_seed: int) -> torch.Tensor:
    """Coupling loss for fixed UE geometry under a chosen channel seed."""
    scene = sls.Scene(
        num_tiers=1, num_ues_cell=2, wrap_around=False, bs_ant=(4, 8), bs_subarray=(1, 1)
    )
    scene.drop_ues(seed=ue_seed)
    sim = sls.Simulation(
        scene,
        channel=sls.Channel(backend="gpu3gpp", model="UMa"),
        csi=sls.Csi(type="perfect"),
        phy=sls.Phy(bandwidth_mhz=20),
        runtime=RuntimeContext(device="cpu"),
    )
    sim.gen_drop(seed=drop_seed, skip_memory_check=True)
    assert sim.drop is not None
    assert sim.drop.coupling_loss is not None
    return sim.drop.coupling_loss.double().cpu()


@needs_backend
@pytest.mark.slow
def test_same_seed_reproduces_the_drop() -> None:
    assert torch.equal(_coupling(3, 3), _coupling(3, 3))


@needs_backend
@pytest.mark.slow
def test_channel_seed_moves_the_large_scale_state() -> None:
    """Changing only the channel seed must redraw shadow fading and LOS state."""
    a, b = _coupling(3, 3), _coupling(3, 4)
    assert not torch.equal(a, b), (
        "identical coupling loss for the same UEs under two different channel seeds -- "
        "gpu3gpp is replaying one frozen shadow-fading realisation (rand_seed not plumbed through)"
    )
    assert (a - b).abs().mean() > 0.1, (
        f"channel seed moved coupling loss by only {(a - b).abs().mean():.4f} dB on average"
    )
