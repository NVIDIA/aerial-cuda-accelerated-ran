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

"""Offline contract tests for the pluggable channel backend seam."""

from __future__ import annotations

import importlib
from types import ModuleType

import pytest
import torch

import aerial_sls as sls
from _sim_params import sim_params
from aerial_sls.channel import ChannelBackend, ChannelBackendError, get_channel_backend
from aerial_sls.channel.backend import (
    CHANNEL_BACKENDS,
    NativeChannelBackend,
    resolve_backend_name,
)
from aerial_sls.channel.model import ChannelDrop, ChannelModel
from aerial_sls.channel.native.generation import LinkState
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.loader import load_blocks
from aerial_sls.results import SimResults
from aerial_sls.runtime import RuntimeContext
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams

COMPLEX = torch.complex64


def _tiny_params() -> SimParams:
    """Return a fast three-cell configuration without unused PHY tables."""
    return sim_params(
        num_tiers=0, num_ues_cell=1, bw_dl_mhz=10, build_codebook=False, build_phy=False
    )


def _run_gen_drop(p: SimParams, *, backend_name: str = "native", seed: int = 2000) -> ChannelDrop:
    """Run gen_drop via the specified backend and return the ChannelDrop."""
    bs = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs, generator=make_generator(1000))
    backend = get_channel_backend(backend_name)
    model = backend.make_channel_model(p)
    return model.gen_drop(placement, bs, generator=make_generator(seed), keep_channel=True)


# --------------------------------------------------------------------------- #
# 1. factory / registry / ABC
# --------------------------------------------------------------------------- #
def test_factory_resolves_default_and_aliases() -> None:
    assert isinstance(get_channel_backend("native"), NativeChannelBackend)
    assert isinstance(get_channel_backend("NATIVE"), NativeChannelBackend)  # case-insensitive
    assert get_channel_backend("native").name == "native"
    assert get_channel_backend(None).name == resolve_backend_name("auto")  # None -> auto
    assert CHANNEL_BACKENDS == ("native", "gpu3gpp")


def test_channel_backend_is_abstract() -> None:
    with pytest.raises(TypeError):
        ChannelBackend()  # ty: ignore[abstract-class-instantiation] - Exercise abstract interface enforcement.


# --------------------------------------------------------------------------- #
# 2. backend configuration and native contract
# --------------------------------------------------------------------------- #
def test_config_validates_backend_choice() -> None:
    blocks, _, _ = load_blocks(None, overrides={"channel.backend": "gpu3gpp"})
    assert blocks["channel"].backend == "gpu3gpp"
    with pytest.raises(ValueError, match=r"backend must be"):
        load_blocks(None, overrides={"channel.backend": "tensorflow"})


def test_native_backend_contract_shape_dtype() -> None:
    p = _tiny_params()
    drop = _run_gen_drop(p)
    H = drop.H[0]
    accel = drop.states[0]
    assert tuple(H.shape) == (p.num_cells, p.size_fft, p.num_rx, p.num_tx)
    assert H.dtype == COMPLEX and H.is_complex()
    assert len(accel) == p.num_cells
    assert all(isinstance(a, LinkState) for a in accel)  # first attach pass fills every cell


@pytest.mark.parametrize("seed", [2000, 8701])
def test_seeded_backend_drop_reproduces_every_ue_channel_and_attachment(seed: int) -> None:
    p = _tiny_params()
    first = _run_gen_drop(p, seed=seed)
    replay = _run_gen_drop(p, seed=seed)
    changed = _run_gen_drop(p, seed=seed + 1)
    assert len(first.H) == len(replay.H) == len(changed.H) == p.num_ues
    for original, repeated, different in zip(first.H, replay.H, changed.H):
        assert torch.isfinite(original).all() and (original.abs() > 0).any()
        assert torch.equal(original, repeated)
        assert not torch.equal(original, different)
    for field in ("prop_loss", "serving_cell", "geometry_sinr", "range_loss"):
        assert torch.equal(getattr(first, field), getattr(replay, field))


def test_wildcard_exports_support_a_complete_backend_extension_and_real_drop() -> None:
    exported = {}
    exec("from aerial_sls.channel import *", exported)
    assert set(exported) - {"__builtins__"} == {
        "Channel",
        "ChannelBackend",
        "ChannelBackendError",
        "ChannelDrop",
        "ChannelModel",
        "get_channel_backend",
        "resolve_backend_name",
    }

    class ForwardingBackend(exported["ChannelBackend"]):
        def make_channel_model(
            self, p: SimParams, *, generator: torch.Generator | None = None
        ) -> ChannelModel:
            config = exported["Channel"](backend="native")
            name = exported["resolve_backend_name"](config.backend, model=config.model)
            return exported["get_channel_backend"](name).make_channel_model(p, generator=generator)

    backend = ForwardingBackend()
    assert not hasattr(backend, "make_cir_generator")
    p = _tiny_params()
    model = backend.make_channel_model(p, generator=make_generator(19))
    assert isinstance(model, exported["ChannelModel"])
    sites = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, sites, generator=make_generator(20))
    drop = model.gen_drop(placement, sites, generator=make_generator(21))
    assert isinstance(drop, exported["ChannelDrop"])
    slot = model.gen_slot(drop.states, islot=1)
    assert slot.shape == (p.num_ues, p.num_cells, p.size_fft, p.num_rx, p.num_tx)
    assert torch.isfinite(slot).all() and (slot.abs() > 0).any()
    assert exported["ChannelBackendError"] is ChannelBackendError


def test_end_to_end_default_equals_the_backend_auto_resolves_to() -> None:
    """The default must be exactly the backend "auto" resolves to on this machine.

    Pins that the meta-value adds no behaviour of its own: running with the
    default is bit-identical to naming the resolved backend explicitly.
    """

    def _run(extra: dict[str, str | int | float]) -> SimResults:
        ov = {
            "scene.num_tiers": 0,
            "scene.num_ues_cell": 2,
            "simulation.num_slots": 3,
            "simulation.seed": 1000,
            **extra,
        }
        blocks, sim_cfg, _ = load_blocks(None, overrides=ov)
        sim = sls.Simulation(**blocks, sim=sim_cfg, runtime=RuntimeContext(device="cpu"))
        sim.gen_drop(seed=sim_cfg.seed)
        return sim.run(num_slots=sim_cfg.num_slots)

    res_default = _run({})
    res_explicit = _run({"channel.backend": resolve_backend_name("auto", model="UMa")})
    assert torch.equal(res_default.user_tbs, res_explicit.user_tbs)
    assert torch.equal(res_default.cell_tbs, res_explicit.cell_tbs)
    assert torch.equal(res_default.num_layers, res_explicit.num_layers)
    assert res_default.serving_cell is not None
    assert res_explicit.serving_cell is not None
    assert torch.equal(res_default.serving_cell, res_explicit.serving_cell)


# --------------------------------------------------------------------------- #
# 3. the gpu3gpp backend is gated
# --------------------------------------------------------------------------- #
def test_gpu3gpp_backend_requires_package_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing gpu3gpp package raises its install hint when CUDA is available."""
    real_import = importlib.import_module

    def import_without_gpu3gpp(name: str, package: str | None = None) -> ModuleType:
        if name == "gpu3gppchan":
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", import_without_gpu3gpp)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ChannelBackendError, match=r"uv sync \(requires Linux or Windows"):
        get_channel_backend("gpu3gpp")


def test_native_backend_rejects_non_cpu_generator() -> None:
    """The native CIR draws are CPU-side, so a CUDA generator raises early."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA to build a non-CPU generator")
    gen = torch.Generator(device="cuda")
    with pytest.raises(NotImplementedError, match="needs a CPU generator"):
        get_channel_backend("native").make_channel_model(_tiny_params(), generator=gen)


def test_native_backend_allows_cuda_device_with_cpu_generator() -> None:
    """A CUDA *device* is fine — only the generator has to be CPU."""

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    p = _tiny_params()
    p.runtime = RuntimeContext(device="cuda")
    model = get_channel_backend("native").make_channel_model(p, generator=torch.Generator())
    assert model is not None


def test_gen_slot_requires_gen_drop() -> None:
    model = get_channel_backend("native").make_channel_model(_tiny_params())
    with pytest.raises(RuntimeError, match="gen_drop"):
        model.gen_slot([], islot=1)
