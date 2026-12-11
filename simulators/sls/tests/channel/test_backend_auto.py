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

"""Capability-aware automatic channel-backend resolution."""

from __future__ import annotations

import pytest

from aerial_sls.api.scene import Scene
from aerial_sls.api.simulation import Simulation
from aerial_sls.channel import Channel
from aerial_sls.channel import backend as backend_mod
from aerial_sls.channel.backend import (
    get_channel_backend,
    resolve_backend_name,
)
from aerial_sls.runtime import RuntimeContext


def test_none_is_an_alias_for_auto() -> None:
    assert resolve_backend_name(None) == resolve_backend_name("auto")
    assert resolve_backend_name("") == resolve_backend_name("auto")


def test_explicit_names_are_never_overridden() -> None:
    """Pinning a backend must win over the probe, in both directions."""
    assert resolve_backend_name("native") == "native"
    assert resolve_backend_name("gpu3gpp") == "gpu3gpp"
    assert resolve_backend_name("GPU3GPP") == "gpu3gpp"


@pytest.mark.parametrize(("available", "expected"), [(True, "gpu3gpp"), (False, "native")])
def test_auto_follows_availability_in_both_directions(
    monkeypatch: pytest.MonkeyPatch, available: bool, expected: str
) -> None:
    """The branch not taken on this machine still has to be covered."""
    monkeypatch.setattr(backend_mod, "gpu3gpp_is_available", lambda: available)
    assert backend_mod.resolve_backend_name("auto") == expected


def test_auto_routes_non_uma_to_gpu3gpp_regardless_of_the_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UMi routes to its only supporting backend even when unavailable."""
    monkeypatch.setattr(backend_mod, "gpu3gpp_is_available", lambda: False)
    assert backend_mod.resolve_backend_name("auto", model="UMa") == "native"
    assert backend_mod.resolve_backend_name("auto", model="UMi") == "gpu3gpp"


def test_auto_falls_back_when_cuda_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """No CUDA -> the model-driven fallback, whether or not the package is installed."""
    monkeypatch.setattr(backend_mod.torch.cuda, "is_available", lambda: False)
    assert backend_mod.gpu3gpp_is_available() is False
    assert backend_mod.resolve_backend_name("auto") == "native"


def test_params_record_the_resolved_backend_not_the_meta_value() -> None:
    """A finished run must say which backend it used — "auto" is not an answer."""
    sc = Scene(num_tiers=0, num_ues_cell=2)
    sc.drop_ues(seed=42)
    p = Simulation(
        sc, channel=Channel(backend="auto"), runtime=RuntimeContext(device="cpu")
    ).build_params()
    assert p.channel_backend == resolve_backend_name("auto", model="UMa")
    assert p.channel_backend in ("native", "gpu3gpp")


def test_unknown_backend_still_rejected() -> None:
    with pytest.raises(ValueError, match=r"unknown channel backend 'bogus'"):
        get_channel_backend("bogus")
    with pytest.raises(ValueError, match=r"backend must be 'auto', 'native' or 'gpu3gpp'"):
        Channel(backend="bogus")
