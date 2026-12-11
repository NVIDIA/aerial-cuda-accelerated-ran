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

"""Tests for the shipped channel backend default."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.channel import Channel
from aerial_sls.channel import config as channel_config
from aerial_sls.channel.backend import ChannelBackendError, get_channel_backend
from aerial_sls.channel.native.uma import NativeUMaModel
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.shared.math import make_generator


@pytest.fixture
def shipped_default(monkeypatch: pytest.MonkeyPatch, suite_channel_backend: str) -> str:
    monkeypatch.setattr(channel_config, "DEFAULT_BACKEND", suite_channel_backend)
    return suite_channel_backend


def test_shipped_default_is_auto(shipped_default: str) -> None:
    assert shipped_default == "auto"
    assert Channel().backend == "auto"


def test_environment_does_not_control_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AERIAL_SLS_CHANNEL_BACKEND", "native")
    assert Channel().backend == "auto"


def test_changed_default_constructs_a_real_native_drop_without_rewriting_existing_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = Channel()
    monkeypatch.setattr(channel_config, "DEFAULT_BACKEND", "native")
    p = sim_params(num_tiers=0, num_ues_cell=1, bw_dl_mhz=10, build_codebook=False, build_phy=False)
    assert previous.backend == "auto"
    assert Channel().backend == p.channel_backend == "native"
    model = get_channel_backend(p.channel_backend).make_channel_model(p)
    assert isinstance(model, NativeUMaModel)
    sites = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, sites, generator=make_generator(41))
    drop = model.gen_drop(placement, sites, generator=make_generator(42), keep_channel=True)
    assert len(drop.H) == p.num_ues
    assert all(torch.isfinite(h).all() and (h.abs() > 0).any() for h in drop.H)


def test_default_toml_agrees_with_the_block(suite_channel_backend: str) -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = tomllib.loads((root / "params.toml").read_text())
    assert cfg["channel"]["backend"] == suite_channel_backend


def test_gpu3gpp_without_cuda_fails_with_an_actionable_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ChannelBackendError, match=r"needs a CUDA device") as exc:
        get_channel_backend("gpu3gpp")
    assert "'auto'" in str(exc.value) and "'native'" in str(exc.value)
