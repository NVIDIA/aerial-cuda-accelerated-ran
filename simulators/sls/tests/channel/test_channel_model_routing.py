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

"""Offline tests for channel-model selection and automatic backend routing."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from aerial_sls.channel.backend import (
    CAPABILITIES,
    CHANNEL_BACKENDS,
    CHANNEL_MODELS,
    ChannelBackendError,
    NativeChannelBackend,
    get_channel_backend,
    gpu3gpp_is_available,
    require_supported_granularity,
    resolve_backend_name,
)
from aerial_sls.loader import load_blocks
from aerial_sls.sim_params import SimParams

_GPU3GPP_ABSENT = importlib.util.find_spec("gpu3gppchan") is None


# --------------------------------------------------------------------------- #
# registry sanity
# --------------------------------------------------------------------------- #
def test_capability_table_drives_the_registries() -> None:
    assert tuple(CAPABILITIES) == CHANNEL_BACKENDS == ("native", "gpu3gpp")
    assert CAPABILITIES["native"].models == ("UMa",)
    assert CAPABILITIES["native"].needs_cuda is False
    assert CAPABILITIES["native"].granularities == ("subcarrier",)
    assert CAPABILITIES["native"].cpu_generator_only is True
    assert CAPABILITIES["gpu3gpp"].needs_cuda is True
    assert set(CAPABILITIES["gpu3gpp"].granularities) == {"subcarrier", "prb", "prbg"}
    assert CHANNEL_MODELS == ("UMa", "UMi")


def test_granularity_guard_reads_the_table() -> None:
    p = SimpleNamespace(freq_granularity="prbg")
    require_supported_granularity(cast(SimParams, p), "gpu3gpp")
    with pytest.raises(NotImplementedError, match="freq_granularity"):
        require_supported_granularity(cast(SimParams, p), "native")


# --------------------------------------------------------------------------- #
# 1. UMa routing
# --------------------------------------------------------------------------- #
def test_uma_routes_through_the_factory() -> None:
    # The block default is the meta-value "auto"; routing lives in
    # get_channel_backend, not the loader.
    blocks, _, _ = load_blocks(None)
    assert blocks["channel"].backend == "auto"
    assert blocks["channel"].model == "UMa"
    assert get_channel_backend("auto", model="UMa").name == resolve_backend_name(
        "auto", model="UMa"
    )
    assert get_channel_backend("native", model="UMa").name == "native"
    # the model is preserved on the resolved block.
    blocks, _, _ = load_blocks(None, overrides={"channel.model": "UMa"})
    assert blocks["channel"].model == "UMa"


def test_auto_resolves_to_gpu3gpp_only_when_it_can_run() -> None:
    """Automatic routing must return a backend available on this machine."""
    resolved = resolve_backend_name("auto", model="UMa")
    assert resolved == ("gpu3gpp" if gpu3gpp_is_available() else "native")
    assert get_channel_backend("auto", model="UMa").name == resolved
    assert get_channel_backend(None).name == resolved  # None is an alias for auto
    if not gpu3gpp_is_available():
        assert isinstance(get_channel_backend("auto", model="UMa"), NativeChannelBackend)
        assert resolve_backend_name("auto", model="UMi") == "gpu3gpp"


# --------------------------------------------------------------------------- #
# 3. the model selector is carried verbatim through the trivial loader
# --------------------------------------------------------------------------- #
def test_model_carried_through_loader() -> None:
    # The loader is now a trivial 1:1 deserializer; the channel block validates
    # only the backend, so the model string is carried through verbatim (model
    # validation/gating moved downstream to the backend / build_params).
    blocks, _, _ = load_blocks(None, overrides={"channel.model": "UMi"})
    assert blocks["channel"].model == "UMi"


# --------------------------------------------------------------------------- #
# 5. backend = "gpu3gpp" + UMa loads offline (the package is checked downstream)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 2 + 6. non-UMa requires gpu3gppchan (when absent)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    not _GPU3GPP_ABSENT, reason="gpu3gppchan installed; absent-package path not exercisable"
)
def test_non_uma_without_package_is_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """UMi routing reaches the gpu3gpp install gate when CUDA is available."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ChannelBackendError, match=r"uv sync \(requires Linux or Windows"):
        get_channel_backend("gpu3gpp", model="UMi")
    with pytest.raises(ChannelBackendError, match=r"uv sync \(requires Linux or Windows"):
        get_channel_backend("auto", model="UMi")
