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

"""Reference buffer conversion uses the public export's shapes and units."""

from __future__ import annotations

import importlib
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.channel.uma import UmaConfig
from aerial_lls.channel.uma.reference import realization_from_reference
from tests.integration.channel.test_uma_contracts import make_clusters, make_link


def exported_state() -> tuple[SimpleNamespace, SimpleNamespace]:
    native = make_clusters()
    fields = {
        name: getattr(native, name).flatten().tolist()
        for name in (
            "delays",
            "powers",
            "strongest2clustersIdx",
            "phi_n_m_AoA",
            "phi_n_m_AoD",
            "theta_n_m_ZOA",
            "theta_n_m_ZOD",
            "xpr",
        )
    }
    fields.update(
        nCluster=2,
        nRayPerCluster=20,
        phi_n_AoA=[0.0, 0.0],
        phi_n_AoD=[0.0, 0.0],
        theta_n_ZOA=[90.0, 90.0],
        theta_n_ZOD=[90.0, 90.0],
        randomPhases=[[0.0] * 160, [1.0] * 160, [2.0] * 160],
    )
    return SimpleNamespace(**asdict(make_link())), SimpleNamespace(**fields)


def test_import_and_conversion_do_not_require_wheel_or_cupy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "gpu3gppchan", None)
    monkeypatch.setitem(sys.modules, "cupy", None)
    importlib.reload(importlib.import_module("aerial_lls.channel.uma.reference"))
    link, clusters = exported_state()
    result = realization_from_reference(UmaConfig(), link, clusters)
    assert result.clusters.randomPhases.shape == (2, 20, 4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_conversion_owns_buffers_and_selects_sector(
    dtype: torch.dtype,
) -> None:
    link, clusters = exported_state()
    rng_before = torch.random.get_rng_state().clone()
    result = realization_from_reference(
        UmaConfig(), link, clusters, sector_index=2, dtype=dtype
    )
    assert result.dtype == dtype
    assert torch.equal(
        result.clusters.randomPhases, torch.full((2, 20, 4), 2.0, dtype=dtype)
    )
    clusters.powers[0] = 0.0
    clusters.randomPhases[2][0] = -1.0
    assert result.clusters.powers[0].item() == 0.75
    assert result.clusters.randomPhases[0, 0, 0].item() == 2.0
    assert torch.equal(torch.random.get_rng_state(), rng_before)


@pytest.mark.parametrize("sector", [-1, 3, 1.5])
def test_reference_conversion_rejects_invalid_sector(sector: int | float) -> None:
    link, clusters = exported_state()
    with pytest.raises((ValueError, TypeError)):
        realization_from_reference(UmaConfig(), link, clusters, sector_index=sector)


def test_reference_conversion_rejects_wrong_ray_count_or_precision() -> None:
    link, clusters = exported_state()
    clusters.nRayPerCluster = 19
    with pytest.raises(ValueError):
        realization_from_reference(UmaConfig(), link, clusters)
    clusters.nRayPerCluster = 20
    with pytest.raises(ValueError):
        realization_from_reference(UmaConfig(), link, clusters, dtype=torch.float16)


def test_reference_nanosecond_delays_are_converted_to_seconds() -> None:
    link, clusters = exported_state()
    link.DS = 100.0
    clusters.delays = [0.0, 100.0]
    result = realization_from_reference(UmaConfig(), link, clusters)
    assert result.link.delay_spread_seconds == pytest.approx(1e-7)
    assert result.clusters.delays[1].item() == pytest.approx(1e-7)


def test_reference_rejects_fractional_cluster_indices() -> None:
    link, clusters = exported_state()
    clusters.strongest2clustersIdx = [0.0, 0.5]
    with pytest.raises(ValueError):
        realization_from_reference(UmaConfig(), link, clusters)


def test_reference_conversion_detaches_tensor_source_storage() -> None:
    link, clusters = exported_state()
    clusters.xpr = torch.full((40,), 10.0, dtype=torch.float64)
    result = realization_from_reference(UmaConfig(), link, clusters)
    clusters.xpr.zero_()
    assert torch.equal(
        result.clusters.xpr, torch.full((2, 20), 10.0, dtype=torch.float64)
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_conversion_supports_cuda_and_both_transmit_port_counts(
    dtype: torch.dtype,
) -> None:
    from aerial_lls.channel.uma import UmaArray

    link, clusters = exported_state()
    config = UmaConfig(ue_array=UmaArray(polarization_deg=(0.0, 90.0)))
    result = realization_from_reference(
        config, link, clusters, device="cuda", dtype=dtype
    )
    assert result.device.type == "cuda"
    assert result.dtype == dtype
    assert result.config.ue_array.num_ports == 2
    assert torch.equal(
        result.clusters.powers.cpu(), torch.tensor([0.75, 0.25], dtype=dtype)
    )
