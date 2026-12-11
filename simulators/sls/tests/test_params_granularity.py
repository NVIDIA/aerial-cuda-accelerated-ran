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

from __future__ import annotations

import pytest

from aerial_sls import RuntimeContext
from aerial_sls.api.scene import Scene
from aerial_sls.channel import Channel
from aerial_sls.sim_params import SimParams


def test_channel_rbs_per_prbg_rejects_zero() -> None:
    with pytest.raises(ValueError):
        Channel(backend="gpu3gpp", freq_granularity="prbg", rbs_per_prbg=0)


def _params(
    freq_granularity: str, rbs_per_prbg: int | None = None, backend: str = "native"
) -> SimParams:
    sc = Scene(num_tiers=0, num_ues_cell=10)
    sc.drop_ues(seed=42)
    return sc._build_params(
        channel=Channel(
            backend=backend, freq_granularity=freq_granularity, rbs_per_prbg=rbs_per_prbg
        ),
        runtime=RuntimeContext(device="cpu"),
    )


def test_nsub_subcarrier() -> None:
    p = _params("subcarrier")
    assert p.freq_samples_per_prbg == p.scheduler_allocation_size_rbs * 12  # 192
    assert p.n_freq == p.num_prbgs * p.freq_samples_per_prbg
    assert p.total_res == p.n_freq == 3264  # 17 allocations * 192


def test_nsub_prbg_default() -> None:
    assert Channel(backend="gpu3gpp", freq_granularity="prbg").rbs_per_prbg is None
    p = _params("prbg", backend="gpu3gpp")
    assert p.freq_samples_per_prbg == 1
    assert p.n_freq == p.num_prbgs
    assert p.n_prbg == p.num_prbgs


def test_nsub_prb() -> None:
    p = _params("prb", backend="gpu3gpp")
    assert p.freq_samples_per_prbg == p.scheduler_allocation_size_rbs  # 16
    assert p.n_freq == p.max_rbs_scheduled


def test_nsub_prbg_custom_size() -> None:
    p = _params("prbg", rbs_per_prbg=4, backend="gpu3gpp")
    assert p.freq_samples_per_prbg == p.scheduler_allocation_size_rbs // 4  # 4
    assert p.num_prbgs == 17
    assert p.n_freq == p.n_prbg == 68
    assert p.max_rbs_scheduled == p.num_prbgs * p.scheduler_allocation_size_rbs == 272
