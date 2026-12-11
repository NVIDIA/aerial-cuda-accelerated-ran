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

"""Configurable carrier bandwidth — RB/FFT derivation and validation.

These tests cover the supported bandwidth table, FFT derivation, and the number
of complete scheduler allocations that fit within each carrier.
"""

from __future__ import annotations

import pytest

from aerial_sls import RuntimeContext
from aerial_sls.api._params_builder import _MAX_RBS_ALLOWED, _max_rbs_for, _size_fft_for
from aerial_sls.api.phy import Phy
from aerial_sls.api.scene import Scene
from aerial_sls.api.simulation import Simulation
from aerial_sls.scheduler import Scheduler
from aerial_sls.sim_params import SimParams


def _params(bw: int, alloc: int = 16, ue_cell: int = 2, scs: int = 30) -> SimParams:
    sc = Scene(num_tiers=0, num_ues_cell=ue_cell)
    sc.drop_ues(seed=42)
    return Simulation(
        sc,
        phy=Phy(bandwidth_mhz=bw, subcarrier_spacing_khz=scs),
        scheduler=Scheduler(allocation_size_rbs=alloc),
        runtime=RuntimeContext(device="cpu"),
    ).build_params()


# (bw, NRB, scheduled at a 16-RB allocation, size_fft). The scheduled column is
# what a 16-RB grid tiles, which is why 10 MHz reads 16 and 100 MHz reads 272.
_BANDWIDTHS = [(10, 24, 16, 512), (20, 51, 48, 1024), (100, 273, 272, 4096)]


@pytest.mark.parametrize(("bw", "nrb", "scheduled", "fft"), _BANDWIDTHS)
def test_each_bandwidth_schedules_what_its_grid_tiles(
    bw: int, nrb: int, scheduled: int, fft: int
) -> None:
    """RB counts and FFT sizes are spec values; only the scheduled total is derived."""
    allowed, sched = _max_rbs_for(bw, 16)
    assert (allowed, sched) == (nrb, scheduled)
    assert _size_fft_for(allowed) == fft


def test_fifty_mhz_now_resolves() -> None:
    """50 MHz had RB counts but no FFT size, so it raised NotImplementedError."""
    p = _params(50, alloc=4)
    assert (p.max_rbs_allowed, p.max_rbs_scheduled) == (133, 132)
    assert p.size_fft == 2048
    assert p.num_prbgs == 33


def test_size_fft_covers_the_occupied_subcarriers() -> None:
    """The FFT must hold every occupied subcarrier, and be a power of two."""
    for scs, table in _MAX_RBS_ALLOWED.items():
        for bw, nrb in table.items():
            fft = _size_fft_for(nrb)
            where = f"{bw} MHz @ {scs} kHz"
            assert fft >= nrb * 12, f"{where}: FFT {fft} < {nrb * 12} subcarriers"
            assert fft & (fft - 1) == 0, f"{where}: FFT {fft} is not a power of two"
            assert fft // 2 < nrb * 12, f"{where}: FFT {fft} is larger than necessary"


def test_sampling_rate_follows_the_fft() -> None:
    p = _params(50, alloc=4)
    assert p.sampling_rate_mhz == pytest.approx(p.size_fft * p.scs_khz / 1000.0)


def test_scheduled_rbs_are_a_whole_number_of_allocations() -> None:
    for bw in (20, 40, 60, 90):
        for alloc in (4, 8, 16):
            allowed, sched = _max_rbs_for(bw, alloc)
            assert sched % alloc == 0
            assert sched <= allowed


def test_unsupported_bandwidth_lists_the_supported_ones() -> None:
    with pytest.raises(NotImplementedError, match=r"bandwidth_mhz=7 is not supported") as exc:
        _params(7)
    assert "100" in str(exc.value)  # the supported set is named, not just rejected


def test_bandwidth_too_narrow_for_the_allocation_size_is_rejected() -> None:
    """5 MHz carries 11 RBs, so a 16-RB allocation cannot fit even once."""
    with pytest.raises(ValueError, match=r"cannot hold even one scheduler allocation"):
        _params(5, alloc=16)


def test_a_remainder_is_excluded_rather_than_claimed() -> None:
    """10 MHz allows 24 RBs, of which a 16-RB grid tiles one allocation.

    The remaining 8 are unreachable, so ``max_rbs_scheduled`` is 16 and the
    throughput correction is 24/16. It used to report 24 scheduled while
    tiling 16, which made ``scaling_ratio_scheduler`` claim no correction was
    needed for a third of the band.
    """
    p = _params(10, alloc=16)
    assert p.max_rbs_scheduled == 16
    assert p.num_prbgs == 1
    assert p.scaling_ratio_scheduler == pytest.approx(24 / 16)


@pytest.mark.parametrize(("bw", "nrb"), [(5, 25), (10, 52), (20, 106), (30, 160), (50, 270)])
def test_fifteen_khz_rb_counts_match_the_spec(bw: int, nrb: int) -> None:
    """TS 38.101-1 Table 5.3.2-1, FR1, 15 kHz column."""
    assert _params(bw, alloc=8, scs=15).max_rbs_allowed == nrb


def test_slot_duration_follows_the_numerology() -> None:
    assert _params(20, scs=15).slot_duration == pytest.approx(1e-03)
    assert _params(20, scs=30).slot_duration == pytest.approx(0.5e-03)


def test_sampling_rate_follows_the_scs() -> None:
    p = _params(20, alloc=8, scs=15)
    assert p.sampling_rate_mhz == pytest.approx(p.size_fft * 15 / 1000.0)


def test_bandwidth_valid_at_30_khz_can_be_invalid_at_15() -> None:
    """100 MHz has no 15 kHz column; the error must name the SCS it checked."""
    _params(100, scs=30)
    with pytest.raises(NotImplementedError, match=r"not supported at 15 kHz SCS"):
        _params(100, scs=15)


def test_unsupported_scs_is_rejected() -> None:
    with pytest.raises(NotImplementedError, match=r"subcarrier_spacing_khz=60"):
        _params(20, scs=60)


def test_the_same_rule_applies_at_every_subcarrier_spacing() -> None:
    """One rule now, so the only thing the spacing changes is the RB count."""
    assert _max_rbs_for(20, 16, 30)[1] == 48  # 51 // 16 * 16
    assert _max_rbs_for(20, 16, 15)[1] == 96  # 106 // 16 * 16


@pytest.mark.slow
@pytest.mark.parametrize(("bw", "alloc"), [(20, 4), (50, 4)])
def test_non_default_bandwidth_runs_end_to_end(bw: int, alloc: int) -> None:
    sc = Scene(num_tiers=0, num_ues_cell=3)
    sc.drop_ues(seed=7)
    sim = Simulation(
        sc,
        phy=Phy(bandwidth_mhz=bw),
        scheduler=Scheduler(allocation_size_rbs=alloc),
        runtime=RuntimeContext(device="cpu"),
    )
    res = sim.run(num_slots=2, verbose=False, skip_memory_check=True)
    assert float(res.cell_tbs.sum()) > 0.0
