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

"""Offline tests for configuration lowering and derived simulation parameters.

Exact integer/structural derived params and unsupported-branch guards.
"""

from __future__ import annotations

import math

import pytest

from _sim_params import sim_params
from aerial_sls import Csi, RuntimeContext, SimConfig, Simulation
from aerial_sls.frame import SIMULATION_MODES, simulation_mode_for


# --------------------------------------------------------------------------- #
# offline structural checks
# --------------------------------------------------------------------------- #
def test_derived_integer_params() -> None:
    s = sim_params(simulation_mode=3, tdd_pattern="DDDDDDDSUU", build_codebook=False)
    assert s.subarray_v == 3
    assert s.num_tx == 64
    assert s.num_rx == 4
    assert s.size_fft == 4096
    assert (s.max_rbs_allowed, s.max_rbs_scheduled) == (273, 272)
    assert s.num_prbgs == 17
    assert s.num_sites == 7
    assert s.num_cells == 21
    assert s.num_ues == 210
    assert s.total_res == 3264
    assert s.guard_band_length == 416
    assert s.subcarrier_inds.numel() == 3264
    assert s.subcarrier_inds_mid.numel() == 272
    assert len(s.tdd_slot_struct) == 10
    assert s.slot_times.numel() == 1000


def test_subcarrier_inds_zero_based_contiguous() -> None:
    """The scheduled physical band is centred on the zero-based FFT grid."""
    s = sim_params(build_codebook=False)
    assert int(s.subcarrier_inds[0]) == 416
    assert int(s.subcarrier_inds[-1]) == 3679
    assert int(s.subcarrier_inds_mid[0]) == 422
    assert int(s.subcarrier_inds_mid[-1]) == 3674


def test_max_power_ul() -> None:
    """The runtime uses the default UL per-subcarrier power cap."""
    assert math.isclose(
        sim_params(build_codebook=False, build_phy=False).max_power_ul,
        10 * math.log10(200.0),
        rel_tol=0,
        abs_tol=1e-12,
    )


@pytest.mark.parametrize(
    ("duplex", "direction", "mode"),
    [("FDD", "dl", 1), ("FDD", "ul", 2), ("TDD", "dl", 3), ("TDD", "ul", 4), ("TDD", "both", 5)],
)
def test_supported_simulation_modes(duplex: str, direction: str, mode: int) -> None:
    """The in-scope (duplex, direction) pairs resolve to the right mode."""
    cfg = SimConfig(
        duplex=duplex,
        direction=direction,
        tdd_pattern="DDDSU" if duplex == "TDD" else "",
    )
    assert cfg.simulation_mode == mode
    assert simulation_mode_for(duplex, direction) == mode


@pytest.mark.parametrize(
    ("duplex", "direction"),
    [("FDD", "both"), ("FDD", "sideways"), ("PDD", "dl")],
)
def test_unsupported_duplex_direction_rejected(duplex: str, direction: str) -> None:
    """SimConfig rejects (duplex, direction) pairs outside the supported set."""
    assert (duplex, direction) not in SIMULATION_MODES
    with pytest.raises(ValueError):
        SimConfig(duplex=duplex, direction=direction)


def test_unsupported_branches_raise() -> None:
    with pytest.raises(NotImplementedError):
        # only UMa/UMi in the parameter switch
        sim_params(scenario="RMa")
    with pytest.raises(ValueError, match="tdd_pattern"):
        sim_params(simulation_mode=3, tdd_pattern="DDXUU")
    with pytest.raises(ValueError, match="missing required slot types"):
        sim_params(simulation_mode=5, tdd_pattern="DDDDD")
    # Reject bandwidths absent from TS 38.101-1 Table 5.3.2-1.
    with pytest.raises(NotImplementedError, match=r"bandwidth_mhz=35 is not supported"):
        sim_params(bw_dl_mhz=35)


def test_rank_above_supported_codebooks_rejected_during_lowering() -> None:
    with pytest.raises(NotImplementedError, match="rank-1 and rank-2 codebooks"):
        Simulation(csi=Csi(max_rank=4), runtime=RuntimeContext(device="cpu")).build_params(1)


def test_umi_sets_site_height() -> None:
    """UMi uses a 10 m site height and 200 m inter-site distance."""
    s = sim_params(scenario="UMi", build_codebook=False, build_phy=False)
    assert s.site_height == 10.0
    assert s.isd == 200.0
