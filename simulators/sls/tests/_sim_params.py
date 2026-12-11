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

"""Test helper: build a :class:`SimParams` from legacy InputParams-style kwargs.

``InputParams`` / ``build_sim_params`` were removed; the canonical builder is
``build_params(scene=, channel=, csi=, ...)``. This shim maps the old flat
kwargs the tests used onto the corresponding config-block fields so the test
bodies stay compact and the block->SimParams mapping lives in one place.
"""

from __future__ import annotations

from aerial_sls import Channel, Csi, Harq, Phy, RuntimeContext, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.sim_params import SimParams

# simulation_mode -> (duplex, direction); inverse of api.sim_config._MODE.
_MODE_INV = {
    1: ("FDD", "dl"),
    2: ("FDD", "ul"),
    3: ("TDD", "dl"),
    4: ("TDD", "ul"),
    5: ("TDD", "both"),
}


def sim_params(
    *,
    runtime: RuntimeContext | None = None,
    num_tiers: int = 1,
    num_ues_cell: int = 10,
    isd: float = 200.0,
    carrier_frequency_ghz: float = 3.5,
    ue_speed_kmh: float = 3.0,
    bs_ant: tuple[int, int] = (12, 8),
    bs_subarray: tuple[int, int] = (3, 1),
    num_slots: int = 1000,
    bw_dl_mhz: int = 100,
    scenario: str = "UMa",
    simulation_mode: int = 1,
    tdd_pattern: str = "",
    traffic_model: int = 0,
    traffic_lambda: float = 50.0,
    channel_coherence_slots: int = 1,
    include_ce_error_model: int = 0,
    srs_or_csirs_based_dl_bf: int = 2,
    max_ue_rank: int = 2,
    harq_mode: str = "off",
    retx_csi_rank: str = "locked",
    build_codebook: bool = True,
    build_phy: bool = True,
) -> SimParams:
    """Build SimParams from compact, explicitly calibrated test-fixture defaults."""
    duplex, direction = _MODE_INV[simulation_mode]
    # csi.type: 1 -> SRS-based, 2 -> CSI-RS-based ("perfect" also maps to 2).
    csi_type = "srs" if srs_or_csirs_based_dl_bf == 1 else "csirs"
    if direction == "ul":
        csi_type = "srs"
    csi = (
        (Csi(type="csirs", max_rank=max_ue_rank), Csi(type="srs", max_rank=max_ue_rank))
        if direction == "both"
        else Csi(type=csi_type, max_rank=max_ue_rank)
    )
    return build_params(
        runtime=runtime or RuntimeContext(device="cpu"),
        scene=Scene(
            num_tiers=num_tiers,
            num_ues_cell=num_ues_cell,
            isd=isd,
            carrier_frequency_ghz=carrier_frequency_ghz,
            ue_speed_kmh=ue_speed_kmh,
            bs_ant=bs_ant,
            bs_subarray=bs_subarray,
        ),
        channel=Channel(model=scenario, coherence_slots=channel_coherence_slots),
        csi=csi,
        harq=Harq(mode=harq_mode, retx_csi_rank=retx_csi_rank),
        scheduler=Scheduler(),
        traffic=Traffic(
            model=("full_buffer" if traffic_model == 0 else "nfb"),
            arrival_lambda=traffic_lambda,
        ),
        phy=Phy(
            bandwidth_mhz=bw_dl_mhz,
            ce_error_model=bool(include_ce_error_model),
        ),
        duplex=duplex,
        direction=direction,
        num_slots=num_slots,
        tdd_pattern=tdd_pattern,
        build_codebook=build_codebook,
        build_phy=build_phy,
    )
