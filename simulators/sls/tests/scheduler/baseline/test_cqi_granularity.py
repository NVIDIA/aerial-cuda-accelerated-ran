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

"""Which CQI form each algorithm receives, and who decides.

Unlike the CSI period, this genuinely resolves per algorithm: RAT 1 reports one
wideband CQI per UE while ``greedy`` adapts per allocation and reads that axis.
Deriving it keeps either algorithm from silently receiving the other's form, which
a shared default could not do without making one of them wrong.

The mapping lives in the parameter builder, not in ``feedback/``: that layer sits
below ``scheduler/`` and cannot see an algorithm name.
"""

from __future__ import annotations

import pytest

from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.sim_params import SimParams


def _params(csi: Csi | tuple[Csi, Csi], algorithm: str, *, duplex: str = "FDD") -> SimParams:
    return build_params(
        scene=Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(model="UMa"),
        csi=csi,
        harq=Harq(),
        scheduler=Scheduler(algorithm=algorithm),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=100),
        duplex=duplex,
        direction="dl",
        num_slots=1,
        tdd_pattern="DDDSU" if duplex == "TDD" else "",
        build_codebook=False,
        build_phy=False,
    )


def _granularity(params: SimParams, source: str = "csirs") -> str:
    process = next(p for p in params.feedback_processes if p.source == source)
    return process.cqi_granularity


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [("baseline", "wideband"), ("greedy", "per_allocation")],
)
def test_an_unset_granularity_follows_the_algorithm(algorithm: str, expected: str) -> None:
    assert _granularity(_params(Csi(type="csirs"), algorithm)) == expected


@pytest.mark.parametrize("granularity", ["wideband", "per_allocation"])
def test_greedy_keeps_both_explicit_granularity_options(granularity: str) -> None:
    csi = Csi(type="csirs", cqi_granularity=granularity)

    assert _granularity(_params(csi, "greedy")) == granularity


@pytest.mark.parametrize("duplex", ["FDD", "TDD"])
def test_baseline_rejects_an_explicit_per_allocation_cqi(duplex: str) -> None:
    csi = Csi(type="csirs", cqi_granularity="per_allocation")

    with pytest.raises(ValueError, match="the baseline scheduler requires wideband CSI-RS CQI"):
        _params(csi, "baseline", duplex=duplex)


def test_baseline_accepts_an_explicit_wideband_cqi() -> None:
    csi = Csi(type="csirs", cqi_granularity="wideband")

    assert _granularity(_params(csi, "baseline")) == "wideband"


def test_a_gnb_measured_source_keeps_its_per_allocation_form_under_rat_1() -> None:
    """The collapse models a report; SRS is the gNB's own measurement."""
    csi = (Csi(type="csirs"), Csi(type="srs"))

    params = _params(csi, "baseline")

    assert _granularity(params, "csirs") == "wideband"
    assert _granularity(params, "srs") == "per_allocation"
