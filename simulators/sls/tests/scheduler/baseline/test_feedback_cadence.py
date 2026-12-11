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

"""The baseline scheduler reads the CSI-RS CQI on the cadence configured for that feedback process.

Cadence belongs to the feedback process, not to the scheduler: the scheduler spec's
160 ms CQI period is ``Csi.availability_rate_ms`` on the CSI-RS process. There is no
separate CQI-period field, and adding one would name the same quantity twice, since
``FeedbackProcess.from_config`` derives ``period_slots`` from this field alone.

Nothing here resolves per algorithm, and nothing in the package does: both
algorithms derive the same period from the same configuration, just as they derive
the same allocation count from the same band.
"""

from __future__ import annotations

from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.sim_params import SimParams

# 100 MHz at 30 kHz SCS gives 0.5 ms slots, so 160 ms is 320 slots.
_CQI_PERIOD_MS = 160.0
_CQI_PERIOD_SLOTS = 320


def _params(csi: Csi | tuple[Csi, Csi], algorithm: str = "baseline") -> SimParams:
    return build_params(
        scene=Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(model="UMa"),
        csi=csi,
        harq=Harq(),
        scheduler=Scheduler(algorithm=algorithm),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=100),
        duplex="FDD",
        direction="dl",
        num_slots=1,
        tdd_pattern="",
        build_codebook=False,
        build_phy=False,
    )


def _periods(params: SimParams) -> dict[str, int]:
    return {process.source: process.period_slots for process in params.feedback_processes}


def test_baseline_resolves_the_spec_cqi_period() -> None:
    params = _params(Csi(type="csirs", availability_rate_ms=_CQI_PERIOD_MS))

    assert params.dl_report_source == "csirs"
    assert _periods(params) == {"csirs": _CQI_PERIOD_SLOTS}


def test_cqi_cadence_is_independent_of_the_srs_cadence() -> None:
    """WP1b adds SRS beams; its faster cadence must not disturb the CQI period."""
    params = _params(
        (
            Csi(type="csirs", availability_rate_ms=_CQI_PERIOD_MS),
            Csi(type="srs", availability_rate_ms=5.0),
        )
    )

    assert _periods(params) == {"csirs": _CQI_PERIOD_SLOTS, "srs": 10}
    assert params.dl_report_source == "csirs"


def test_cqi_period_does_not_depend_on_the_algorithm() -> None:
    csi = Csi(type="csirs", availability_rate_ms=_CQI_PERIOD_MS)

    assert _periods(_params(csi, algorithm="baseline")) == _periods(
        _params(csi, algorithm="greedy")
    )
