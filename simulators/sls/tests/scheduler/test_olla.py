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

"""OLLA link adaptation — characterization tests."""

from __future__ import annotations

import pytest

from _sim_params import sim_params
from aerial_sls.link_adaptation.olla import _OLLA_MAX, _OLLA_MIN, OLLA
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_link_state


def _p() -> SimParams:
    # OLLA.update reads p.phy.mcs_table to derive max_mcs.
    # build_codebook=False skips the expensive codebook build; unneeded for OLLA tests.
    return sim_params(num_tiers=0, num_ues_cell=2, build_codebook=False)


def _max_mcs(p: SimParams) -> int:
    # Real gate in OLLA.update:
    #   max_mcs = int(p.phy.mcs_table[:, 0].max())
    # MCS_TABLE column 0 runs 0..27, so max_mcs == 27.
    # ACK with mcs_ue >= max_mcs → no step up (condition is mcs_ue < max_mcs).
    assert p.phy is not None
    return int(p.phy.mcs_table[:, 0].max())


def test_nack_steps_down_and_floor_clamps() -> None:
    p = _p()
    offsets = init_link_state(p, "dl").olla_offsets
    offsets[0, 0] = _OLLA_MIN
    OLLA.update(p, offsets, ue=0, n_mu=1, nack=True, mcs=10)
    assert float(offsets[0, 0]) == pytest.approx(_OLLA_MIN)


def test_ack_steps_up_and_ceiling_clamps() -> None:
    p = _p()
    offsets = init_link_state(p, "dl").olla_offsets
    offsets[0, 0] = _OLLA_MAX
    # MCS 26 is below max_mcs=27 → step-up gate is open; ceiling clamps.
    OLLA.update(p, offsets, ue=0, n_mu=1, nack=False, mcs=_max_mcs(p) - 1)
    assert float(offsets[0, 0]) == pytest.approx(_OLLA_MAX)


def test_ack_at_max_mcs_no_step_up() -> None:
    p = _p()
    offsets = init_link_state(p, "dl").olla_offsets
    offsets[0, 0] = 1.0
    # mcs_ue == max_mcs=27 → condition (mcs_ue < max_mcs) is False → no update.
    OLLA.update(p, offsets, ue=0, n_mu=1, nack=False, mcs=_max_mcs(p))
    assert float(offsets[0, 0]) == pytest.approx(1.0)


def test_nack_then_ack_direction() -> None:
    p = _p()
    offsets = init_link_state(p, "dl").olla_offsets
    offsets[0, 0] = 1.0
    OLLA.update(p, offsets, ue=0, n_mu=1, nack=True, mcs=10)
    after_nack = float(offsets[0, 0])
    assert after_nack < 1.0
    OLLA.update(p, offsets, ue=0, n_mu=1, nack=False, mcs=10)
    assert float(offsets[0, 0]) > after_nack
