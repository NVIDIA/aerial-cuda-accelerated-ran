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

"""Shared PDSCH/CSI-RS resource-grid contracts for the live DLMIX builder."""

import pytest

from aerial_lls.catalogs.mixed_downlink._generated_compatibility_builder import (
    buildSysParForDlmixCaseLive,
)


@pytest.mark.parametrize(
    ("case_number", "prb_limit", "expected_start", "expected_width", "trs_start"),
    [
        (2936, 7, 20, 7, None),
        (2984, 7, 0, 7, None),
        (3080, 7, 0, 7, 42),
        (2936, 60, 20, 42, None),
        (2984, 60, 0, 60, None),
        (3080, 60, 0, 36, 216),
    ],
)
def test_prb_limit_preserves_shared_pdsch_and_trs_grid(
    case_number: int,
    prb_limit: int,
    expected_start: int,
    expected_width: int,
    trs_start: int | None,
) -> None:
    system = buildSysParForDlmixCaseLive(case_number, VARY_PRB_NUM=prb_limit)

    assert int(system.testAlloc.pdsch) == 6
    assert [int(pdu.rbStart) for pdu in system.pdsch] == [
        expected_start + index * expected_width for index in range(6)
    ]
    assert [int(pdu.rbSize) for pdu in system.pdsch] == [expected_width] * 6
    if trs_start is None:
        assert int(system.testAlloc.csirs) == 0
    else:
        assert int(system.testAlloc.csirs) == 3
        assert [int(pdu.StartRB) for pdu in system.csirs] == [trs_start, trs_start, 0]
        assert [int(pdu.NrOfRBs) for pdu in system.csirs] == [52, 52, 273]
