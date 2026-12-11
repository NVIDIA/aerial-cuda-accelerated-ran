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

"""LLS PUSCH SNR-vector and margin helper gates."""

from __future__ import annotations

import pytest

from aerial_lls.regression.applications.performance.testPerformance_pusch import (
    _parse_snr_offsets,
)
from aerial_lls.regression.performance_snr_margin import (
    interpolate_target_snr,
    validate_margin_request,
)
from aerial_lls.test.testPerformance_pusch import _normalize_cli_argv


def test_matlab_snr_vector_grammar_matches_lls() -> None:
    assert _parse_snr_offsets("-0.2,0,0.2") == [-0.2, 0.0, 0.2]
    assert _parse_snr_offsets("-2:2:2") == [-2.0, 0.0, 2.0]
    assert _normalize_cli_argv(
        ["7950", "--snr-offset", "-0.2", "0", "0.2", "--frames", "10"]
    ) == [
        "7950",
        "--snr-offset=-0.2 0 0.2",
        "--frames",
        "10",
    ]


def test_margin_validation_and_monotonic_crossing_match_lls() -> None:
    assert validate_margin_request(0.3, [-0.2, 0.0, 0.2]) == 0.3
    assert interpolate_target_snr(
        [-0.2, 0.0, 0.2], [0.42, 0.19, 0.065], 0.30
    ) == pytest.approx(-0.0956521739)
    with pytest.raises(ValueError, match="exactly one zero"):
        validate_margin_request(0.3, [-0.2, 0.2])
