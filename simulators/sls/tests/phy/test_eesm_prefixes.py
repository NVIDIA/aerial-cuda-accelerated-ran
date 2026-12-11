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

"""Physical-width prefix evaluation preserves separate-width MCS decisions."""

from __future__ import annotations

import pytest
import torch

from aerial_sls import RuntimeContext
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy import default_phy_params, eesm_bler, eesm_bler_prefixes


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ]
)
def device(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("profile, rank", [("low", 1), ("zero-nominal", 1), ("selective", 2)])
def test_prefixes_match_independent_widths(
    device: str, dtype: torch.dtype, profile: str, rank: int
) -> None:
    phy = default_phy_params(runtime=RuntimeContext(device=device, dtype=dtype))
    if profile == "selective":
        sinr = torch.logspace(-0.8, 1.4, 272 * rank, device=device, dtype=dtype).reshape(272, rank)
    else:
        sinr = torch.full(
            (272, rank), 10 ** (-0.5 if profile == "low" else -0.515), device=device, dtype=dtype
        )
    expected_bler = torch.stack(
        [
            eesm_bler(sinr[:w].flatten(), phy.eesm_tables, rank, 1, num_physical_prbs=w)
            for w in range(1, 273)
        ]
    )
    actual_bler = eesm_bler_prefixes(sinr, phy.eesm_tables, decision_threshold=0.1)
    rtol, atol = (2e-4, 2e-5) if dtype == torch.float32 else (1e-12, 1e-13)
    torch.testing.assert_close(actual_bler, expected_bler, rtol=rtol, atol=atol)
    assert torch.equal(actual_bler < 0.1, expected_bler < 0.1)
    expected = [
        ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            sinr[:w], rank, phy, target_bler=0.1, num_physical_prbs=w
        )
        for w in range(1, 273)
    ]
    actual = ILLA().prefix_sinr_to_mcs_to_tbs(sinr, phy, target_bler=0.1)
    for field, values in zip(actual, zip(*expected, strict=True), strict=True):
        assert torch.equal(field, torch.stack(values))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_prefixes_preserve_strict_threshold_at_rounding_boundary(
    device: str, dtype: torch.dtype
) -> None:
    phy = default_phy_params(runtime=RuntimeContext(device=device, dtype=dtype))
    sinr = torch.linspace(0.3, 0.5, 31, device=device, dtype=dtype)[:, None]
    bler = eesm_bler(sinr.flatten(), phy.eesm_tables, 1, 1, num_physical_prbs=31)
    index = int(((bler > 0) & (bler < 1)).nonzero()[0])
    threshold = bler[index]
    for target in (
        threshold,
        threshold.nextafter(threshold.new_tensor(0)),
        threshold.nextafter(threshold.new_tensor(1)),
    ):
        expected = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            sinr, 1, phy, target_bler=float(target), num_physical_prbs=31
        )
        actual = ILLA().prefix_sinr_to_mcs_to_tbs(sinr, phy, target_bler=float(target))
        assert all(torch.equal(a[-1], e) for a, e in zip(actual, expected, strict=True))


@pytest.mark.parametrize("shape", [(0, 1), (273, 1), (2, 0), (2, 3), (2,)])
def test_prefixes_reject_unsupported_shapes(shape: tuple[int, int] | tuple[int]) -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    with pytest.raises(ValueError):
        eesm_bler_prefixes(torch.ones(shape), phy.eesm_tables, decision_threshold=0.1)
