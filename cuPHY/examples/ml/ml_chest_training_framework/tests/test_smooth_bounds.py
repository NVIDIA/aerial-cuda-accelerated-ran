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

"""Tests of the smooth clamp bounds that the consumer's +-64 guard checks (``quant.boundary.limit_smooth_bounds``)."""
import os
import sys
import unittest
from typing import Dict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant.boundary import QOP_CLAMPED, limit_smooth_bounds, smooth_bounds_ok  # noqa: E402
from quant.clamp import ClampConfig, smooth_params  # noqa: E402

SITES = [spec["pn"] for spec in QOP_CLAMPED.values()]


def _params(hi: float, lo: float, soft: float = 1.0) -> Dict[str, torch.Tensor]:
    """The four smooth-clamp parameters of every site the guard looks at (``clamp_t*`` through a softplus)."""
    params: Dict[str, torch.Tensor] = {}
    for site in SITES:
        params[site + ".clamp_b"] = torch.tensor(hi)
        params[site + ".clamp_a"] = torch.tensor(lo)
        params[site + ".clamp_tb"] = torch.tensor(soft)
        params[site + ".clamp_ta"] = torch.tensor(soft)
    return params


def _smooth() -> ClampConfig:
    """All sites smooth."""
    return ClampConfig(pn="smooth")


def _saturate(v: torch.Tensor, params: Dict[str, torch.Tensor], site: str) -> torch.Tensor:
    """The smooth saturation of ``models.layers.PowerNorm2d`` with the parameters of ``site``."""
    b, a = params[site + ".clamp_b"], params[site + ".clamp_a"]
    tb, ta = F.softplus(params[site + ".clamp_tb"]) + 1e-4, F.softplus(params[site + ".clamp_ta"]) + 1e-4
    v = 0.5 * (v + b - torch.sqrt((v - b) ** 2 + tb * tb))
    return 0.5 * (v + a + torch.sqrt((v - a) ** 2 + ta * ta))


class SmoothBoundsTest(unittest.TestCase):
    """The initial bounds fail the guard; limiting them keeps the function and satisfies it."""

    def test_initial_bounds_fail_the_guard(self) -> None:
        """Bounds at +-64 with the initial softness are outside the guard range."""
        self.assertFalse(smooth_bounds_ok(smooth_params(_params(64.0, -64.0), SITES[0])))

    def test_limit_keeps_the_function_and_passes(self) -> None:
        """Activations of a normal size are saturated the same before and after, and the guard holds after."""
        params = _params(63.97, -63.98)
        before = {k: v.clone() for k, v in params.items()}
        changed = limit_smooth_bounds(params, _smooth())
        self.assertEqual(len(changed), len(SITES))
        v = torch.linspace(-8.0, 8.0, 101)
        for site in SITES:
            self.assertTrue(smooth_bounds_ok(smooth_params(params, site)))
            self.assertTrue(torch.allclose(_saturate(v, before, site), _saturate(v, params, site), atol=1e-4))
        for site in SITES:       # the softness parameters are not touched
            for leaf in (".clamp_ta", ".clamp_tb"):
                self.assertTrue(torch.equal(before[site + leaf], params[site + leaf]))

    def test_tight_bounds_are_left_alone(self) -> None:
        """Trained bounds (a few units) are not touched."""
        params = _params(0.9, -1.0)
        before = {k: v.clone() for k, v in params.items()}
        self.assertEqual(limit_smooth_bounds(params, _smooth()), [])
        self.assertTrue(all(torch.equal(before[k], params[k]) for k in params))

    def test_hard_sites_are_not_looked_at(self) -> None:
        """A site in hard mode has no smooth bounds to limit."""
        params = _params(64.0, -64.0)
        self.assertEqual(limit_smooth_bounds(params, ClampConfig(pn="hard")), [])


if __name__ == "__main__":
    unittest.main()
