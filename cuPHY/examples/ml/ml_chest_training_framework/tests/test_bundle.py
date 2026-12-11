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

"""Round trip of the deploy bundle writer and reader (``python -m pytest tests``)."""
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import load_bundle, write_bundle  # noqa: E402
from quant.clamp import ClampConfig  # noqa: E402


class BundleRoundTripTest(unittest.TestCase):
    """``load_bundle(write_bundle(x))`` returns what was written."""

    def test_round_trip(self) -> None:
        params = {"a.weight": torch.randn(4, 3), "a.hc_hi": torch.rand(4), "idx": torch.arange(5)}
        clamp = ClampConfig(pn="hard", guard="hard", gmc="smooth", site={"x#attn": "smooth"})
        headroom = {"op": torch.tensor([1.0, 2.0, 4.0])}
        scales = {"U0": {"pt": 0.5, "pc": torch.rand(3), "pc2": torch.tensor([1.0, 2.0, 0.5])}}
        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, params, clamp, {"op.key": 0.25}, headroom, scales, ["op", "op2"], "U0:pt",
                         p2_fold=False, model_variant="variant")
            loaded = load_bundle(directory, device="cpu")
        self.assertEqual(list(loaded.params), list(params))
        for key, value in params.items():
            self.assertTrue(torch.equal(loaded.params[key], value), key)
        self.assertEqual(loaded.clamp.to_dict(), clamp.to_dict())
        self.assertEqual(loaded.act_scales, {"op.key": 0.25})
        self.assertTrue(torch.equal(loaded.headroom["op"], headroom["op"]))
        self.assertEqual(loaded.boundary_scales["U0"]["pt"], 0.5)
        self.assertTrue(torch.equal(loaded.boundary_scales["U0"]["pc"], scales["U0"]["pc"]))
        self.assertEqual(loaded.fp16_ops, ["op", "op2"])
        self.assertEqual(loaded.boundary_modes, "U0:pt")
        self.assertFalse(loaded.p2_fold)
        self.assertEqual(loaded.model_variant, "variant")


if __name__ == "__main__":
    unittest.main()
