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

"""Tests of the post-training calibration (``python -m pytest tests``); the GPU tests are skipped without a GPU.

The test that runs the whole calibration on a deploy bundle needs ``ML_CHEST_TEST_BUNDLE``.
"""
import math
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import fp8  # noqa: E402
from quant.calibrate import (CalibrationBatch, CalibrationConfig, _ActivationCollector,  # noqa: E402
                             boundary_scales_of, choose_activation_scales, fit_affine_bounds)

GPU = torch.cuda.is_available()
BUNDLE = os.environ.get("ML_CHEST_TEST_BUNDLE")


def _is_power_of_two(value: float) -> bool:
    """True for 2**k."""
    return value > 0 and math.log2(value) == round(math.log2(value))


@unittest.skipUnless(GPU, "needs a GPU")
class ActivationScaleTest(unittest.TestCase):
    """Activation scale selection."""

    def test_power_of_two_and_no_larger_than_saturation(self) -> None:
        collector = _ActivationCollector(seed=0)
        torch.manual_seed(0)
        op = "enc_stages.0.pool.linear"
        for _ in range(3):
            collector.operator_input(op, torch.randn(4, 32, 64, device="cuda") * 5)
        scales, amax = choose_activation_scales(collector, "mse")
        scale = scales[fp8.act_key(op)]
        self.assertTrue(_is_power_of_two(scale))
        saturation_exponent = math.ceil(math.log2(amax[fp8.act_key(op)] / fp8.E4M3_MAX))
        self.assertLessEqual(scale, 2.0 ** saturation_exponent)               # never coarser than "no saturation"
        no_saturation, _ = choose_activation_scales(collector, "amax")
        self.assertEqual(no_saturation[fp8.act_key(op)], 2.0 ** saturation_exponent)

    def test_aliased_operators_share_a_key(self) -> None:
        collector = _ActivationCollector(seed=0)
        x = torch.randn(2, 8, 8, device="cuda")
        collector.operator_input("dec_stages.0.up.skip_geglu_v", x)
        collector.operator_input("dec_stages.0.up.skip_geglu_g", x)
        self.assertEqual(list(collector.amax), ["dec_stages.0.up.skip_geglu_v"])


@unittest.skipUnless(GPU, "needs a GPU")
class BoundaryScaleTest(unittest.TestCase):
    """Boundary scale selection."""

    def test_scales(self) -> None:
        torch.manual_seed(0)
        t = (torch.randn(6, 5000, device="cuda") * torch.tensor([0.1, 1, 5, 20, 0.01, 3], device="cuda").view(-1, 1))
        out = boundary_scales_of(t, torch.Generator(device="cuda").manual_seed(0))
        self.assertTrue(_is_power_of_two(out["pt"]))
        self.assertEqual(out["pc"].shape, (6,))
        self.assertTrue(all(_is_power_of_two(float(s)) for s in out["pc2"]))
        # the per-channel scale follows the channel magnitude
        self.assertTrue(bool((out["pc"][3] > out["pc"][0]) and (out["pc"][0] > out["pc"][4])))


@unittest.skipUnless(GPU, "needs a GPU")
class ClampFitTest(unittest.TestCase):
    """The fit of hard bounds to a smooth clamp."""

    def test_fit_beats_the_trained_bounds(self) -> None:
        torch.manual_seed(0)
        channels = 4
        site = "enc_stages.0.swin.block#attn"                      # a two-sided guard site
        params = {
            "enc_stages.0.swin.block.clamp_a": torch.tensor(-2.0),
            "enc_stages.0.swin.block.clamp_gap": torch.tensor(0.5413),          # softplus(0.5413) ~ 1 -> hi = -1 + ...
            "enc_stages.0.swin.block.clamp_ta": torch.tensor(0.5),
            "enc_stages.0.swin.block.clamp_tb": torch.tensor(0.5),
        }
        u = torch.randn(channels, 4000) * 2.0
        cfg = CalibrationConfig(clamp_fit_steps=200)
        # the registry gives the site 32 channels; use a stand-in registry entry of the right size
        import quant.calibrate as calibrate_module
        original = dict(calibrate_module.SWIN_BLOCKS)
        calibrate_module.SWIN_BLOCKS["enc_stages.0.swin.block"] = (channels, "gelu", 1)
        try:
            fit = fit_affine_bounds({k: v.cuda() for k, v in params.items()}, {site: u}, [site], cfg)[site]
        finally:
            calibrate_module.SWIN_BLOCKS.clear()
            calibrate_module.SWIN_BLOCKS.update(original)
        self.assertLessEqual(fit["rel_fit"], fit["rel_v1"] + 1e-6)             # never worse than the trained bounds
        self.assertEqual(fit["lo"].shape, (channels,))
        self.assertTrue(bool((fit["lo"] < fit["hi"]).all()))


@unittest.skipUnless(GPU and BUNDLE, "set ML_CHEST_TEST_BUNDLE (needs a GPU)")
class CalibrationOnBundleTest(unittest.TestCase):
    """The whole calibration on the parameters of a deploy bundle."""

    def test_end_to_end(self) -> None:
        from quant import load_bundle
        from quant.calibrate import calibrate_network
        bundle = load_bundle(BUNDLE, device="cuda")
        torch.manual_seed(0)
        batches = [CalibrationBatch(torch.randn(4, 8, 192).half().float(),
                                    (torch.full((4,), 30), torch.full((4,), 160))) for _ in range(2)]
        cfg = CalibrationConfig(fp16_ops=bundle.fp16_ops, clamp_fit_steps=50)
        result = calibrate_network(bundle.params, batches, cfg)
        self.assertEqual(set(result.act_scales), {fp8.act_key(n) for n in fp8.QNAMES})
        self.assertTrue(all(_is_power_of_two(s) for s in result.act_scales.values()))
        for name, factors in result.headroom.items():
            self.assertTrue(bool((factors >= 1).all()), name)
            self.assertTrue(all(_is_power_of_two(float(f)) for f in factors), name)
        self.assertEqual(set(result.boundary_scales), {"E", "D", "S0", "S1", "S2", "PS0", "U0", "PS1", "PS2", "DS2"})
        self.assertEqual(result.clamp.pn, "hard")


if __name__ == "__main__":
    unittest.main()
