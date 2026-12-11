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

"""Tests of the differentiable chain and the quantisation-aware fine-tuning (``python -m pytest tests``).

The GPU tests build a small network from a randomly initialised ``ChestEstimator`` and need no data; the test on a
deploy bundle needs ``ML_CHEST_TEST_BUNDLE``.
"""
import os
import sys
import unittest
from dataclasses import asdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from configs import MIXED_SPLIT, ModelConfig, QuantConfig  # noqa: E402
from models import ChestEstimator  # noqa: E402
from quant import CalibrationBatch, CalibrationConfig, calibrate_network, fp8, load_bundle  # noqa: E402
from quant.chain import QuantizedChain, _exact_softmax, _approx_exp  # noqa: E402
from quant.fold import folded_parameters  # noqa: E402
from quant.qat import QuantizedNetwork, finalize_bundle, network_from_calibration  # noqa: E402

GPU = torch.cuda.is_available()
BUNDLE = os.environ.get("ML_CHEST_TEST_BUNDLE")


class SteTest(unittest.TestCase):
    """Straight-through rounding."""

    def test_forward_is_the_rounding_and_gradient_is_identity(self) -> None:
        x = (torch.randn(64) * 30).requires_grad_(True)
        y = fp8.e4m3_round_ste(x)
        self.assertTrue(torch.equal(y, fp8.e4m3_round(x.detach())))
        (y * torch.arange(64.0)).sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.arange(64.0)))


class SoftmaxGradientTest(unittest.TestCase):
    """The approximate softmax takes the gradient of the exact softmax."""

    def test_exact_softmax_gradient_by_finite_differences(self) -> None:
        torch.manual_seed(0)
        scores = torch.randn(2, 3, 4, 5, 5, dtype=torch.float64)
        valid = (torch.rand(2, 1, 4, 1, 5) > 0.3).double()
        valid[..., 0] = 1.0
        self.assertTrue(torch.autograd.gradcheck(lambda s: _exact_softmax(s, valid), (scores.requires_grad_(True),),
                                                 eps=1e-6, atol=1e-5))

    def test_masked_keys_get_zero_weight(self) -> None:
        scores = torch.randn(1, 1, 1, 3, 4)
        valid = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 1, 1, 4)
        probs = _exact_softmax(scores, valid)
        self.assertTrue(bool((probs[..., 2:] == 0).all()))
        self.assertTrue(torch.allclose(probs.sum(-1), torch.ones(1, 1, 1, 3), atol=1e-5))

    def test_approximate_exp_is_monotonic_and_positive(self) -> None:
        scores = torch.linspace(-12.0, 12.0, 2001)
        weights = _approx_exp(scores).float()
        self.assertTrue(bool((weights >= 0).all()))
        self.assertTrue(bool((weights[1:] >= weights[:-1]).all()))


@unittest.skipUnless(GPU, "needs a GPU")
class QatStepTest(unittest.TestCase):
    """A small network end to end: calibrate, fine-tune a few steps, write a bundle."""

    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(0)
        kw = asdict(ModelConfig())
        for key in ("pretrain_path", "pretrain_use_ema", "pretrain_reinit"):
            kw.pop(key)
        cls.params = {k: v.cuda() for k, v in folded_parameters(ChestEstimator(**kw)).items()}
        cls.cfg = CalibrationConfig(fp16_ops=MIXED_SPLIT.split(","), clamp_fit_steps=20, boundary_modes="S2:qop,U0:pt")
        g = torch.Generator().manual_seed(1)
        cls.batches = [CalibrationBatch(torch.randn(4, 8, 192, generator=g).half().float(),
                                        (torch.full((4,), 30), torch.full((4,), 160))) for _ in range(2)]
        cls.result = calibrate_network(cls.params, cls.batches, cls.cfg)

    def test_forward_equals_the_verified_chain(self) -> None:
        net = network_from_calibration(self.result, self.cfg, True).cuda()
        from quant.boundary import make_boundary_specs
        specs = make_boundary_specs(self.cfg.boundary_modes, self.result.boundary_scales, self.result.params,
                                    self.result.act_scales, self.result.clamp)
        chain = QuantizedChain(self.result.params, self.result.clamp, self.result.act_scales, self.result.headroom,
                               specs, self.cfg.fp16_ops)
        x = torch.randn(2, 8, 192, 2, device="cuda").half().float()
        mask = torch.zeros(2, 1, 192, device="cuda")
        mask[:, :, 30:160] = 1.0
        with torch.no_grad():
            self.assertTrue(torch.equal(net(x, allocation_mask=mask), chain.forward_core(x, allocation_mask=mask)))

    def test_gradients_and_a_few_steps(self) -> None:
        net = network_from_calibration(self.result, self.cfg, True).cuda()
        trainable = [p for p in net.parameters() if p.requires_grad]
        self.assertGreater(len(trainable), 100)
        self.assertTrue(all(p.dtype == torch.float32 for p in trainable))
        x = torch.randn(4, 8, 192, 2, device="cuda").half().float()
        mask = torch.zeros(4, 1, 192, device="cuda")
        mask[:, :, 30:160] = 1.0
        target = torch.randn(4, 8, 192, 2, device="cuda")
        optimiser = torch.optim.Adam(trainable, lr=1e-4)
        losses = []
        for _ in range(6):
            loss = ((net(x, allocation_mask=mask) - target) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            grads = [p.grad for p in trainable if p.grad is not None]
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
            self.assertGreater(len(grads), 100)
            optimiser.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0])

    def test_bound_group_and_frozen_buffers(self) -> None:
        net = network_from_calibration(self.result, self.cfg, True).cuda()
        self.assertGreater(len(net.bound_parameters()), 10)
        self.assertTrue(all("__hc_" in k for k in net.bound_keys))
        frozen = network_from_calibration(self.result, self.cfg, False).cuda()
        self.assertEqual(len(frozen.bound_parameters()), 0)
        self.assertTrue(all(not n.endswith("running_sqmean") for n, p in net.named_parameters()))

    def test_bundle_round_trip_and_export(self) -> None:
        import tempfile
        from quant import export_runtime_weights
        net = network_from_calibration(self.result, self.cfg, True).cuda()
        with tempfile.TemporaryDirectory() as directory:
            params, headroom = finalize_bundle(os.path.join(directory, "bundle"), net, self.batches, self.cfg)
            bundle = load_bundle(os.path.join(directory, "bundle"), device="cuda")
            self.assertEqual(set(bundle.params), set(params))
            self.assertTrue(all(bool((h >= 1).all()) for h in bundle.headroom.values()))
            files = export_runtime_weights(bundle, os.path.join(directory, "weights"))
            self.assertTrue(all(os.path.getsize(p) > 0 for p in files.values()))


@unittest.skipUnless(GPU and BUNDLE, "set ML_CHEST_TEST_BUNDLE (needs a GPU)")
class BundleForwardTest(unittest.TestCase):
    """The differentiable network on a deploy bundle reproduces the verified chain."""

    def test_forward_identical(self) -> None:
        bundle = load_bundle(BUNDLE, device="cuda")
        net = QuantizedNetwork(bundle.params, bundle.clamp, bundle.act_scales, bundle.headroom,
                               bundle.boundary_scales, bundle.boundary_modes, bundle.fp16_ops).cuda()
        chain = QuantizedChain.from_bundle(bundle)
        x = torch.randn(2, 8, 192, 2, device="cuda").half().float()
        mask = torch.zeros(2, 1, 192, device="cuda")
        mask[:, :, 30:160] = 1.0
        with torch.no_grad():
            self.assertTrue(torch.equal(net(x, allocation_mask=mask), chain.forward_core(x, allocation_mask=mask)))


class ExportClipTest(unittest.TestCase):
    """The runtime weights that qat.py writes use the runtime's hc_hi clip by default."""

    def test_default_clip(self) -> None:
        """``quant.hc_hi_clip`` is 4.25 (docs/EXPORT.md)."""
        self.assertEqual(QuantConfig().hc_hi_clip, 4.25)


if __name__ == "__main__":
    unittest.main()
