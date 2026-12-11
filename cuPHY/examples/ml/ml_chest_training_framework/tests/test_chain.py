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

"""Tests of the fake-quantised chain (``python -m pytest tests``).

The tests that need a deploy bundle and a GPU run when ``ML_CHEST_TEST_BUNDLE`` points to the bundle directory.
"""
import os
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import fp8  # noqa: E402
from quant.boundary import quantize_boundary  # noqa: E402
from quant.chain import QuantizedChain, _block_dense_core, key_range, window_padding  # noqa: E402

BUNDLE = os.environ.get("ML_CHEST_TEST_BUNDLE")


class GeometryTest(unittest.TestCase):
    """Window padding and the allocation key range."""

    def test_window_padding(self) -> None:
        self.assertEqual(window_padding(832, 16, 0), (0, 0))
        self.assertEqual(window_padding(52, 16, 0), (0, 12))
        self.assertEqual(window_padding(52, 32, 16), (16, 28))
        self.assertEqual(window_padding(832, 16, 8), (8, 8))

    def test_key_range(self) -> None:
        reliability = torch.full((2, 1, 10), -1.0)
        reliability[0, 0, 3:7] = 1.0
        reliability[1, 0, 0:10] = 0.9
        first, last = key_range(reliability, pad_top=5)
        self.assertEqual(first.tolist(), [8, 5])
        self.assertEqual(last.tolist(), [11, 14])
        with self.assertRaises(ValueError):
            key_range(torch.full((1, 1, 4), -1.0), 0)


class BoundaryTest(unittest.TestCase):
    """Fake quantisation of the stage boundaries."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.t = torch.randn(2, 8, 16) * 20

    def test_off(self) -> None:
        self.assertTrue(torch.equal(quantize_boundary(self.t, None), self.t))
        self.assertTrue(torch.equal(quantize_boundary(self.t, {"mode": "off"}), self.t))

    def test_per_tensor(self) -> None:
        spec = {"mode": "pt", "scale": 0.25}
        q = quantize_boundary(self.t, spec)
        self.assertTrue(torch.equal(quantize_boundary(q, spec), q))                # idempotent
        self.assertTrue(torch.equal(q, fp8.e4m3_round(self.t / 0.25) * 0.25))

    def test_raw_consumer_native(self) -> None:
        spec = {"mode": "qop", "qop": {"kind": "raw", "sA": 0.5}}
        self.assertTrue(torch.equal(quantize_boundary(self.t, spec), fp8.e4m3_round(self.t / 0.5) * 0.5))

    def test_clamped_consumer_native_is_identity(self) -> None:
        for kind in ("pn_hard", "pn_smooth"):
            spec = {"mode": "qop", "qop": {"kind": kind, "sA": 0.5}}
            self.assertTrue(torch.equal(quantize_boundary(self.t, spec), self.t))

    def test_folded_epilogue_is_rejected(self) -> None:
        spec = {"mode": "qop", "p2_fold": True, "qop": {"kind": "pn_hard", "sA": 0.5}}
        with self.assertRaises(NotImplementedError):
            quantize_boundary(self.t, spec)


class BlockDenseTest(unittest.TestCase):
    """The bias-free block-dense convolution against an explicit per-group convolution."""

    def test_matches_grouped_convolution(self) -> None:
        torch.manual_seed(1)
        k, groups, block = 5, 2, 4
        x = torch.randn(3, groups * block, 20)
        w = torch.randn(k, groups, block, block)
        y = _block_dense_core(x, w, dilation=1, pad=None)
        xp = F.pad(x.unsqueeze(-1), (0, 0, k // 2, k // 2), mode="replicate").squeeze(-1)
        expected = torch.zeros_like(y)
        for g in range(groups):
            for o in range(block):
                for t in range(k):
                    for c in range(block):
                        expected[:, g * block + o] += w[t, g, c, o] * xp[:, g * block + c, t:t + 20]
        self.assertTrue(torch.allclose(y, expected, atol=1e-5, rtol=1e-5))


@unittest.skipUnless(BUNDLE and torch.cuda.is_available(), "set ML_CHEST_TEST_BUNDLE (needs a GPU)")
class ChainBundleTest(unittest.TestCase):
    """The chain on a deploy bundle."""

    @classmethod
    def setUpClass(cls) -> None:
        from quant import load_bundle
        cls.chain = QuantizedChain.from_bundle(load_bundle(BUNDLE, device="cuda"))

    def test_shapes_and_mask(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(4, 8, 192, device="cuda").half().float()
        first = torch.full((4,), 40, device="cuda")
        last = torch.full((4,), 150, device="cuda")
        with torch.no_grad():
            masked = self.chain(x, (first, last))
            free = self.chain(x)
        self.assertEqual(tuple(masked["Y"].shape), (4, 8, 192))
        self.assertEqual(tuple(masked["PS1"].shape), (4, 64, 24))
        self.assertTrue(all(bool(torch.isfinite(v).all()) for v in masked.values()))
        self.assertFalse(torch.equal(masked["Y"], free["Y"]))                      # the key mask has an effect

    def test_core_drop_in(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(2, 8, 100, 2, device="cuda")
        reliability = torch.ones(2, 1, 100, device="cuda")
        with torch.no_grad():
            y = self.chain.forward_core(x, reliability)
        self.assertEqual(tuple(y.shape), (2, 8, 100, 2))


if __name__ == "__main__":
    unittest.main()
