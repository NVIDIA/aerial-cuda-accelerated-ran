#!/usr/bin/env python3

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

"""Unit tests of airan_mlp.py, the Python writer of cumacAiranInference MLP files.

Without NumPy, running this file exits with 77 (a CTest skip), and unittest discovery skips the module.
"""
import os
import struct
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    if __name__ == "__main__":
        print("SKIPPED: NumPy is not installed")
        sys.exit(77)
    raise unittest.SkipTest("NumPy is not installed")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
import airan_mlp  # noqa: E402


def _layer_norm_model() -> list:
    """The model of the LayerNorm case of the C++ test (test_airanMlp.cpp)."""
    return [airan_mlp.MlpLayer(weight=np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32),
                               bias=np.zeros(3, dtype=np.float32), activation="silu",
                               gamma=np.array([1.0, 2.0, 0.5], dtype=np.float32),
                               beta=np.array([0.0, 0.1, -0.1], dtype=np.float32))]


class AiranMlpTest(unittest.TestCase):
    def test_layout(self):
        layers = [airan_mlp.MlpLayer(np.ones((3, 4), np.float32), np.zeros(3, np.float32), "relu"),
                  airan_mlp.MlpLayer(np.ones((2, 3), np.float32), np.zeros(2, np.float32),
                                     gamma=np.ones(2, np.float32), beta=np.zeros(2, np.float32))]
        data = airan_mlp.to_bytes(layers)
        self.assertEqual(data[:8], b"AIRANMLP")
        self.assertEqual(struct.unpack_from("<II", data, 8), (1, 2))
        self.assertEqual(struct.unpack_from("<IIII", data, 16), (4, 3, 1, 0))
        self.assertEqual(struct.unpack_from("<IIII", data, 32), (3, 2, 0, airan_mlp.LAYER_NORM))
        self.assertEqual(len(data), 48 + 4 * (12 + 3 + 6 + 2 + 2 + 2))

    def test_round_trip(self):
        rng = np.random.default_rng(3)
        layers = [airan_mlp.MlpLayer(rng.standard_normal((16, 24)).astype(np.float32),
                                     rng.standard_normal(16).astype(np.float32), "silu",
                                     rng.standard_normal(16).astype(np.float32),
                                     rng.standard_normal(16).astype(np.float32)),
                  airan_mlp.MlpLayer(rng.standard_normal((5, 16)).astype(np.float32),
                                     rng.standard_normal(5).astype(np.float32))]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.mlp")
            airan_mlp.write_mlp(path, layers)
            parsed = airan_mlp.read_mlp(path)
        self.assertEqual(len(parsed), 2)
        for want, got in zip(layers, parsed):
            np.testing.assert_array_equal(got.weight, want.weight)
            np.testing.assert_array_equal(got.bias, want.bias)
            self.assertEqual(got.activation, want.activation)
            self.assertEqual(got.gamma is None, want.gamma is None)
        np.testing.assert_array_equal(parsed[0].gamma, layers[0].gamma)
        x = rng.standard_normal((7, 24))
        np.testing.assert_allclose(airan_mlp.forward(parsed, x), airan_mlp.forward(layers, x), rtol=1e-6)

    def test_forward_evaluates_the_stored_float32_parameters(self):
        # 16777217 is not a float32: the file stores 16777216, so the output is 0 before and after a round trip.
        layer = airan_mlp.MlpLayer(np.array([[16777217.0, -16777216.0]]), np.zeros(1))
        reloaded = airan_mlp.from_bytes(airan_mlp.to_bytes([layer]))
        np.testing.assert_array_equal(airan_mlp.forward([layer], [[1.0, 1.0]]), [[0.0]])
        np.testing.assert_array_equal(airan_mlp.forward(reloaded, [[1.0, 1.0]]), [[0.0]])

    def test_layer_norm_forward_matches_the_cpp_reference(self):
        y = airan_mlp.forward(_layer_norm_model(), np.array([[1.0, 2.0]]))
        np.testing.assert_allclose(y[0], [-0.27814253, 0.05249792, 0.32041507], atol=1e-7)

    def test_rejects_broken_models_and_files(self):
        good = airan_mlp.MlpLayer(np.ones((3, 4), np.float32), np.zeros(3, np.float32))
        with self.assertRaises(ValueError):
            airan_mlp.to_bytes([good, airan_mlp.MlpLayer(np.ones((2, 5), np.float32), np.zeros(2, np.float32))])
        with self.assertRaises(ValueError):
            airan_mlp.to_bytes([airan_mlp.MlpLayer(np.ones((3, 4)), np.zeros(3), "tanh")])
        with self.assertRaises(ValueError):
            airan_mlp.to_bytes([airan_mlp.MlpLayer(np.full((3, 4), np.nan), np.zeros(3))])
        with self.assertRaises(ValueError):
            airan_mlp.to_bytes([airan_mlp.MlpLayer(np.ones((3, 4)), np.zeros(3), gamma=np.ones(3))])
        data = airan_mlp.to_bytes([good])
        for broken in (b"X" + data[1:], data[:-1], data + b"\0"):
            with self.assertRaises(ValueError):
                airan_mlp.from_bytes(broken)


if __name__ == "__main__":
    unittest.main()
