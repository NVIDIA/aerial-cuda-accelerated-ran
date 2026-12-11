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

"""Tests of the normalisation of the raw (complex) input of ``ChestEstimator`` and of its use in ``eval_prb.py``."""
import json
import math
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset.transform import DMRSTransform  # noqa: E402
from eval_prb import build_model  # noqa: E402
from models import ChestEstimator  # noqa: E402


def _complex_input() -> torch.Tensor:
    """LS input [B, F, P, R, T] with a power far from one."""
    torch.manual_seed(0)
    return 7.0 * torch.complex(torch.randn(2, 192, 1, 4, 1), torch.randn(2, 192, 1, 4, 1))


class RawInputNormalisationTest(unittest.TestCase):
    """``normalize_raw_input`` makes the raw-input path follow ``train.normalize_input``."""

    def setUp(self) -> None:
        self.model = ChestEstimator()
        self.x = _complex_input()

    def test_default_is_unit_power(self) -> None:
        """By default every sample has unit power and the output is scaled back by the normaliser."""
        self.assertTrue(self.model.normalize_raw_input)
        out = self.model._preprocess_input(self.x).float()
        power = out.pow(2).sum(dim=1).mean(dim=(1, 2))        # |re|^2 + |im|^2 summed over the Rx antennas
        self.assertTrue(torch.allclose(power, torch.full_like(power, 4.0), rtol=2e-2))
        self.assertTrue(bool((self.model.norm_factor > 1.0).all()))

    def test_disabled_matches_the_training_transform(self) -> None:
        """Without normalisation the network input is the training transform's input, and nothing is scaled back."""
        self.model.normalize_raw_input = False
        out = self.model._preprocess_input(self.x)
        expected, norm = DMRSTransform(normalize_input=False).transform_batch(self.x)
        self.assertIsNone(norm)
        self.assertEqual(out.dtype, torch.float16)
        self.assertTrue(torch.allclose(out.float(), expected, atol=1e-2, rtol=1e-3))
        self.assertTrue(torch.equal(self.model.norm_factor, torch.ones(2, 1, 1, 1)))
        self.assertGreater(float(expected.abs().max()), 0.0)

    def test_enabled_matches_the_training_transform(self) -> None:
        """With normalisation the network input is the training transform's input as well."""
        out = self.model._preprocess_input(self.x)
        expected, norm = DMRSTransform(normalize_input=True).transform_batch(self.x)
        self.assertTrue(torch.allclose(out.float(), expected, atol=1e-2, rtol=1e-2))
        self.assertTrue(torch.allclose(self.model.norm_factor, norm, rtol=1e-4))

    def test_eval_reads_the_training_flag(self) -> None:
        """``eval_prb.build_model`` carries ``train.normalize_input`` of the run config into the model."""
        with tempfile.TemporaryDirectory() as directory:
            for value, expected in ((False, False), (True, True), (None, True)):
                config = {"model": {}, "train": {} if value is None else {"normalize_input": value}}
                path = os.path.join(directory, "config.json")
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(config, handle)
                model = build_model(path, None, True, torch.device("cpu"))
                self.assertEqual(model.normalize_raw_input, expected, value)

    def test_sqrt2_convention(self) -> None:
        """The 1/sqrt(2) of the transform is applied in both modes (checked on one value)."""
        self.model.normalize_raw_input = False
        x = torch.zeros(1, 192, 1, 4, 1, dtype=torch.complex64)
        x[0, 0, 0, 0, 0] = 2.0
        out = self.model._preprocess_input(x).float()
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 2.0 / math.sqrt(2), places=2)


if __name__ == "__main__":
    unittest.main()
