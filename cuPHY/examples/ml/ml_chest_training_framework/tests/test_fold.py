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

"""Tests of ``quant.fold.folded_parameters`` on a small synthetic network (no data, no GPU)."""
import json
import os
import sys
import tempfile
import unittest

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models.layers import RepBlockDense  # noqa: E402
from models.checkpoint import init_from_ckpt, load_weights, read_qat_parameters  # noqa: E402
from quant.fold import folded_parameters, unfold_parameters  # noqa: E402


class _Toy(nn.Module):
    """A re-parameterised convolution, a plain parameter and a non-persistent integer buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.stage = nn.Module()
        self.stage.dense = RepBlockDense(32, [5, 3, 1], block=16)
        self.scale = nn.Parameter(torch.ones(4))
        self.register_buffer("idx", torch.arange(6), persistent=False)


class FoldTest(unittest.TestCase):
    """Folding keeps the function and renames the branch parameters."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = _Toy()
        for branch in self.model.stage.dense.branches:
            nn.init.normal_(branch.weight, std=0.3)
            nn.init.normal_(branch.bias, std=0.1)

    def test_names(self) -> None:
        folded = folded_parameters(self.model)
        self.assertEqual(set(folded), {"scale", "idx", "stage.dense.weight", "stage.dense.bias"})
        self.assertEqual(folded["idx"].dtype, torch.int64)
        self.assertEqual(folded["stage.dense.weight"].shape, self.model.stage.dense.branches[0].weight.shape)

    def test_equivalence(self) -> None:
        folded = folded_parameters(self.model)
        fused = self.model.stage.dense.fold()
        x = torch.randn(2, 32, 40, 1)
        with torch.no_grad():
            expected = self.model.stage.dense(x)
            actual = fused(x)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.equal(folded["stage.dense.weight"], fused.weight.float()))

    def test_model_unchanged(self) -> None:
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        folded_parameters(self.model)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(before[key], value), key)


if __name__ == "__main__":
    unittest.main()


class UnfoldTest(unittest.TestCase):
    """The parameters of a deploy bundle load into the unfolded network (a pretrain from a bundle)."""

    def setUp(self) -> None:
        torch.manual_seed(1)
        self.model = _Toy()
        for branch in self.model.stage.dense.branches:
            nn.init.normal_(branch.weight, std=0.3)
            nn.init.normal_(branch.bias, std=0.1)
        self.folded = folded_parameters(self.model)

    def _bundle_file(self, directory: str) -> str:
        """Write a parameter file like ``quant.bundle.write_bundle`` does, with an extra clamp bound."""
        params = dict(self.folded)
        params["stage.hc_hi"] = torch.ones(3)          # a tensor of the quantised network only
        path = os.path.join(directory, "hc_params_qat.pt")
        torch.save({"P": params, "meta": {"cfg": {}, "fold": True}}, path)
        return path

    def test_function_is_kept(self) -> None:
        """A fresh network that holds the unfolded parameters computes what the trained one computed."""
        fresh = _Toy()
        fresh.load_state_dict(unfold_parameters(fresh, self.folded), strict=True)
        x = torch.randn(2, 32, 40, 1)
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.model.stage.dense(x), fresh.stage.dense(x), atol=1e-5, rtol=1e-5))
        for branch in fresh.stage.dense.branches[1:]:
            self.assertEqual(float(branch.weight.abs().sum()), 0.0)
        self.assertTrue(torch.equal(self.folded["scale"], fresh.scale.detach()))

    def test_load_from_file_and_directory(self) -> None:
        """``load_weights`` and ``init_from_ckpt`` take the parameter file and the bundle directory."""
        with tempfile.TemporaryDirectory() as directory:
            path = self._bundle_file(directory)
            with open(os.path.join(directory, "deploy_meta.json"), "w", encoding="utf-8") as handle:
                json.dump({"files": {"P_file": "hc_params_qat.pt"}}, handle)
            x = torch.randn(2, 32, 40, 1)
            for source in (path, directory):
                fresh = _Toy()
                load_weights(fresh, source)
                other = _Toy()
                init_from_ckpt(other, source)
                with torch.no_grad():
                    expected = self.model.stage.dense(x)
                    self.assertTrue(torch.allclose(expected, fresh.stage.dense(x), atol=1e-5, rtol=1e-5))
                    self.assertTrue(torch.allclose(expected, other.stage.dense(x), atol=1e-5, rtol=1e-5))

    @unittest.skipUnless(os.environ.get("ML_CHEST_TEST_BUNDLE"), "set ML_CHEST_TEST_BUNDLE to a deploy bundle directory")
    def test_real_bundle_loads_strictly(self) -> None:
        """Every parameter of the framework's network is filled from the parameter file of a real deploy bundle."""
        from configs import ModelConfig
        from dataclasses import asdict
        from models import ChestEstimator
        kwargs = {k: v for k, v in asdict(ModelConfig()).items() if not k.startswith("pretrain_")}
        model = ChestEstimator(**kwargs)
        load_weights(model, os.environ["ML_CHEST_TEST_BUNDLE"])

    def test_other_files_are_not_bundles(self) -> None:
        """A Lightning checkpoint, a plain state dict and a missing deploy_meta.json are not bundle parameters."""
        with tempfile.TemporaryDirectory() as directory:
            plain = os.path.join(directory, "plain.pt")
            torch.save(self.model.state_dict(), plain)
            self.assertIsNone(read_qat_parameters(plain))
            self.assertIsNone(read_qat_parameters(os.path.join(directory, "model.ckpt")))
            self.assertIsNone(read_qat_parameters(directory))
