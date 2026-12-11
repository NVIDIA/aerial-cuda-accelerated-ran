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

"""Tests of the Muon / AdamW parameter split and of the installed Muon package (update scale, conv filters, closure)."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from muon import SingleDeviceMuonWithAuxAdam, muon_update, zeropower_via_newtonschulz5  # noqa: E402
import utils.optimizer as optimizer_mod  # noqa: E402
from utils.optimizer import check_muon_package, create_optimizer, muon_param_split  # noqa: E402


class _Block(nn.Module):
    """A toy stage with a matrix, a conv filter, a bias and a 3-D position-bias table."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.conv = nn.Conv2d(4, 8, kernel_size=(3, 1))
        self.pos_embedding = nn.Parameter(torch.zeros(2, 31, 1))


class _Net(nn.Module):
    """Stages are matched by name; the embedding is not a hidden stage."""

    def __init__(self) -> None:
        super().__init__()
        self.enc_stages = nn.ModuleList([_Block()])
        self.embed = nn.Linear(4, 8)


class ParamSplitTest(unittest.TestCase):
    """Which tensors Muon optimises."""

    def test_matrices_and_filters_to_muon_biases_tables_to_adamw(self) -> None:
        """2-D and 4-D weights of the stages go to Muon; biases, 3-D tables and the embedding to AdamW."""
        muon, other = muon_param_split(_Net())
        self.assertEqual(sorted(n for n, _ in muon), ["enc_stages.0.conv.weight", "enc_stages.0.linear.weight"])
        names = {n for n, _ in other}
        self.assertIn("enc_stages.0.pos_embedding", names)
        self.assertIn("enc_stages.0.linear.bias", names)
        self.assertIn("embed.weight", names)
        self.assertEqual(len(muon) + len(other), len(list(_Net().parameters())))


class UpdateScaleTest(unittest.TestCase):
    """The update is scaled by the shape of the orthogonalised (flattened) matrix."""

    def test_conv_filter_uses_flattened_shape(self) -> None:
        """A tall flattened filter [64, 2] is scaled by sqrt(64 / 2); the trailing kernel dims do not matter."""
        torch.manual_seed(0)
        grad = torch.randn(64, 2, 1, 1)
        out = muon_update(grad.clone(), torch.zeros_like(grad), beta=0.0, nesterov=False)
        expected = zeropower_via_newtonschulz5(grad.view(64, -1), steps=5) * (64 / 2) ** 0.5
        self.assertTrue(torch.allclose(out.float(), expected.float(), atol=1e-6))

    def test_matrix_scale_unchanged(self) -> None:
        """A 2-D tall matrix keeps the scale sqrt(rows / cols)."""
        torch.manual_seed(0)
        grad = torch.randn(32, 8)
        out = muon_update(grad.clone(), torch.zeros_like(grad), beta=0.0, nesterov=False)
        expected = zeropower_via_newtonschulz5(grad, steps=5) * (32 / 8) ** 0.5
        self.assertTrue(torch.allclose(out.float(), expected.float(), atol=1e-6))


class InstalledMuonTest(unittest.TestCase):
    """The installed muon package must be the pinned commit, not the PyPI 0.1.0 release."""

    def test_package_check_passes(self) -> None:
        """check_muon_package accepts the installed (pinned) package."""
        check_muon_package()

    def test_create_optimizer_checks_package(self) -> None:
        """create_optimizer runs the package check before building the Muon optimizer."""
        cfg = SimpleNamespace(opt="muon", lr=0.01, weight_decay=0.0, warmup_epochs=1, betas=(0.9, 0.999))
        with patch.object(optimizer_mod, "check_muon_package", wraps=check_muon_package) as check:
            opt = create_optimizer(cfg, _Net())
        check.assert_called_once_with()
        self.assertIsInstance(opt, SingleDeviceMuonWithAuxAdam)

    def test_step_with_closure_on_conv_filter(self) -> None:
        """Lightning passes a closure; 4-D filters are updated in place with their own shape."""
        torch.manual_seed(0)
        conv = nn.Parameter(torch.randn(8, 4, 3, 1))
        bias = nn.Parameter(torch.zeros(8))
        opt = SingleDeviceMuonWithAuxAdam([{"params": [conv], "use_muon": True, "lr": 0.01},
                                           {"params": [bias], "use_muon": False, "lr": 0.001}])
        conv.grad = torch.randn_like(conv)
        before = conv.detach().clone()
        loss = opt.step(closure=lambda: torch.tensor(1.0))      # bias.grad is None: must not fail
        self.assertEqual(float(loss), 1.0)
        self.assertEqual(conv.shape, before.shape)
        self.assertFalse(torch.equal(conv.detach(), before))


if __name__ == "__main__":
    unittest.main()
