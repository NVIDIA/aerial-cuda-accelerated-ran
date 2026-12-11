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

"""Evaluate a deploy bundle with the interface of ``ChestEstimator`` (used by ``eval_prb.py --bundle``)."""
from typing import Optional

import torch
from torch import nn

from models.chest_net import ChestEstimator
from quant.bundle import load_bundle
from quant.chain import QuantizedChain


class BundleEstimator(nn.Module):
    """The fake-quantised network of a deploy bundle behind the raw (complex) input / output of ``ChestEstimator``.

    Args:
        bundle_dir: Deploy bundle directory.
        shell: A ``ChestEstimator`` of the matching configuration, used only for the input normalisation and the output
            assembly (its weights are not used).
        device: Device of the bundle parameters.
    """

    def __init__(self, bundle_dir: str, shell: ChestEstimator, device: str = "cuda") -> None:
        super().__init__()
        self.shell = shell.to(device).eval()
        self.chain = QuantizedChain.from_bundle(load_bundle(bundle_dir, device=device))

    @torch.no_grad()
    def forward(self, input_tensor: torch.Tensor, snr_db: Optional[torch.Tensor] = None, raw_input: bool = False,
                pilot_sc_parity: Optional[torch.Tensor] = None, reliability_mask: Optional[torch.Tensor] = None,
                allocation_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Same contract as ``ChestEstimator.forward`` in evaluation mode (run outside autocast)."""
        x = self.shell._preprocess_input(input_tensor) if raw_input else input_tensor
        out = self.chain.forward_core(x, reliability_mask, allocation_mask)
        return self.shell._postprocess_output(out, pilot_sc_parity=pilot_sc_parity) if raw_input else out
