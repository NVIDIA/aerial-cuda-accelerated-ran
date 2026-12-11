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


"""Fold a trained network into the flat parameter dictionary of the deployed network.

The deployed network has one block-dense convolution where the trained one has several parallel branches
(``RepBlockDense``). ``folded_parameters`` sums the branches into the single equivalent convolution and returns every
parameter and buffer of the network as ``{name: fp32 tensor}`` under the names of the deployed network
(``<block>.dense.weight`` instead of ``<block>.dense.branches.<i>.weight``). This dictionary is the input of the
calibration and quantisation-aware training stages (docs/QAT.md). ``unfold_parameters`` is the inverse: it puts such a
dictionary back into the parameters of the trained (unfolded) network, so that the parameters of a deploy bundle can be
the starting point of a training run.
"""
from typing import Dict

import torch
from torch import nn

from models.layers import RepBlockDense


@torch.no_grad()
def folded_parameters(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Parameters and buffers of ``model`` with every ``RepBlockDense`` folded into one convolution.

    The model is not modified.

    Args:
        model: a trained ``ChestEstimator`` (weights loaded).

    Returns:
        Ordered dictionary ``{name: fp32 cpu tensor}``: all parameters, then all buffers (including non-persistent
        ones such as the attention relative-position indices, which keep their integer dtype), with the branch
        weights of each re-parameterised convolution replaced, at their position, by ``<name>.weight`` /
        ``<name>.bias`` of the folded convolution.
    """
    folded: Dict[str, nn.Module] = {
        name: module.fold() for name, module in model.named_modules() if isinstance(module, RepBlockDense)}
    out: Dict[str, torch.Tensor] = {}
    emitted = set()
    for key, value in list(model.named_parameters()) + list(model.named_buffers()):
        owner = next((name for name in folded if key.startswith(name + ".branches.")), None)
        if owner is not None:
            if owner not in emitted:          # the folded convolution takes the place of its branches
                emitted.add(owner)
                out[owner + ".weight"] = folded[owner].weight.detach().float().cpu()
                out[owner + ".bias"] = folded[owner].bias.detach().float().cpu()
            continue
        out[key] = value.detach().cpu() if not value.is_floating_point() else value.detach().float().cpu()
    return out


@torch.no_grad()
def unfold_parameters(model: nn.Module, folded: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """State dict of ``model`` that holds the folded parameters ``folded`` (the inverse of ``folded_parameters``).

    The folded convolution of each ``RepBlockDense`` goes into its largest branch and the other branches are zero, which
    is the initial state of a ``RepBlockDense``; the function of the network is the one of the folded network.
    Entries of ``folded`` that the network has no parameter for (for example the clamp bounds of the quantised
    network) are ignored.

    Args:
        model: a ``ChestEstimator`` of the architecture that ``folded`` was made from.
        folded: ``{name: tensor}`` as returned by ``folded_parameters`` (or read from a deploy bundle).

    Returns:
        ``{name: tensor}`` for every key of ``model.state_dict()`` that ``folded`` can fill, in the dtype of the model.
        A key that ``folded`` has no value for is left out (a strict load then reports it).
    """
    owners = [name for name, module in model.named_modules() if isinstance(module, RepBlockDense)]
    out: Dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        owner = next((name for name in owners if key.startswith(name + ".branches.")), None)
        if owner is None:
            source = folded.get(key)
        else:
            branch, _, leaf = key[len(owner) + len(".branches."):].partition(".")
            source = folded.get(f"{owner}.{leaf}")
            if source is not None and branch != "0":
                source = torch.zeros_like(value)       # a smaller branch has its own kernel size
        if source is not None:
            out[key] = source.detach().to(device="cpu", dtype=value.dtype)
    return out
