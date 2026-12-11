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


"""Assemble the runtime weight tensors from a deploy bundle."""
from typing import Dict

import torch

from quant import boundary, fp8
from quant.bundle import DeployBundle
from quant.clamp import smooth_tensors


def runtime_params(bundle: DeployBundle) -> Dict[str, torch.Tensor]:
    """Build the ordered ``{name: tensor}`` set of the runtime weight file.

    The set contains, in this order: the trained parameters (the weights of the FP8 operators replaced by their codes,
    except the operators in ``fp16_ops`` which keep their fp32 weight), the constants of the smooth clamp sites, for
    every FP8 operator ``<op>.weight_q`` (uint8 codes), ``<op>.weight_scale`` and ``<op>.act_scale``, and the
    boundary tensors ``<boundary>.abi_*``.

    Args:
        bundle: Deploy bundle, loaded on the device the weight scales are computed on.

    Returns:
        fp32 / int32 / uint8 tensors, see ``quant.writer.write_params`` for the storage types.
    """
    if bundle.fold:
        raise NotImplementedError("bundles with folded normalisations are not supported")
    params = bundle.params
    quantised_weights = {name + ".weight" for name in fp8.QNAMES}
    fp16_weights = {name + ".weight" for name in bundle.fp16_ops}
    out: Dict[str, torch.Tensor] = {}
    for key, value in params.items():
        if key not in quantised_weights or key in fp16_weights:
            out[key] = value
    out.update(smooth_tensors(params, bundle.clamp))
    for name in fp8.QNAMES:
        codes, scale = fp8.quantize_weight(params[name + ".weight"].float(), fp8.OP_KIND[name],
                                           bundle.headroom.get(name))
        out[name + ".weight_q"] = codes
        out[name + ".weight_scale"] = scale.float()
        out[name + ".act_scale"] = torch.tensor(float(bundle.act_scales[fp8.act_key(name)]), dtype=torch.float32)
    specs = boundary.make_boundary_specs(bundle.boundary_modes, bundle.boundary_scales, params, bundle.act_scales,
                                         bundle.clamp, bundle.p2_fold)
    out.update(boundary.boundary_params(specs))
    return {key: _storage_type(value) for key, value in out.items()}


def _storage_type(tensor: torch.Tensor) -> torch.Tensor:
    """Cast to a storage type of the weight file: uint8 stays, integers become int32, everything else fp32."""
    tensor = tensor.detach().contiguous()
    if tensor.dtype == torch.uint8:
        return tensor
    if tensor.dtype in (torch.int64, torch.int32):
        return tensor.to(torch.int32)
    return tensor.to(torch.float32)
