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


"""Writers of the runtime weight set: ``params.bin`` / ``params.idx`` / ``params.json`` and ``hc_numerics.json``."""
import json
import os
from typing import Any, Dict, List, Mapping, Optional

import torch

from quant.bundle import DeployBundle
from quant.clamp import POLY_FORMULA, SMOOTH_FORMULA, site_table

_DTYPE_NAME = {torch.uint8: "u8", torch.int32: "i32", torch.float32: "f32"}


def write_params(params: Mapping[str, torch.Tensor], prefix: str) -> Dict[str, Dict[str, Any]]:
    """Write ``<prefix>.bin``, ``<prefix>.idx`` and ``<prefix>.json``.

    ``.bin`` is the concatenation of the tensors in dictionary order, little endian, row-major, every tensor starting at
    a 4-byte aligned offset (zero padding in between). Storage types: ``u8`` (uint8), ``i32`` (int32) and ``f32``
    (fp32). ``.idx`` has one text line per tensor, ``<name> <dtype> <offset> <ndim> <dim0> <dim1> ...``; ``.json``
    has the same information as ``{name: {"offset", "shape", "dtype"}}``.

    Args:
        params: Tensors of dtype uint8, int32 (int64 is converted) or float32.
        prefix: Output path without extension.

    Returns:
        The index ``{name: {"offset", "shape", "dtype"}}``.
    """
    index: Dict[str, Dict[str, Any]] = {}
    offset = 0
    with open(prefix + ".bin", "wb") as handle:
        for name, tensor in params.items():
            array = tensor.detach().cpu().contiguous()
            if array.dtype == torch.int64:
                array = array.to(torch.int32)
            if array.dtype not in _DTYPE_NAME:
                raise TypeError(f"{name}: unsupported storage type {array.dtype}")
            if offset % 4:
                handle.write(b"\0" * (4 - offset % 4))
                offset += 4 - offset % 4
            data = array.numpy().tobytes()
            index[name] = {"offset": offset, "shape": list(array.shape), "dtype": _DTYPE_NAME[array.dtype]}
            handle.write(data)
            offset += len(data)
    with open(prefix + ".json", "w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=1)
    with open(prefix + ".idx", "w", encoding="utf-8") as handle:
        for name, entry in index.items():
            dims = " ".join(map(str, entry["shape"]))
            handle.write(f"{name} {entry['dtype']} {entry['offset']} {len(entry['shape'])} {dims}\n")
    return index


def hc_numerics(bundle: DeployBundle, params: Optional[Mapping[str, torch.Tensor]] = None) -> Dict[str, Any]:
    """Content of ``hc_numerics.json``: the clamp configuration and the per-site table (the runtime reads ``mode``).

    Args:
        bundle: Deploy bundle.
        params: Parameters the site table is derived from (default: the bundle's trained parameters).

    Returns:
        JSON-serialisable dictionary.
    """
    fp16_ops: List[str] = list(bundle.fp16_ops)
    out: Dict[str, Any] = dict(
        cfg=bundle.clamp.to_dict(), fold=bundle.fold, fp16_ops=fp16_ops,
        sites=site_table(params if params is not None else bundle.params, bundle.clamp),
        poly_formula=POLY_FORMULA, smooth_formula=SMOOTH_FORMULA,
        P_file=bundle.files.get("P_file"), state=bundle.files.get("state"))
    if bundle.model_variant:
        out["model_variant"] = bundle.model_variant
    return out


def write_hc_numerics(bundle: DeployBundle, path: str) -> None:
    """Write ``hc_numerics.json``."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(hc_numerics(bundle), handle, indent=1)


def export_runtime_weights(bundle: DeployBundle, out_dir: str) -> Dict[str, str]:
    """Write the complete runtime weight set of a bundle into ``out_dir``.

    Args:
        bundle: Deploy bundle on the export device.
        out_dir: Output directory (created if needed); receives ``params.bin``, ``params.idx``, ``params.json`` and
            ``hc_numerics.json``.

    Returns:
        ``{file name: path}`` of the written files.
    """
    from quant.params import runtime_params
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, "params")
    write_params(runtime_params(bundle), prefix)
    write_hc_numerics(bundle, os.path.join(out_dir, "hc_numerics.json"))
    names = ("params.bin", "params.idx", "params.json", "hc_numerics.json")
    return {name: os.path.join(out_dir, name) for name in names}
