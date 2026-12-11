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


"""Deploy bundle: the quantised model produced by the QAT stage, input of the runtime weight export.

A bundle is a directory with

* ``hc_params_qat.pt``: ``{"P": {name: fp32 tensor}, "meta": {"cfg": clamp configuration, "fold": bool, ...}}``, the
  trained parameters of the deployed network (folded blocks, calibrated clamp bounds);
* ``fp8_state_qat.pt``: ``{"sA": {operator key: activation scale}, "adj": {operator: [C] power-of-two headroom}, ...}``;
* ``abi8_scales_init.pt``: ``{"scales": {boundary: {mode: scale}}}`` for the boundaries that are not consumer-native;
* ``deploy_meta.json``: file names (``files``), ``fp16_ops`` (operators kept in fp16), ``abi8`` (boundary modes string),
  ``p2_fold`` and an optional ``model_variant``.
"""
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import torch

from quant.clamp import ClampConfig

# calibrated upper bound of the normalisation of the skip features; the runtime's GELU polynomial is only valid up to
# 4.25, see ``load_bundle(hc_hi_clip=...)``
HC_HI_CLIP_KEY = "embed_skip_feat.direct_norm._pw.hc_hi"


@dataclass
class DeployBundle:
    """Contents of a deploy bundle on the export device.

    Attributes:
        params: Trained fp32 parameters ``{name: tensor}``.
        clamp: Clamp configuration of the parameters.
        act_scales: Activation scales ``{operator key: float}``.
        headroom: Accumulator headroom factors ``{operator: [C] tensor}``.
        boundary_scales: Calibrated boundary scales ``{boundary: {mode: scale}}``.
        fp16_ops: Operators that run in fp16 (their weights are exported unquantised).
        boundary_modes: Boundary modes string.
        p2_fold: Whether the producer of ``PS2`` folds its epilogue into one fma.
        fold: Whether the normalisations are folded into the consumers (not supported by the export).
        model_variant: Optional model variant tag written to ``hc_numerics.json``.
        files: File names the bundle was loaded from.
        extra: Further ``deploy_meta.json`` fields.
    """

    params: Dict[str, torch.Tensor]
    clamp: ClampConfig
    act_scales: Dict[str, float]
    headroom: Dict[str, torch.Tensor]
    boundary_scales: Dict[str, Any]
    fp16_ops: List[str]
    boundary_modes: str
    p2_fold: bool = True
    fold: bool = False
    model_variant: Optional[str] = None
    files: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


def _split_ops(ops: Union[str, Sequence[str], None]) -> List[str]:
    """Operator list from a comma-separated string or a sequence."""
    if not ops:
        return []
    return [s for s in ops.split(",") if s] if isinstance(ops, str) else list(ops)


def load_bundle(directory: str, device: Union[str, torch.device] = "cuda", hc_hi_clip: Optional[float] = None,
                fp16_ops: Union[str, Sequence[str], None] = None, boundary_modes: Optional[str] = None,
                p2_fold: Optional[bool] = None) -> DeployBundle:
    """Load a deploy bundle.

    Args:
        directory: Bundle directory, see the module documentation.
        device: Device of the tensors. The weight scales must be computed on the GPU the reference was produced on:
            on the CPU they can differ by one ulp.
        hc_hi_clip: Optional upper clip of the calibrated bound ``embed_skip_feat.direct_norm._pw.hc_hi`` (``None``:
            the bundle as it is). The runtime's GELU polynomial is valid up to 4.25.
        fp16_ops: Overrides ``fp16_ops`` of ``deploy_meta.json``.
        boundary_modes: Overrides ``abi8`` of ``deploy_meta.json``.
        p2_fold: Overrides ``p2_fold`` of ``deploy_meta.json``.

    Returns:
        The loaded bundle.
    """
    with open(os.path.join(directory, "deploy_meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    files = meta["files"]
    saved = torch.load(os.path.join(directory, files["P_file"]), map_location="cpu", weights_only=True)
    params = {k: v.to(device) for k, v in saved["P"].items()}
    if hc_hi_clip is not None:
        params[HC_HI_CLIP_KEY] = params[HC_HI_CLIP_KEY].clamp(max=float(hc_hi_clip))
    state = torch.load(os.path.join(directory, files["state"]), map_location="cpu", weights_only=True)
    scales_file = files.get("abi8_scales")
    scales = torch.load(os.path.join(directory, scales_file), map_location="cpu", weights_only=True)["scales"] \
        if scales_file else {}
    known = {"files", "fp16_ops", "abi8", "p2_fold", "model_variant"}
    return DeployBundle(
        params=params,
        clamp=ClampConfig.from_meta(saved["meta"].get("cfg")),
        act_scales=dict(state["sA"]),
        headroom={k: v.to(device) for k, v in state["adj"].items()},
        boundary_scales=scales,
        fp16_ops=_split_ops(fp16_ops if fp16_ops is not None else meta.get("fp16_ops")),
        boundary_modes=boundary_modes or meta["abi8"],
        p2_fold=bool(meta.get("p2_fold", 1)) if p2_fold is None else bool(p2_fold),
        fold=bool(saved["meta"].get("fold", False)),
        model_variant=meta.get("model_variant"),
        files=dict(files),
        extra={k: v for k, v in meta.items() if k not in known})


def write_bundle(directory: str, params: Mapping[str, torch.Tensor], clamp: ClampConfig,
                 act_scales: Mapping[str, float], headroom: Mapping[str, torch.Tensor],
                 boundary_scales: Mapping[str, Mapping[str, Any]], fp16_ops: Sequence[str], boundary_modes: str,
                 p2_fold: bool = True, model_variant: Optional[str] = None) -> Dict[str, str]:
    """Write a deploy bundle (the inverse of ``load_bundle``).

    Args:
        directory: Output directory (created).
        params: Fp32 parameters ``{name: tensor}`` of the deployed network (e.g. ``CalibrationResult.params``).
        clamp: Clamp configuration of ``params``.
        act_scales: Activation scales ``{operator key: float}``.
        headroom: Accumulator headroom ``{operator: [C]}``.
        boundary_scales: Calibrated boundary scales ``{boundary: {mode: scale}}``.
        fp16_ops: Operators that stay unquantised.
        boundary_modes: Boundary modes string.
        p2_fold: Whether the producer of ``PS2`` folds its epilogue into one fma.
        model_variant: Optional model variant tag.

    Returns:
        The file names written (the ``files`` entry of ``deploy_meta.json``).
    """
    os.makedirs(directory, exist_ok=True)
    files = {"P_file": "hc_params_qat.pt", "state": "fp8_state_qat.pt", "abi8_scales": "abi8_scales_init.pt"}
    cpu = lambda t: t.detach().cpu()  # noqa: E731
    torch.save({"P": {k: cpu(v) for k, v in params.items()}, "meta": {"cfg": clamp.to_dict(), "fold": False}},
               os.path.join(directory, files["P_file"]))
    torch.save({"sA": {k: float(v) for k, v in act_scales.items()}, "adj": {k: cpu(v) for k, v in headroom.items()}},
               os.path.join(directory, files["state"]))
    torch.save({"scales": {n: {m: (cpu(s) if torch.is_tensor(s) else s) for m, s in d.items()}
                           for n, d in boundary_scales.items()}},
               os.path.join(directory, files["abi8_scales"]))
    meta = {"files": files, "fp16_ops": ",".join(fp16_ops), "abi8": boundary_modes, "p2_fold": int(p2_fold),
            "model_variant": model_variant}
    with open(os.path.join(directory, "deploy_meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=1)
    return files
