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

"""Entry point of the vendored ai-ran attention-masked mx2c FP8 QAT spec.

The sibling modules are the ai-ran executable PyTorch specification of the
deployed CUDA chain (see ``PROVENANCE.json``), with stages and attention
masking defined directly. Their numerics configuration lives
in module globals (``ref12_hc.HC``, ``ref12_hc_fp8.ST``, ``ref12_abi8.CFG``,
``ref12_hc_fp8.MASK``).  :func:`build` captures one configuration in a
:class:`QatModel`; :func:`run` installs it, together with the per-call key
mask, under a process-wide lock and restores the previous globals afterwards,
so handles and calls never observe each other's state.

The spec is CUDA-only (``torch.float8_e4m3fn`` casts and ``.cuda()`` calls).
"""

from __future__ import annotations

import copy
import threading
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from . import abi8_lib, ref12_abi8, ref12_hc, ref12_hc_fp8

SPLIT = "mx2c"
N_CHANNELS = 8
FREQUENCY_ALIGNMENT = 64

_LOCK = threading.RLock()
_DEFAULT_ST = copy.deepcopy(ref12_hc_fp8.ST)
_DEFAULT_HC = copy.deepcopy(ref12_hc.HC)


@dataclass(frozen=True, slots=True, eq=False)
class QatModel:
    """One configured spec instance on one CUDA device."""

    device: torch.device
    params: dict[str, torch.Tensor]
    state: types.SimpleNamespace
    hc: types.SimpleNamespace
    abi8_cfg: dict[str, Any]


def _cuda_device(device: torch.device | str | int) -> torch.device:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"the QAT spec runs on CUDA only, got device {device}")
    if not torch.cuda.is_available():
        raise RuntimeError("the QAT spec needs a CUDA device; none is available")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _swap(
    st: types.SimpleNamespace,
    hc: types.SimpleNamespace,
    cfg: dict[str, Any],
    mask: tuple[torch.Tensor, torch.Tensor, int] | None,
) -> tuple[
    types.SimpleNamespace,
    types.SimpleNamespace,
    dict[str, Any],
    tuple[torch.Tensor, torch.Tensor, int] | None,
]:
    previous = (ref12_hc_fp8.ST, ref12_hc.HC, ref12_abi8.CFG, ref12_hc_fp8.MASK)
    ref12_hc_fp8.ST, ref12_hc.HC, ref12_abi8.CFG, ref12_hc_fp8.MASK = st, hc, cfg, mask
    return previous


def build(
    P: Mapping[str, torch.Tensor],
    fp8_state: Mapping[str, Mapping[str, Any]],
    abi8_scales: Mapping[str, Mapping[str, Any]],
    *,
    abi8: str,
    fp16_ops: Sequence[str],
    p2_fold: int | bool,
    hc_config: Mapping[str, Any],
    device: torch.device | str | int = "cuda",
) -> QatModel:
    """Configure the spec exactly as ai-ran's ``enhb_sweep --mode spec`` does.

    ``P`` is the (clipped) HC parameter dict, ``fp8_state`` holds ``sA``
    (Q-op activation scales, Python floats) and ``adj`` (weight-scale
    headroom tensors), ``abi8_scales`` maps each boundary to its ``pt`` float
    and ``pc``/``pc2`` tensors, and ``hc_config`` is the HC clamp-family
    configuration recorded with ``P``.
    """

    device = _cuda_device(device)
    with _LOCK, torch.cuda.device(device):
        previous = _swap(
            copy.deepcopy(_DEFAULT_ST), copy.deepcopy(_DEFAULT_HC), {}, None
        )
        try:
            ref12_hc.configure("v0")
            ref12_hc.configure(None, **copy.deepcopy(dict(hc_config)))
            params = {name: tensor.to(device) for name, tensor in P.items()}
            sA = {name: float(value) for name, value in fp8_state["sA"].items()}
            adj = {name: tensor.to(device) for name, tensor in fp8_state["adj"].items()}
            quantized = ref12_hc_fp8.setup(
                params, (sA, adj, {}), fp16_ops=list(fp16_ops)
            )
            cfg = abi8_lib.make_cfg(
                abi8, abi8_scales, params, ref12_hc_fp8.ST.sA, p2_fold=bool(p2_fold)
            )
            return QatModel(
                device=device,
                params=quantized,
                state=ref12_hc_fp8.ST,
                hc=ref12_hc.HC,
                abi8_cfg=cfg,
            )
        finally:
            _swap(*previous)


def _key_bounds(
    bound: torch.Tensor, batch: int, device: torch.device, what: str
) -> torch.Tensor:
    bound = torch.as_tensor(bound, device=device)
    if bound.dtype.is_floating_point or bound.dtype == torch.bool:
        raise TypeError(f"{what} must be an integer tensor, got {bound.dtype}")
    if bound.shape != (batch,):
        raise ValueError(f"{what} must have shape [{batch}], got {tuple(bound.shape)}")
    return bound.long()


def run(
    model: QatModel, x: torch.Tensor, vlo: torch.Tensor, vhi: torch.Tensor
) -> torch.Tensor:
    """Run the chain on ``x`` (FP16 ``[B, 8, H]`` on the model's device).

    ``vlo``/``vhi`` (integer ``[B]``) are the inclusive first/last valid key
    rows of each sample in the ``H``-row frame of ``x``; ``vhi < vlo`` is an
    empty mask (every attention key masked, zero attention output).  Returns
    FP16 ``[B, 8, H]``.
    """

    if x.dtype != torch.float16:
        raise TypeError(f"input must be float16, got {x.dtype}")
    if x.device != model.device:
        raise ValueError(f"input is on {x.device}, model on {model.device}")
    if x.dim() != 3 or x.shape[1] != N_CHANNELS:
        raise ValueError(f"input must be [B, {N_CHANNELS}, H], got {tuple(x.shape)}")
    batch, _, rows = x.shape
    if batch == 0 or rows == 0 or rows % FREQUENCY_ALIGNMENT:
        raise ValueError(
            f"input rows must be a positive multiple of {FREQUENCY_ALIGNMENT}, got {rows}"
        )
    lo = _key_bounds(vlo, batch, model.device, "vlo")
    hi = _key_bounds(vhi, batch, model.device, "vhi")
    empty = hi < lo
    lo = torch.where(empty, torch.full_like(lo, rows), lo)
    hi = torch.where(empty, torch.full_like(hi, -1), hi)
    with (
        _LOCK,
        torch.cuda.device(model.device),
        torch.no_grad(),
        torch.autocast("cuda", enabled=False),
    ):
        previous = _swap(model.state, model.hc, model.abi8_cfg, (lo, hi, rows))
        try:
            y = ref12_abi8.run_chain(x.float(), model.params)["Y"]
        finally:
            _swap(*previous)
    return y.half()


__all__ = ["FREQUENCY_ALIGNMENT", "N_CHANNELS", "QatModel", "SPLIT", "build", "run"]
