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

"""Entry point of the vendored ai-ran MXKN engine of the mx2c CUDA chain.

MXKN replays every launch of the deployed CUDA chain (G1, K2, G2, K78, G4)
with the kernels' operation order and rounding points: tensor-core MMAs
through a fitted accumulation model, elementwise fp32/fp16 arithmetic with
exact roundings, and the MUFU / fast-math libdevice functions evaluated by
the GPU itself through ``libmxkn_prims.so``. The F10 wrapper (window RMS
reduction tree, FP16 scaling, crop and Catmull-Rom x2) comes from
``mxkn_infer``.

``libmxkn_prims.so`` is compiled from the vendored ``mxkn_prims.cu`` with
the kernels' nvcc flags for the current GPU on first use and cached under
``$XDG_CACHE_HOME/aerial_lls/mxkn`` (default ``~/.cache``).  The MMA model was fitted
on compute capability 12.0, so the output is expected to match the CUDA chain
bit for bit only on compute capability 12.x; elsewhere MXKN still runs the
kernels' arithmetic but that equality is not claimed.

The parameter conversion (``enhb_mxkn.cuda_params``) writes the spec's
numerics globals; :func:`convert` runs it under the spec lock of the parent
package and restores them, so it never disturbs the PyTorch QAT backend.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .. import _DEFAULT_HC, _DEFAULT_ST, _LOCK, _cuda_device, _swap
from . import enhb_mxkn, mxkn_g4b, mxkn_infer, mxkn_lib
from .mxkn_lib import _RUN_LOCK

PRIMS_SOURCE = Path(__file__).with_name("mxkn_prims.cu")
NVCC_FLAGS = ("-O3", "--use_fast_math", "-shared", "-Xcompiler", "-fPIC")
BIT_EXACT_MAJOR = 12

_PRIMS_LOCK = threading.Lock()


class MxknUnavailable(RuntimeError):
    """MXKN cannot run in this environment (nvcc missing, build or load failed)."""


@dataclass(frozen=True, slots=True, eq=False)
class MxknModel:
    """One converted CUDA parameter set and its chain runner on one device."""

    device: torch.device
    arch: str
    prims: Path
    bit_exact_expected: bool
    run: Callable[..., torch.Tensor]


def find_nvcc() -> str | None:
    """nvcc on ``PATH``, under ``CUDA_HOME``/``CUDA_PATH``, or ``/usr/local/cuda``."""

    roots = (
        os.environ.get("CUDA_HOME"),
        os.environ.get("CUDA_PATH"),
        "/usr/local/cuda",
    )
    candidates = [shutil.which("nvcc")]
    candidates += [os.path.join(root, "bin", "nvcc") for root in roots if root]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def gpu_arch(device: torch.device | str | int) -> str:
    """nvcc target of ``device``: ``<major><minor>``, ``a``-suffixed on 12.x."""

    major, minor = torch.cuda.get_device_capability(device)
    return f"{major}{minor}" + ("a" if major == BIT_EXACT_MAJOR else "")


def _cache_dir() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(root) / "aerial_lls" / "mxkn"


def build_prims(device: torch.device | str | int) -> Path:
    """Compile (or reuse the cached) ``libmxkn_prims.so`` for ``device``."""

    nvcc = find_nvcc()
    if nvcc is None:
        raise MxknUnavailable(
            "nvcc not found (PATH, CUDA_HOME, CUDA_PATH, /usr/local/cuda)"
        )
    arch = gpu_arch(device)
    version = subprocess.run(
        [nvcc, "--version"], capture_output=True, text=True, check=False
    ).stdout
    command = [nvcc, *NVCC_FLAGS, "-gencode", f"arch=compute_{arch},code=sm_{arch}"]
    digest = hashlib.sha256(PRIMS_SOURCE.read_bytes())
    digest.update("\0".join([*command[1:], version]).encode())
    target = _cache_dir() / f"libmxkn_prims_sm{arch}_{digest.hexdigest()[:16]}.so"
    if target.is_file():
        return target
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target.parent / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.is_file():
                return target
            with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
                output = Path(scratch) / target.name
                result = subprocess.run(
                    [*command, str(PRIMS_SOURCE), "-o", str(output)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode:
                    tail = " | ".join(result.stderr.strip().splitlines()[-3:])
                    raise MxknUnavailable(f"nvcc failed for sm_{arch}: {tail}")
                os.replace(output, target)
    except OSError as error:
        raise MxknUnavailable(f"cannot build {target.name}: {error}") from error
    return target


def _load_prims(path: Path, device: torch.device) -> None:
    with _PRIMS_LOCK:
        if mxkn_lib.PRIMS_PATH is not None:
            if mxkn_lib.PRIMS_PATH != str(path):
                raise MxknUnavailable(
                    f"MXKN prims already loaded from {mxkn_lib.PRIMS_PATH}; "
                    "one GPU architecture per process"
                )
            return
        mxkn_lib.PRIMS_PATH = str(path)
        try:
            with torch.cuda.device(device):
                one = mxkn_lib.prim("ex2_approx_ftz", torch.zeros(1, device=device))
        except (OSError, RuntimeError) as error:
            mxkn_lib.PRIMS_PATH = None
            mxkn_lib._PRIMS = None
            raise MxknUnavailable(f"cannot run {path.name}: {error}") from error
        if float(one) != 1.0:
            mxkn_lib.PRIMS_PATH = None
            mxkn_lib._PRIMS = None
            raise MxknUnavailable(
                f"{path.name}: ex2.approx(0) = {float(one)}, expected 1"
            )


def convert(
    P: Mapping[str, torch.Tensor],
    fp8_state: Mapping[str, Mapping[str, Any]],
    abi8_scales: Mapping[str, Mapping[str, Any]],
    *,
    abi8: str,
    fp16_ops: Sequence[str],
    p2_fold: int | bool,
    hc_config: Mapping[str, Any],
    device: torch.device | str | int = "cuda",
) -> dict[str, torch.Tensor]:
    """QAT bundle tensors -> the ordered CUDA parameter set cuPHY loads (``params.bin``).

    Takes the same inputs as the parent package's ``build`` and needs CUDA
    (the weight quantization runs on the GPU) but not ``libmxkn_prims.so``.
    """

    device = _cuda_device(device)
    with _LOCK, torch.cuda.device(device):
        previous = _swap(
            copy.deepcopy(_DEFAULT_ST), copy.deepcopy(_DEFAULT_HC), {}, None
        )
        try:
            params = {name: tensor.to(device) for name, tensor in P.items()}
            sA = {name: float(value) for name, value in fp8_state["sA"].items()}
            adj = {name: tensor.to(device) for name, tensor in fp8_state["adj"].items()}
            return enhb_mxkn.cuda_params(
                params,
                (sA, adj, {}),
                list(fp16_ops),
                abi8,
                copy.deepcopy(dict(abi8_scales)),
                bool(p2_fold),
                cfg=copy.deepcopy(dict(hc_config)),
            )
        finally:
            _swap(*previous)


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
) -> MxknModel:
    """Build the prims for ``device``, convert the bundle and return the chain runner.

    Raises :class:`MxknUnavailable` when nvcc is missing or the prims cannot
    be built, loaded or run on ``device``.
    """

    device = _cuda_device(device)
    clamp = mxkn_g4b.site_modes(hc_config)
    prims = build_prims(device)
    _load_prims(prims, device)
    params = convert(
        P,
        fp8_state,
        abi8_scales,
        abi8=abi8,
        fp16_ops=fp16_ops,
        p2_fold=p2_fold,
        hc_config=hc_config,
        device=device,
    )
    with torch.cuda.device(device):
        runner = enhb_mxkn.make_run(params, clamp)
    return MxknModel(
        device=device,
        arch=gpu_arch(device),
        prims=prims,
        bit_exact_expected=torch.cuda.get_device_capability(device)[0]
        == BIT_EXACT_MAJOR,
        run=runner,
    )


def estimate(
    model: MxknModel,
    pilots: torch.Tensor,
    rows: int,
    odd: torch.Tensor,
    *,
    padding: str = "replicate",
    cdm: torch.Tensor | None = None,
) -> torch.Tensor:
    """F10 wrapper + MXKN chain for ``S`` independent samples.

    ``pilots`` is complex ``[S, nsc, 4]`` (the LS pilots of one layer and DMRS
    symbol per sample), ``rows`` the plan's frequency extent and ``odd``
    (integer ``[S]``) the port parity ``(port >> 1) & 1``.  Returns complex64
    ``[S, 4, 2 nsc]`` on the model's device. ``cdm`` selects edge-pair padding
    per sample when ``padding`` is ``type_aware``.
    """

    with _RUN_LOCK, torch.cuda.device(model.device), torch.inference_mode():
        z = pilots.to(model.device, torch.complex64)
        x0, nf, start, vlo, vhi = mxkn_infer.wrapper_in(
            z, int(rows), padding=padding, cdm=cdm
        )
        y = model.run(x0, vlo, vhi, int(rows)).to(model.device)
        odd = torch.as_tensor(odd, device=model.device).long()
        return mxkn_infer.wrapper_out(y, nf, z.shape[1], start, odd)


__all__ = [
    "BIT_EXACT_MAJOR",
    "MxknModel",
    "MxknUnavailable",
    "build",
    "build_prims",
    "convert",
    "estimate",
    "find_nvcc",
    "gpu_arch",
]
