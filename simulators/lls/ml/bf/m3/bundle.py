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

"""Load inference-only BFW bundles without the training repository."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_BUNDLE = "m3"
BUNDLE_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ModelBundle:
    path: Path
    manifest: dict

    def file(self, name: str) -> Path:
        path = (self.path / self.manifest["files"][name]).resolve()
        if not path.is_relative_to(self.path):
            raise ValueError("bundle file escapes the bundle directory")
        return path


def read_bundle(name_or_path: str | Path | None = None) -> ModelBundle:
    candidate = (
        Path(name_or_path).expanduser()
        if name_or_path not in (None, DEFAULT_BUNDLE)
        else BUNDLE_ROOT
    )
    path = candidate.resolve()
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported ML-BFW bundle schema")
    if manifest.get("precision") != "float32" or manifest.get("n_stages") != 2:
        raise ValueError(
            "ML-BFW requires the FP32 two-stage m3_alpha reference contract"
        )
    bundle = ModelBundle(path, manifest)
    for name in ("weights", "model_kwargs"):
        expected = manifest["sha256"][name]
        if hashlib.sha256(bundle.file(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"ML-BFW bundle checksum mismatch: {name}")
    for name, expected in manifest["source_sha256"].items():
        if Path(name).name != name:
            raise ValueError("invalid source filename")
        if hashlib.sha256((BUNDLE_ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"ML-BFW source checksum mismatch: {name}")
    return bundle


def build_network(bundle: ModelBundle, device: str | torch.device) -> torch.nn.Module:
    from . import model as model_module
    from . import solver

    kwargs = json.loads(bundle.file("model_kwargs").read_text())
    # Construction and loading happen on CPU, once for each prepared owner.
    # Each estimator owns its network; no mutable model is shared across callers.
    with torch.random.fork_rng(devices=[]):
        network, _ = model_module.build_model("m1", kwargs, "cpu")
    state = torch.load(bundle.file("weights"), map_location="cpu", weights_only=True)
    network.load_state_dict(state, strict=True)
    network.configure_tanh_gelu()
    network.rzf_lambda_c = kwargs["rzf_lambda_c"]
    network.physics = solver.WMMSEPhysicsLayerSpd(n_ant=64, d_max=4)
    return network.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
