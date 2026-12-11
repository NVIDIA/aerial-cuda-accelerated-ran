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

"""Pin the alpha checkpoint's exact conversion to its native deployment pack."""

from __future__ import annotations

import copy
import hashlib
import json
import runpy
import shutil
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "ml/bf/m3"
TOOL = ROOT / "tools/verify_m3_deployment.py"


def _inputs() -> tuple[dict, dict[str, torch.Tensor]]:
    """Read the actual packaged tensors and deployment declaration."""
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    weights = torch.load(BUNDLE / "weights.pt", map_location="cpu", weights_only=True)
    return manifest, weights


def test_packaged_tensors_reproduce_exact_native_alpha_blob() -> None:
    """All 38 names, their order, and every converted FP16 bit must match."""
    manifest, weights = _inputs()
    deployment = manifest["deployment"]
    assert deployment["weight_pack_sha256"] == (
        "74a42f053af3d616d24239a12437ba03b81bae008442feea4e69ac613d9e46bb"
    )
    assert deployment["matched_fp16_tensors"] == len(weights) == 38
    build = runpy.run_path(str(TOOL))["build_weight_pack"]
    blob = build(weights, deployment["tensor_mapping"])
    assert len(blob) == deployment["weight_pack_bytes"] == 36932
    assert hashlib.sha256(blob).hexdigest() == deployment["weight_pack_sha256"]
    verify = runpy.run_path(str(TOOL))["verify_deployment"]
    assert verify(BUNDLE) == deployment


@pytest.mark.parametrize("corruption", ("weight", "mapping"))
def test_different_weights_or_tensor_mapping_cannot_keep_deployment_identity(
    corruption: str,
) -> None:
    """Detect model drift and same-size native name swaps at the binary boundary."""
    manifest, weights = _inputs()
    deployment = manifest["deployment"]
    mapping = copy.deepcopy(deployment["tensor_mapping"])
    if corruption == "weight":
        weights["h_conv.weight"] = weights["h_conv.weight"].clone()
        weights["h_conv.weight"][0, 0] += 1
    else:
        # Equal-sized arrays make a shape/count-only check insufficient.
        mapping["hconv_w"], mapping["le2_b"] = mapping["le2_b"], mapping["hconv_w"]
    build = runpy.run_path(str(TOOL))["build_weight_pack"]
    blob = build(weights, mapping)
    assert hashlib.sha256(blob).hexdigest() != deployment["weight_pack_sha256"]


def test_native_verifier_rejects_an_unpaired_blob(tmp_path: Path) -> None:
    """An explicit legacy or damaged deployment blob must fail verification."""
    verify = runpy.run_path(str(TOOL))["verify_deployment"]
    unrelated = tmp_path / "unpaired.bin"
    unrelated.write_bytes(b"not the alpha checkpoint")
    with pytest.raises(ValueError, match="native weight-pack checksum mismatch"):
        verify(BUNDLE, unrelated)


@pytest.mark.parametrize(
    "update_checksum", [False, True], ids=["checksum", "initializer"]
)
def test_native_verifier_rejects_a_changed_initializer(
    tmp_path: Path, update_checksum: bool
) -> None:
    """Reject changed constructor settings even in a valid custom bundle."""
    manifest, _ = _inputs()
    shutil.copyfile(BUNDLE / manifest["files"]["weights"], tmp_path / "weights.pt")
    kwargs = json.loads((BUNDLE / manifest["files"]["model_kwargs"]).read_text())
    kwargs["rzf_lambda_c"] = 0.01
    arguments = tmp_path / manifest["files"]["model_kwargs"]
    arguments.write_text(json.dumps(kwargs))
    if update_checksum:
        manifest["sha256"]["model_kwargs"] = hashlib.sha256(
            arguments.read_bytes()
        ).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    verify = runpy.run_path(str(TOOL))["verify_deployment"]
    message = (
        "native and reference rZF regularizers differ"
        if update_checksum
        else "packaged model kwargs checksum mismatch"
    )
    with pytest.raises(ValueError, match=message):
        verify(tmp_path)
