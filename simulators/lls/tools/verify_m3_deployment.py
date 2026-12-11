#!/usr/bin/env python3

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

"""Verify that packaged FP32 tensors reproduce the pinned native FP16 blob."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import torch


def build_weight_pack(
    weights: dict[str, torch.Tensor], tensor_mapping: dict[str, str]
) -> bytes:
    """Encode the native MLBFWPK1 v1 layout, preserving declared tensor order."""
    if len(tensor_mapping) != len(weights) or set(tensor_mapping.values()) != set(
        weights
    ):
        raise ValueError("deployment tensor mapping must cover every state tensor once")
    metadata = bytearray()
    payload = bytearray()
    for native_name, state_key in tensor_mapping.items():
        tensor = weights[state_key]
        if tensor.dtype != torch.float32:
            raise ValueError(f"expected FP32 checkpoint tensor: {state_key}")
        # The native loader consumes these contiguous half arrays as-is; fused
        # QKV and padded feature views are assembled after loading the pack.
        half_bytes = (
            tensor.to(dtype=torch.float16).contiguous().numpy().astype("<f2").tobytes()
        )
        name = native_name.encode("utf-8")
        metadata.extend(struct.pack("<I", len(name)))
        metadata.extend(name)
        metadata.extend(struct.pack("<QQ", len(payload), tensor.numel()))
        payload.extend(half_bytes)
    header = struct.pack(
        "<8sIIQ", b"MLBFWPK1", 1, len(tensor_mapping), 24 + len(metadata)
    )
    return header + metadata + payload


def verify_deployment(bundle_dir: Path, native_weight_pack: Path | None = None) -> dict:
    """Require the reconstructed and optional delivered blob to match the pin."""
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    deployment = manifest["deployment"]
    weight_path = bundle_dir / manifest["files"]["weights"]
    if (
        hashlib.sha256(weight_path.read_bytes()).hexdigest()
        != manifest["sha256"]["weights"]
    ):
        raise ValueError("packaged checkpoint checksum mismatch")
    weights = torch.load(weight_path, map_location="cpu", weights_only=True)
    blob = build_weight_pack(weights, deployment["tensor_mapping"])
    if (
        hashlib.sha256(blob).hexdigest() != deployment["weight_pack_sha256"]
        or len(blob) != deployment["weight_pack_bytes"]
        or len(weights) != deployment["matched_fp16_tensors"]
    ):
        raise ValueError("packaged tensors do not reproduce pinned native weight pack")
    kwargs_path = bundle_dir / manifest["files"]["model_kwargs"]
    if (
        hashlib.sha256(kwargs_path.read_bytes()).hexdigest()
        != manifest["sha256"]["model_kwargs"]
    ):
        raise ValueError("packaged model kwargs checksum mismatch")
    kwargs = json.loads(kwargs_path.read_text())
    if not (
        deployment["rzf_lambda_c"]
        == manifest["runtime"]["rzf_lambda_c"]
        == kwargs["rzf_lambda_c"]
    ):
        raise ValueError("native and reference rZF regularizers differ")
    if native_weight_pack is not None:
        if native_weight_pack.read_bytes() != blob:
            raise ValueError("native weight-pack checksum mismatch")
    return deployment


def main() -> None:
    """Check the package alone or compare an explicitly selected native blob."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "ml/bf/m3",
    )
    parser.add_argument("--native-weight-pack", type=Path)
    args = parser.parse_args()
    deployment = verify_deployment(args.bundle_dir, args.native_weight_pack)
    print(
        f"Verified {deployment['matched_fp16_tensors']} FP16 tensors; "
        f"native SHA-256 {deployment['weight_pack_sha256']}"
    )


if __name__ == "__main__":
    main()
