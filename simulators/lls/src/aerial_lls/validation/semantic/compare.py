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

"""Deterministic first-divergence comparison for manifests and live traces."""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch

from .model import CapturedTensor, SemanticManifest, SemanticTrace, TensorDescriptor


@dataclass(frozen=True, slots=True)
class Divergence:
    trace_point: str | None
    category: str
    detail: str
    max_abs_error: float | None = None


@dataclass(frozen=True, slots=True)
class TraceComparison:
    equal: bool
    compared_points: int
    first_divergence: Divergence | None


def _configuration_json(manifest: SemanticManifest) -> str:
    return json.dumps(
        dict(manifest.configuration), sort_keys=True, separators=(",", ":")
    )


def _compare_descriptor(
    reference: TensorDescriptor, candidate: TensorDescriptor
) -> Divergence | None:
    identity = reference.point.identity.value
    if candidate.point.identity.value != identity:
        return Divergence(
            identity, "identity", f"candidate point is {candidate.point.identity.value}"
        )
    if candidate.point.axes != reference.point.axes:
        return Divergence(
            identity, "axes", f"{reference.point.axes} != {candidate.point.axes}"
        )
    if candidate.shape != reference.shape:
        return Divergence(identity, "shape", f"{reference.shape} != {candidate.shape}")
    if candidate.dtype != reference.dtype:
        return Divergence(identity, "dtype", f"{reference.dtype} != {candidate.dtype}")
    if (
        reference.point.policy.require_same_device
        and candidate.device != reference.device
    ):
        return Divergence(
            identity, "device", f"{reference.device} != {candidate.device}"
        )
    if candidate.point.policy != reference.point.policy:
        return Divergence(identity, "comparison_policy", "comparison policies differ")
    return None


def compare_manifests(
    reference: SemanticManifest, candidate: SemanticManifest
) -> TraceComparison:
    if reference.case_identity != candidate.case_identity:
        return TraceComparison(
            False,
            0,
            Divergence(
                None,
                "case_identity",
                f"{reference.case_identity} != {candidate.case_identity}",
            ),
        )
    if _configuration_json(reference) != _configuration_json(candidate):
        return TraceComparison(
            False,
            0,
            Divergence(None, "configuration", "resolved configurations differ"),
        )
    for index, reference_tensor in enumerate(reference.tensors):
        if index >= len(candidate.tensors):
            return TraceComparison(
                False,
                index,
                Divergence(
                    reference_tensor.point.identity.value,
                    "missing",
                    "candidate trace ended",
                ),
            )
        candidate_tensor = candidate.tensors[index]
        divergence = _compare_descriptor(reference_tensor, candidate_tensor)
        if divergence is not None:
            return TraceComparison(False, index, divergence)
        if reference_tensor.content_sha256 != candidate_tensor.content_sha256:
            return TraceComparison(
                False,
                index,
                Divergence(
                    reference_tensor.point.identity.value,
                    "content_hash",
                    "tensor content hashes differ",
                ),
            )
    if len(candidate.tensors) != len(reference.tensors):
        extra = candidate.tensors[len(reference.tensors)].point.identity.value
        return TraceComparison(
            False,
            len(reference.tensors),
            Divergence(extra, "extra", "candidate has extra trace point"),
        )
    return TraceComparison(True, len(reference.tensors), None)


def _max_abs_error(reference: torch.Tensor, candidate: torch.Tensor) -> float | None:
    if reference.numel() == 0:
        return 0.0
    try:
        difference = torch.abs(
            reference.to(torch.complex128) - candidate.to(torch.complex128)
        )
        return float(torch.max(difference).item())
    except (RuntimeError, TypeError):
        return None


def _compare_values(
    reference: CapturedTensor, candidate: CapturedTensor
) -> Divergence | None:
    policy = reference.descriptor.point.policy
    if policy.kind == "exact":
        equal = torch.equal(reference.snapshot, candidate.snapshot)
    else:
        equal = torch.allclose(
            reference.snapshot,
            candidate.snapshot,
            rtol=policy.rtol,
            atol=policy.atol,
            equal_nan=policy.equal_nan,
        )
    if equal:
        return None
    return Divergence(
        trace_point=reference.descriptor.point.identity.value,
        category="value",
        detail=f"tensor values differ under {policy.kind} policy",
        max_abs_error=_max_abs_error(reference.snapshot, candidate.snapshot),
    )


def compare_traces(
    reference: SemanticTrace, candidate: SemanticTrace
) -> TraceComparison:
    reference_manifest = reference.manifest()
    candidate_manifest = candidate.manifest()
    if reference_manifest.case_identity != candidate_manifest.case_identity:
        return compare_manifests(reference_manifest, candidate_manifest)
    if _configuration_json(reference_manifest) != _configuration_json(
        candidate_manifest
    ):
        return compare_manifests(reference_manifest, candidate_manifest)
    for index, reference_record in enumerate(reference.records):
        if index >= len(candidate.records):
            return TraceComparison(
                False,
                index,
                Divergence(
                    reference_record.descriptor.point.identity.value,
                    "missing",
                    "candidate trace ended",
                ),
            )
        candidate_record = candidate.records[index]
        divergence = _compare_descriptor(
            reference_record.descriptor, candidate_record.descriptor
        )
        if divergence is None:
            divergence = _compare_values(reference_record, candidate_record)
        if divergence is not None:
            return TraceComparison(False, index, divergence)
    if len(candidate.records) != len(reference.records):
        extra = candidate.records[
            len(reference.records)
        ].descriptor.point.identity.value
        return TraceComparison(
            False,
            len(reference.records),
            Divergence(extra, "extra", "candidate has extra trace point"),
        )
    return TraceComparison(True, len(reference.records), None)
