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

"""Semantic schema, capture, round-trip, and first-divergence tests."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.validation.semantic import (
    ComparisonPolicy,
    SemanticManifest,
    SemanticTrace,
    TracePoint,
    TracePointId,
    compare_manifests,
    compare_traces,
)


def point(name: str, *, policy: ComparisonPolicy | None = None) -> TracePoint:
    return TracePoint(
        identity=TracePointId("pilot", name),
        axes=("sample",),
        producer="reference-stage",
        consumers=("next-stage",),
        provenance="LLS:test-source",
        policy=policy or ComparisonPolicy(),
    )


def trace(*, source: str = "lls") -> SemanticTrace:
    return SemanticTrace(
        "pusch:7201",
        source,
        configuration={"mcs": 1, "layers": 1},
        metadata={"lane": "exact"},
    )


def test_trace_point_identity_is_stable_and_parseable() -> None:
    identity = TracePointId("pusch.tx", "payload", 2)
    assert identity.value == "pusch.tx:payload:v2"
    assert TracePointId.parse(identity.value) == identity
    with pytest.raises(ValueError, match="invalid"):
        TracePointId.parse("pusch:payload")


def test_semantic_trace_captures_owned_cpu_snapshot() -> None:
    value = torch.arange(4, dtype=torch.float32)
    captured = trace()
    record = captured.capture(point("payload"), value)
    value.add_(100)
    torch.testing.assert_close(record.snapshot, torch.arange(4, dtype=torch.float32))
    assert record.descriptor.shape == (4,)
    assert record.descriptor.dtype == "torch.float32"
    assert len(record.descriptor.content_sha256) == 64
    assert captured.telemetry.snapshot().counters["semantic_trace_capture_count"] == 1
    with pytest.raises(KeyError, match="already captured"):
        captured.capture(point("payload"), value)


def test_manifest_round_trip_and_hash_are_canonical() -> None:
    captured = trace()
    captured.capture(point("payload"), torch.arange(3, dtype=torch.uint8))
    manifest = captured.manifest()
    restored = SemanticManifest.from_dict(manifest.to_dict())
    assert restored.to_dict() == manifest.to_dict()
    assert restored.sha256 == manifest.sha256
    assert compare_manifests(manifest, restored).equal


def test_first_divergence_reports_value_and_order() -> None:
    reference = trace()
    candidate = trace(source="aerial_lls")
    reference.capture(point("payload"), torch.tensor([1.0, 2.0]))
    reference.capture(point("coded"), torch.tensor([3.0, 4.0]))
    candidate.capture(point("payload"), torch.tensor([1.0, 2.0]))
    candidate.capture(point("coded"), torch.tensor([3.0, 4.5]))
    result = compare_traces(reference, candidate)
    assert not result.equal
    assert result.compared_points == 1
    assert result.first_divergence is not None
    assert result.first_divergence.trace_point == "pilot:coded:v1"
    assert result.first_divergence.category == "value"
    assert result.first_divergence.max_abs_error == 0.5


def test_allclose_policy_accepts_approved_tolerance() -> None:
    policy = ComparisonPolicy(kind="allclose", rtol=0.0, atol=1e-3)
    reference = trace()
    candidate = trace(source="aerial_lls")
    reference.capture(point("estimate", policy=policy), torch.tensor([1.0]))
    candidate.capture(point("estimate", policy=policy), torch.tensor([1.0005]))
    assert compare_traces(reference, candidate).equal


def test_configuration_divergence_precedes_tensor_comparison() -> None:
    reference = trace()
    candidate = SemanticTrace(
        "pusch:7201", "aerial_lls", configuration={"mcs": 2, "layers": 1}
    )
    reference.capture(point("payload"), torch.tensor([1]))
    candidate.capture(point("payload"), torch.tensor([1]))
    result = compare_traces(reference, candidate)
    assert not result.equal
    assert result.compared_points == 0
    assert result.first_divergence is not None
    assert result.first_divergence.category == "configuration"


def test_trace_axis_count_is_enforced_at_capture() -> None:
    captured = trace()
    with pytest.raises(ValueError, match="axes"):
        captured.capture(point("grid"), torch.ones(2, 3))
