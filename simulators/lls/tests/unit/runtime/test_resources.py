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

"""Observable tensor accounting contracts for reachable runtime resources."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.runtime import RuntimeTelemetry
from aerial_lls.runtime.resources import RuntimeResourceRegistry, resource_bytes


def test_resource_accounting_handles_cycles_and_shared_object_graphs() -> None:
    first = torch.zeros(3, dtype=torch.float32)
    second = torch.zeros(5, dtype=torch.int64)
    graph = {"first": first, "nested": [SimpleNamespace(value=second), first]}
    graph["self"] = graph
    graph["nested"].append(graph["nested"])
    assert resource_bytes(graph) == 3 * 4 + 5 * 8


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize(
    "names",
    [
        ("prefix", "base"),
        ("base", "prefix"),
        ("offset", "base"),
        ("base", "offset"),
        ("prefix", "offset"),
        ("stride",),
        ("empty",),
        ("bytes", "base"),
    ],
)
def test_resource_accounting_counts_whole_shared_storage_once(
    device: str, names: tuple[str, ...]
) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    tensor = torch.zeros(8, dtype=torch.float32, device=device)
    views = {
        "base": tensor,
        "prefix": tensor[:4],
        "offset": tensor[4:],
        "stride": tensor[::2],
        "empty": tensor[:0],
        "bytes": tensor.view(torch.uint8),
    }
    # Every view retains the same eight float32 elements of backing storage.
    assert resource_bytes([views[name] for name in names]) == 8 * 4


def test_resource_admission_rejects_a_view_retaining_oversized_storage() -> None:
    tensor = torch.zeros(8, dtype=torch.float32)
    resources = RuntimeResourceRegistry(
        torch.device("cpu"), RuntimeTelemetry(), max_bytes=31
    )
    with pytest.raises(MemoryError, match="budget"):
        resources.observe("view", tensor[:1], kind="device-table", family="test")
    assert resources.records == ()


def test_resource_admission_accepts_shared_storage_within_budget() -> None:
    tensor = torch.zeros(8, dtype=torch.float32)
    resources = RuntimeResourceRegistry(
        torch.device("cpu"), RuntimeTelemetry(), max_bytes=32
    )
    resources.observe("views", (tensor[4:], tensor), kind="device-table", family="test")
    assert resources.total_bytes == 32


def test_resource_accounting_uses_declared_dataclass_fields() -> None:
    @dataclass
    class Resource:
        value: object

    resource = Resource(torch.zeros(2, dtype=torch.float64))
    resource.auxiliary = torch.zeros(17)
    assert resource_bytes(resource) == 2 * 8
    assert resource_bytes((Resource(None), {1, 2}, frozenset({3}))) == 0
