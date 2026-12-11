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

"""Fast LDPC batching and CUDA-graph result-lifetime regression gates."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from aerial_lls.fec.ldpc import decode_ldpc, prepare_ldpc_decoder
from aerial_lls.fec.ldpc.typed import (
    _TANNER_DEVICE_CACHE,
    _load_tanner,
    _tanner_device_rows,
)


def test_tanner_device_cache_reuses_reconstructed_topology() -> None:
    """Equivalent rollback state must retain one structural device entry."""

    _TANNER_DEVICE_CACHE.clear()
    graph = _load_tanner(2, 1, 2)
    rows = _tanner_device_rows(graph, torch.device("cpu"))
    reconstructed = replace(
        graph,
        neighbor_counts=graph.neighbor_counts.copy(),
        neighbor_indices=graph.neighbor_indices.copy(),
        neighbor_shifts=graph.neighbor_shifts.copy(),
    )
    reconstructed_rows = _tanner_device_rows(reconstructed, torch.device("cpu"))
    cached_graph, cached_rows = next(iter(_TANNER_DEVICE_CACHE.values()))

    assert cached_graph is graph
    assert cached_rows is rows
    assert reconstructed_rows is rows
    assert len(_TANNER_DEVICE_CACHE) == 1
    assert len(rows) == graph.check_count
    _TANNER_DEVICE_CACHE.clear()


@pytest.mark.gpu
def test_fast_ldpc_consumes_each_replayed_batch_before_buffer_reuse() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    generator = torch.Generator(device="cuda:0").manual_seed(7201)
    llrs = torch.randn(
        (100, 40), device="cuda:0", dtype=torch.float32, generator=generator
    )
    state = prepare_ldpc_decoder(
        base_graph=2,
        lifting_set_index=1,
        lifting_size=2,
        parity_nodes=4,
        device="cuda:0",
    )

    expected, _ = decode_ldpc(
        llrs,
        state,
        maximum_iterations=2,
        base_graph=2,
        fast=False,
    )
    actual, _ = decode_ldpc(
        llrs,
        state,
        maximum_iterations=2,
        base_graph=2,
        fast=True,
    )

    assert torch.equal(actual, expected)
