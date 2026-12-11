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

"""CPU allocation planning retains grouped assembly's routing and ordering."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from aerial_sls.receiver import receive_batch
from receiver.test_assembly_batch import _assemble, _fixture


def _plan(
    kwargs: dict[str, Any],
) -> tuple[
    dict[tuple[int, int], tuple[list[int], list[torch.Tensor], list[torch.Tensor], int, int]],
    dict[tuple[int, int], list[tuple[int, int, int, int, list[int], tuple[int, int], int]]],
]:
    builder = getattr(receive_batch, "_plan_allocations", None)
    assert callable(builder), "allocation planning is still mixed with tensor execution"
    tables = kwargs["tables"]
    return builder(
        eligible=kwargs["eligible"],
        servings=kwargs["servings"],
        n_alloc=kwargs["n_alloc"],
        tables=tables,
        layout_keys=list(kwargs["scheduled_precoders"]),
    )


def test_assembly_preserves_first_seen_process_and_last_allocation_metadata() -> None:
    _, kwargs = _fixture(torch.complex64, 1)
    kwargs["tables"].rnk[0, 0, 0, 2] = 2
    kwargs["tables"].mcs[0, 0, 0, 2] = 9
    result = _assemble(kwargs)
    assert list(result) == [(2, 0), (2, 1), (0, 1), (0, 0), (3, 0), (1, 0), (1, 2)]
    assert result[0, 1][0] == [0, 2]
    assert result[0, 1][3:] == (2, 9)
    assert [page.shape[-1] for page in result[0, 1][1]] == [1, 2]


@pytest.mark.parametrize("missing", ["eligible", "servings"])
def test_assembly_rejects_mismatched_ue_and_serving_lists(missing: str) -> None:
    _, kwargs = _fixture(torch.complex64, 1)
    kwargs[missing] = []
    with pytest.raises(ValueError, match="zip"):
        _assemble(kwargs)


def test_assembly_requires_each_scheduled_allocation_layout() -> None:
    _, kwargs = _fixture(torch.complex64, 1)
    del kwargs["scheduled_precoders"][0, 0]
    with pytest.raises(KeyError):
        _assemble(kwargs)


def test_plan_keeps_channel_layout_and_output_routing_in_first_seen_groups() -> None:
    _, kwargs = _fixture(torch.complex64, 1)
    processes, groups = _plan(kwargs)
    assert list(processes) == [(2, 0), (2, 1), (0, 1), (0, 0), (3, 0), (1, 0), (1, 2)]
    assert list(groups) == [(1, 2), (2, 0), (1, 1), (1, 0), (2, 2), (2, 1)]
    assert groups[1, 2] == [
        (0, 0, 0, 2, [0, 1], (2, 0), 0),
        (1, 0, 0, 0, [1, 2], (0, 1), 0),
    ]
    assert processes[0, 1][0] == [0, 2]
    assert processes[0, 1][3:] == (1, 5)
    assert groups[1, 1][0][4] == [2]


def test_plan_retains_first_duplicate_position_and_minus_one_occupancy_sentinel() -> None:
    _, kwargs = _fixture(torch.complex64, 1)
    kwargs["eligible"], kwargs["servings"] = [0], [0]
    tables = kwargs["tables"]
    tables.served_ues[0, :, 0] = torch.tensor([0, 0, -2])
    tables.served_processes[0, :, 0] = torch.tensor([2, 1, 0])
    processes, groups = _plan(kwargs)
    entry = groups[1, 2][0]
    assert entry[3] == 0 and entry[5] == (0, 2)
    assert entry[4] == [1, 2]
    assert processes[0, 2][0] == [0]


@pytest.mark.parametrize("case", ["no_ues", "unscheduled", "zero_allocations"])
def test_empty_plan_has_no_processes_or_groups(case: str) -> None:
    _, kwargs = _fixture(torch.complex64, 1)
    if case == "no_ues":
        kwargs["eligible"], kwargs["servings"] = [], []
    elif case == "unscheduled":
        kwargs["eligible"], kwargs["servings"] = [99], [0]
    else:
        kwargs["n_alloc"] = 0
    processes, groups = _plan(kwargs)
    assert processes == {} and groups == {}
