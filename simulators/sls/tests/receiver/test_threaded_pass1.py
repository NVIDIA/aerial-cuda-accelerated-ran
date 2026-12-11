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

"""Receiver Pass-1 work-elimination and worker-count contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from threading import Barrier, Lock, get_ident
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from aerial_sls.receiver import pass1_batch, receive_batch
from aerial_sls.runtime import RuntimeContext
from aerial_sls.state import LinkState


def test_receiver_auto_threads_use_three_workers_without_the_gil() -> None:
    count = pass1_batch._receiver_thread_count

    assert count(0, 21, gil_enabled=False) == 3
    assert count(0, 2, gil_enabled=False) == 2
    assert count(0, 21, gil_enabled=True) == 1


def test_receiver_explicit_threads_are_capped_at_the_eligible_ues() -> None:
    count = pass1_batch._receiver_thread_count

    assert count(1, 21, gil_enabled=False) == 1
    assert count(2, 21, gil_enabled=True) == 2
    assert count(21, 3, gil_enabled=False) == 3


def test_receiver_map_preserves_order_across_three_workers() -> None:
    barrier = Barrier(3)
    lock = Lock()
    thread_ids = set()

    def assemble(value: int) -> int:
        with lock:
            thread_ids.add(get_ident())
        barrier.wait(timeout=5)
        return value * value

    result = pass1_batch._ordered_receiver_map(assemble, [3, 1, 2], num_threads=3)

    assert result == [9, 1, 4]
    assert len(thread_ids) == 3


def test_receiver_threads_initialize_the_cuda_device(monkeypatch: pytest.MonkeyPatch) -> None:
    initialized = []

    class InlinePool:
        def __init__(
            self,
            *,
            max_workers: int,
            initializer: Callable[..., None] | None = None,
            initargs: tuple[torch.device, ...] = (),
        ) -> None:
            del max_workers
            self.initializer = initializer
            self.initargs = initargs

        def __enter__(self) -> InlinePool:
            if self.initializer is not None:
                self.initializer(*self.initargs)
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def map(self, function: Callable[[int], int], items: Iterable[int]) -> Iterator[int]:
            return map(function, items)

    device = torch.device("cuda", 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    runtime = RuntimeContext(device=device)
    monkeypatch.setattr(pass1_batch.torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(pass1_batch.torch.cuda, "set_device", initialized.append)
    monkeypatch.setattr(pass1_batch, "ThreadPoolExecutor", InlinePool)

    result = pass1_batch._ordered_receiver_map(
        lambda value: value + 1, [1, 2], num_threads=2, runtime=runtime
    )

    assert result == [2, 3]
    assert initialized == [device]


def test_scheduled_precoders_are_vectorized_across_allocations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served_ues = torch.full((1, 3, 2), -1, dtype=torch.long)
    served_ues[0, 0, 0] = 4
    served_ues[0, 2, 0] = 7
    ranks = torch.zeros(1, 2, 3, 2, dtype=torch.long)
    ranks[0, 0, 0, 0] = 1
    ranks[0, 0, 2, 0] = 2
    tx_precoder = torch.zeros(1, 2, 3, 2, dtype=torch.complex64)
    tx_precoder[0, :, :, 0] = torch.tensor([[1, 2, 3], [10, 20, 30]], dtype=torch.complex64)
    link = SimpleNamespace(tx_precoder=tx_precoder)
    tables = SimpleNamespace(served_ues=served_ues, rnk=ranks)

    def reject_per_allocation_zeros(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("scheduled precoders allocated one tensor per allocation")

    monkeypatch.setattr(receive_batch.torch, "zeros", reject_per_allocation_zeros)

    precomputed = receive_batch._build_scheduled_precoders(
        cast(LinkState, link), cast(receive_batch._CpuTables, tables)
    )

    assert set(precomputed) == {(0, 0)}
    expected = torch.tensor(
        [
            [[1, 0, 2], [0, 0, 3]],
            [[10, 0, 20], [0, 0, 30]],
        ],
        dtype=torch.complex64,
    )
    assert torch.equal(precomputed[0, 0], expected)


def test_mmse_inputs_are_packed_once_by_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    dtype = torch.complex64
    bf_h = [
        torch.tensor([[[1], [2]]], dtype=dtype),
        torch.tensor([[[3], [4]]], dtype=dtype),
        torch.tensor([[[5, 6], [7, 8]]], dtype=dtype),
    ]
    rcov = [torch.eye(2, dtype=dtype)[None] * scale for scale in (1, 2, 3)]
    original_zeros = receive_batch.torch.zeros
    zero_calls = 0

    def tracked_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal zero_calls
        zero_calls += 1
        return original_zeros(*args, **kwargs)

    monkeypatch.setattr(receive_batch.torch, "zeros", tracked_zeros)

    packed_h, packed_r = receive_batch._pack_mmse_inputs(bf_h, rcov, num_rx=2)

    assert zero_calls == 1
    assert torch.equal(
        packed_h,
        torch.tensor([[[1, 0], [2, 0]], [[3, 0], [4, 0]], [[5, 6], [7, 8]]], dtype=dtype),
    )
    assert torch.equal(packed_r, torch.cat(rcov))


def test_eligible_inputs_use_batched_tensor_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    dtype = torch.complex64
    h_by_ue = {
        ue: torch.arange(12, dtype=torch.float32).reshape(3, 2, 1, 2).to(dtype) + 100 * ue
        for ue in (0, 2)
    }
    channel_cache = {ue: (0, h) for ue, h in h_by_ue.items()}
    range_loss = torch.tensor([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]])
    prefetch = SimpleNamespace(serving_cell=torch.tensor([1, 0, 2]))
    strong = [torch.tensor([2]), torch.tensor([0]), torch.tensor([0, 1])]

    def reject_row_staging(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("eligible inputs used row-wise staging buffers")

    monkeypatch.setattr(pass1_batch.torch, "empty", reject_row_staging)

    h_all, losses, serving, strong_mask, servings = pass1_batch._stack_eligible_inputs(
        [2, 0],
        channel_cache,
        range_loss,
        cast(pass1_batch._SlotPrefetch, prefetch),
        strong,
        3,
        1,
        2,
        2,
    )

    assert torch.equal(h_all, torch.stack([h_by_ue[2], h_by_ue[0]]))
    assert torch.equal(losses.cpu(), torch.tensor([[2.0, 12.0, 22.0], [0.0, 10.0, 20.0]]))
    assert torch.equal(serving.cpu(), torch.tensor([2, 1]))
    assert torch.equal(strong_mask.cpu(), torch.tensor([[True, True, False], [False, False, True]]))
    assert servings == [2, 1]
