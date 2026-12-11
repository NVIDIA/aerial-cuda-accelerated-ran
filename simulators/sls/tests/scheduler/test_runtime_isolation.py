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

"""Runtime ownership and transactional scheduler staging."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.feedback.codebook import build_codebooks
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler.offload import cpu_offloaded_scheduler
from aerial_sls.state import init_link_state


def test_codebook_cache_is_partitioned_by_explicit_runtime() -> None:
    single = RuntimeContext(device="cpu", dtype=torch.float32)
    double = RuntimeContext(device="cpu", dtype=torch.float64)
    first = build_codebooks(1, 1, 1, 1, runtime=single)
    second = build_codebooks(1, 1, 1, 1, runtime=double)
    assert first.rank1.dtype == torch.complex64
    assert second.rank1.dtype == torch.complex128
    assert build_codebooks(1, 1, 1, 1, runtime=single) is first
    assert first is not second


@pytest.mark.parametrize("fail", [False, True])
def test_cpu_scheduler_workspace_commits_only_on_success(
    fail: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    link = init_link_state(p, "dl")
    original_runtime = p.runtime
    original_buffer = link.harq.sinr_buffer
    original_schedule = link.schedule
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    p.runtime = RuntimeContext(device="cuda", dtype=original_runtime.real_dtype)
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *args, **kwargs: self.clone() if kwargs.get("copy") else self,
    )
    failure = pytest.raises(RuntimeError, match="failed") if fail else nullcontext()
    with failure, cpu_offloaded_scheduler(link, p) as (staged_link, staged_p):
        assert staged_link is not link
        assert staged_p is not p
        assert staged_p.runtime.device is not None
        assert torch.device(staged_p.runtime.device).type == "cpu"
        assert p.runtime.device is not None
        assert torch.device(p.runtime.device).type == "cuda"
        assert staged_link.harq.sinr_buffer.numel() == 0
        assert link.harq.sinr_buffer is original_buffer
        staged_link.schedule.tbs.fill_(13)
        staged_link.traffic.arrival_slot.fill_(29)
        staged_link.traffic.file_size_remaining.fill_(31)
        assert bool((link.traffic.file_size_remaining == 0).all())
        staged_p.num_ues = 999
        if fail:
            raise RuntimeError("failed")
    assert p.num_ues != 999
    assert link.schedule is original_schedule
    assert link.harq.sinr_buffer is original_buffer
    assert bool((link.schedule.tbs == (0 if fail else 13)).all())
    assert bool((link.traffic.arrival_slot == -1).all())
    assert bool((link.traffic.file_size_remaining == (0 if fail else 31)).all())


def test_cpu_runtime_scheduler_uses_original_owned_state() -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    link = init_link_state(p, "dl")
    with cpu_offloaded_scheduler(link, p) as (owned_link, owned_p):
        assert owned_link is link
        assert owned_p is p


def test_standalone_codebook_ignores_ambient_tensor_defaults() -> None:
    with torch.device("meta"):
        books = build_codebooks(1, 1, 1, 1)
    assert books.rank1.device.type == "cpu"
    assert books.rank1.dtype == torch.complex64
