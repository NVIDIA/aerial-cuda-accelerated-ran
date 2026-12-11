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

"""Threaded cross-cell scheduler dispatch is bit-exact vs the serial loop.

Cells are independent (each mutates only its own cell schedule and PF rows), so
fanning the per-slot cell loop across threads must
not change any result. This holds on any build — a standard GIL build serialises
the threads but the outcome is identical; a free-threaded build runs them in
parallel for the same result. (Speedup is only realised with the GIL off; this test
asserts correctness, not speed.)
"""

from __future__ import annotations

from threading import Lock

import pytest
import torch

import aerial_sls as sls
import aerial_sls.sim as smod
from aerial_sls.results import SimResults
from aerial_sls.scheduler.model import CellScheduleContext
from aerial_sls.sim_params import SimParams
from aerial_sls.state import HarqState, LinkState, ScheduleState


def _run_result(
    threads: int, *, seed: int = 0, slots: int = 3, num_ues_cell: int = 10
) -> SimResults:
    scene = sls.Scene(num_tiers=0, num_ues_cell=num_ues_cell)
    scene.drop_ues(seed=42, runtime=sls.RuntimeContext(device="cpu", dtype=torch.float64))
    sim = sls.Simulation(
        scene,
        runtime=sls.RuntimeContext(device="cpu", dtype=torch.float64),
        channel=sls.Channel(backend="native", freq_granularity="subcarrier"),
        scheduler=sls.Scheduler(num_threads=threads),
    )
    sim.gen_drop(seed=seed)
    return sim.run(num_slots=slots, skip_memory_check=True)


def _run_kpis(
    threads: int, *, seed: int = 0, slots: int = 2, num_ues_cell: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    result = _run_result(threads, seed=seed, slots=slots, num_ues_cell=num_ues_cell)
    return result.user_tbs.clone(), result.cell_tbs.clone()


def test_threaded_dispatch_is_bit_exact() -> None:
    u_serial, c_serial = _run_kpis(1)
    u_threaded, c_threaded = _run_kpis(4)
    assert torch.equal(u_serial, u_threaded), "per-UE throughput differs threaded vs serial"
    assert torch.equal(c_serial, c_threaded), "per-cell throughput differs threaded vs serial"


@pytest.mark.parametrize(
    ("configured", "num_cells", "gil_enabled", "expected"),
    [
        (0, 21, False, 21),
        (0, 21, True, 1),
        (4, 21, False, 4),
        (4, 21, True, 4),
        (64, 21, False, 21),
    ],
)
def test_scheduler_thread_count(
    configured: int, num_cells: int, gil_enabled: bool, expected: int
) -> None:
    assert smod._scheduler_thread_count(configured, num_cells, gil_enabled) == expected


@pytest.mark.parametrize("threads", [1, 4])
def test_runtime_dispatches_every_cell_through_selected_model(
    monkeypatch: pytest.MonkeyPatch, threads: int
) -> None:
    cells = []
    finalized_slots = []
    lock = Lock()
    finish = smod.commit_fixed_schedule

    class RecordingScheduler:
        def schedule_cell(self, context: CellScheduleContext) -> None:
            with lock:
                cells.append(context.cell)
            served_here = context.serving_cell_ues == context.cell
            context.link.pf_average_tbs[served_here] = 123.0

        def observe_delivered_tbs(
            self, p: SimParams, link: LinkState, delivered_tbs: torch.Tensor, slot: int
        ) -> None:
            """The runtime observes every model at end of slot; this one ignores it."""

    def check_completion(
        harq: HarqState,
        schedule: ScheduleState,
        *,
        slot: int,
        retx_delay: int,
        pattern: tuple[str, ...] | None,
    ) -> None:
        assert sorted(cells) == [0, 1, 2]
        assert not harq.scheduling_prepared
        assert bool((harq.new_process >= 0).any())
        assert harq.allocation_history is None
        finish(harq, schedule, slot=slot, retx_delay=retx_delay, pattern=pattern)
        assert bool((harq.due_processes == -1).all())
        assert bool((harq.new_process == -1).all())
        finalized_slots.append(slot)

    model = RecordingScheduler()
    monkeypatch.setattr(
        smod,
        "scheduler_model_from_params",
        lambda _params: model,
        raising=False,
    )
    monkeypatch.setattr(smod, "commit_fixed_schedule", check_completion)

    result = _run_result(threads, slots=1, num_ues_cell=1)

    assert sorted(cells) == [0, 1, 2]
    assert finalized_slots == [0]
    assert torch.count_nonzero(result.user_tbs) == 0
    assert torch.count_nonzero(result.cell_tbs) == 0
    assert result.scheduler is not None
    assert torch.equal(
        result.scheduler.pf_weights[:, 0],
        torch.full_like(result.scheduler.pf_weights[:, 0], 123.0),
    )
