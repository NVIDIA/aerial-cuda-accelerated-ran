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

"""Scheduler workers stay within their runtime and the CPU offload boundary."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from threading import Event, Thread, get_ident
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch

import aerial_sls.sim as smod
from _sim_params import sim_params
from aerial_sls import engine
from aerial_sls.channel.model import ChannelDrop, ChannelModel
from aerial_sls.scheduler.model import CellScheduleContext
from aerial_sls.sim_params import SimParams


def _params(threads: int = 3) -> SimParams:
    params = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    params.scheduler_num_threads = threads
    return params


def _cells(params: SimParams, runtime: smod.DownlinkSlotRuntime, model) -> list[int]:
    # Integer cell IDs expose dispatch order without running a scheduling policy.
    run_cells = cast(Callable[..., list[int]], smod._run_cells)
    return run_cells(
        params,
        None,
        None,
        params.num_cells,
        0,
        {},
        model,
        None,
        pool=runtime._scheduler_pool,
    )


@pytest.mark.parametrize("fail", [False, True])
def test_engine_reuses_cell_workers_and_shuts_them_down_on_exit(
    monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """Reuse one real pool across slots and close it on success or failure.

    Args:
        monkeypatch: Pytest fixture replacing unrelated initialization and reception.
        fail: Whether slot execution raises after dispatching its cells.
    """
    params = _params()
    params.num_slots = 2
    params.slot_duration = 0.0005
    runtime = Mock(spec=smod.DownlinkSlotRuntime, _scheduler_pool=None, traffic=False)
    runtimes = SimpleNamespace(downlink=runtime)
    pools = []
    outputs = []
    released = []

    class CellModel:
        def schedule_cell(self, context: CellScheduleContext) -> int:
            return context.cell

    def execute(*args, **kwargs):
        for _ in range(2):
            outputs.append(_cells(params, runtime, CellModel()))
            pools.append(runtime._scheduler_pool)
        if fail:
            raise ValueError("slot failed")

    monkeypatch.setattr(engine, "validate_run_config", lambda _params: None)
    monkeypatch.setattr(engine, "_prepare_slot_runtimes", lambda *args: runtimes)
    monkeypatch.setattr(engine, "_execute_slot_loop", execute)
    monkeypatch.setattr(engine, "_collect_slot_stats", lambda *args, **kwargs: (None, None, None))
    channel = Mock(spec=ChannelModel, release_slot_cache=lambda: released.append(True))
    drop = Mock(spec=ChannelDrop, serving_cell=torch.zeros(3))
    if fail:
        with pytest.raises(ValueError, match="slot failed"):
            engine._run_slots(params, drop, channel, None, None, None)
    else:
        assert engine._run_slots(params, drop, channel, None, None, None) == (None, None, None)

    assert outputs == [[0, 1, 2], [0, 1, 2]]
    assert pools[0] is not None
    assert pools[0] is pools[1]
    assert runtime._scheduler_pool is None
    assert released == [True]
    with pytest.raises(RuntimeError, match="shutdown"):
        pools[0].submit(lambda: None)


@pytest.mark.parametrize(("configured", "gil_enabled"), [(0, True), (1, False)])
def test_serial_runtime_never_creates_workers(
    monkeypatch: pytest.MonkeyPatch, configured: int, gil_enabled: bool
) -> None:
    """Keep automatic GIL-enabled and explicit serial scheduling on the caller.

    Args:
        monkeypatch: Pytest fixture controlling the reported GIL state.
        configured: Shared scheduler thread configuration.
        gil_enabled: Whether automatic scheduling must choose the serial path.
    """
    monkeypatch.setattr(smod.sys, "_is_gil_enabled", lambda: gil_enabled, raising=False)
    params = _params(configured)
    runtime = Mock(spec=smod.DownlinkSlotRuntime, _scheduler_pool=None)
    caller = get_ident()

    class CellModel:
        def schedule_cell(self, context: CellScheduleContext) -> int:
            assert get_ident() == caller
            return context.cell

    with smod._scheduler_worker_pool(params, runtime):
        assert runtime._scheduler_pool is None
        assert _cells(params, runtime, CellModel()) == [0, 1, 2]


def test_pooled_results_preserve_cell_order_and_restore_intraop_threads() -> None:
    """Retain cell-index order when workers finish in reverse order."""
    params = _params()
    runtime = Mock(spec=smod.DownlinkSlotRuntime, _scheduler_pool=None)
    first = Event()
    second = Event()
    completed = []
    previous = torch.get_num_threads()

    class CellModel:
        def schedule_cell(self, context: CellScheduleContext) -> int:
            if context.cell == 0:
                assert first.wait(2)
            elif context.cell == 1:
                assert second.wait(2)
            completed.append(context.cell)
            if context.cell == 2:
                second.set()
            elif context.cell == 1:
                first.set()
            return context.cell

    with smod._scheduler_worker_pool(params, runtime):
        assert _cells(params, runtime, CellModel()) == [0, 1, 2]
    assert completed == [2, 1, 0]
    assert torch.get_num_threads() == previous


def test_failed_cell_drains_other_workers_before_offload_exit_and_thread_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep running cell work on CPU until every worker has stopped.

    Args:
        monkeypatch: Pytest fixture replacing transfer and HARQ preparation.
    """
    params = _params(2)
    params.num_cells = 2
    params.harq.mode = "off"
    runtime = Mock(spec=smod.DownlinkSlotRuntime, _scheduler_pool=None)
    running = Event()
    failed = Event()
    release = Event()
    completed = Event()
    offload_exited = Event()
    errors = []
    previous = torch.get_num_threads()

    @contextmanager
    def offload(*args):
        try:
            yield args[0], args[1]
        finally:
            assert completed.is_set()
            offload_exited.set()

    class CellModel:
        def schedule_cell(self, context: CellScheduleContext) -> int:
            if context.cell == 0:
                assert running.wait(2)
                failed.set()
                raise ValueError("cell failed")
            running.set()
            assert release.wait(2)
            completed.set()
            return context.cell

    def schedule() -> None:
        try:
            # Minimal link and adaptation stubs isolate worker draining from slot setup.
            cast(Callable[..., object], smod._slot_schedule)(
                params,
                SimpleNamespace(harq=None),
                torch.zeros(3),
                2,
                0,
                0,
                {},
                CellModel(),
                SimpleNamespace(illa=None),
                pool=runtime._scheduler_pool,
            )
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(smod, "cpu_offloaded_scheduler", offload)
    monkeypatch.setattr(smod, "prepare_harq_for_scheduling", lambda *args, **kwargs: None)
    with smod._scheduler_worker_pool(params, runtime):
        worker = Thread(target=schedule)
        worker.start()
        try:
            assert failed.wait(2)
            assert not offload_exited.wait(0.1)
        finally:
            release.set()
            worker.join(2)

    assert not worker.is_alive()
    assert offload_exited.is_set()
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert str(errors[0]) == "cell failed"
    assert torch.get_num_threads() == previous
