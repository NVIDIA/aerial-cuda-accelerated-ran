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

"""Golden reference for receiver Pass-1: the per-UE loop's (bf_h, rcov) page set.

Every Pass-1 refactor/vectorization must reproduce these (CPU bit-exact; CUDA within
float tolerance). Built by running the real slot loop for a fixed drop and capturing
the inputs the single batched mmse_irc consumes.
"""

from __future__ import annotations

import importlib.util
import threading
import time
from typing import Any

import pytest
import torch

from aerial_sls.receiver.receive_batch import _ProcMeta
from aerial_sls.runtime import RuntimeContext

cu3 = importlib.util.find_spec("gpu3gppchan") is not None


def collect_slot_pages(
    device: str,
    freq_granularity: str,
    backend: str,
    tiers: int = 0,
    ue_cell: int = 10,
    force_per_ue: bool = False,
    receiver_threads: int = 0,
    slots: int = 1,
    capture_call: int = 0,
) -> dict[str, list[torch.Tensor]]:
    """Run the receiver Pass-1 for slot 1 of a fixed drop; return captured page lists.

    ``force_per_ue`` forces the per-UE Pass-1 loop even on the CUDA prb/prbg fast
    path (the batched-vs-per-UE equivalence baseline).
    """

    runtime = RuntimeContext(
        device=device, dtype=torch.float32 if device == "cuda" else torch.float64
    )

    # Import the public surface after selecting its device and dtype globals.
    import aerial_sls as sls  # noqa: PLC0415

    # Import the slot loop after selecting its device and dtype globals.
    import aerial_sls.sim as smod  # noqa: PLC0415

    patch = pytest.MonkeyPatch()
    patch.setattr(smod, "_FORCE_PER_UE_PASS1", force_per_ue)
    try:
        sc = sls.Scene(num_tiers=tiers, num_ues_cell=ue_cell)
        sc.drop_ues(seed=42, runtime=runtime)
        sim = sls.Simulation(
            sc,
            runtime=runtime,
            channel=sls.Channel(backend=backend, freq_granularity=freq_granularity),
            csi=sls.Csi(type="csirs"),
            phy=sls.Phy(receiver_num_threads=receiver_threads),
        )
        sim.gen_drop(seed=0)
        captured = {}
        calls = 0
        orig = smod._batch_all_mmse

        def spy(
            all_bf_h: list[torch.Tensor], all_rcov: list[torch.Tensor], num_rx: int
        ) -> torch.Tensor:
            nonlocal calls
            if calls == capture_call:
                captured["bf_h"] = [t.detach().clone() for t in all_bf_h]
                captured["rcov"] = [t.detach().clone() for t in all_rcov]
            calls += 1
            return orig(all_bf_h, all_rcov, num_rx)

        patch.setattr(smod, "_batch_all_mmse", spy)
        try:
            sim.run(num_slots=slots, skip_memory_check=True)
        finally:
            smod._batch_all_mmse = orig
        return captured
    finally:
        patch.undo()


def test_golden_cpu_is_deterministic() -> None:
    a = collect_slot_pages("cpu", "subcarrier", "native", ue_cell=1)
    b = collect_slot_pages("cpu", "subcarrier", "native", ue_cell=1)
    assert len(a["bf_h"]) == len(b["bf_h"]) and len(a["bf_h"]) > 0
    for x, y in zip(a["bf_h"], b["bf_h"], strict=True):
        assert torch.equal(x, y)
    for x, y in zip(a["rcov"], b["rcov"], strict=True):
        assert torch.equal(x, y)


@pytest.mark.skipif(not (cu3 and torch.cuda.is_available()), reason="needs CUDA + gpu3gppchan")
def test_golden_cuda_prbg_runs() -> None:
    c = collect_slot_pages("cuda", "prbg", "gpu3gpp")
    assert len(c["bf_h"]) > 0
    assert all(torch.isfinite(t).all() for t in c["bf_h"])


@pytest.mark.skipif(not (cu3 and torch.cuda.is_available()), reason="needs CUDA + gpu3gppchan")
def test_batched_pass1_matches_per_ue_cuda_prbg() -> None:
    """Batched slot Pass-1 reproduces the per-UE page set on CUDA prbg.

    The two paths iterate the eligible UE set in the same order and assemble pages
    via the same ``_ue_proc_pages``, so the page lists are aligned index-by-index.
    The only allowed numeric difference is float-accumulation order in the
    covariance (validated in T4): rtol=1e-4, atol=1e-5.
    """
    batched = collect_slot_pages("cuda", "prbg", "gpu3gpp", force_per_ue=False)
    per_ue = collect_slot_pages("cuda", "prbg", "gpu3gpp", force_per_ue=True)

    assert len(batched["bf_h"]) == len(per_ue["bf_h"]) > 0
    assert len(batched["rcov"]) == len(per_ue["rcov"]) > 0
    for x, y in zip(batched["bf_h"], per_ue["bf_h"], strict=True):
        assert x.shape == y.shape
        assert torch.allclose(x, y, rtol=1e-4, atol=1e-5)
    for x, y in zip(batched["rcov"], per_ue["rcov"], strict=True):
        assert x.shape == y.shape
        assert torch.allclose(x, y, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not (cu3 and torch.cuda.is_available()), reason="needs CUDA + gpu3gppchan")
def test_batched_pass1_dispatches_matrix_assembly_to_receiver_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aerial_sls.receiver.pass1_batch as pass1  # noqa: PLC0415

    original = pass1._ue_proc_matrices
    thread_ids = set()
    lock = threading.Lock()

    def tracked(
        *args: Any, **kwargs: Any
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[_ProcMeta]]:
        with lock:
            thread_ids.add(threading.get_ident())
        time.sleep(0.002)
        return original(*args, **kwargs)

    monkeypatch.setattr(pass1, "_ue_proc_matrices", tracked)

    collect_slot_pages("cuda", "prbg", "gpu3gpp", receiver_threads=3, slots=2)

    assert len(thread_ids) >= 2


@pytest.mark.skipif(not (cu3 and torch.cuda.is_available()), reason="needs CUDA + gpu3gppchan")
def test_feedback_slot_keeps_receiver_assembly_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    import aerial_sls.receiver.pass1_batch as pass1  # noqa: PLC0415

    original = pass1._ue_proc_matrices
    thread_ids = set()

    def tracked(
        *args: Any, **kwargs: Any
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[_ProcMeta]]:
        thread_ids.add(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(pass1, "_ue_proc_matrices", tracked)

    collect_slot_pages("cuda", "prbg", "gpu3gpp", receiver_threads=3)

    assert thread_ids == {threading.get_ident()}


@pytest.mark.skipif(not (cu3 and torch.cuda.is_available()), reason="needs CUDA + gpu3gppchan")
def test_threaded_pass1_matches_serial_cuda_prbg() -> None:
    serial = collect_slot_pages(
        "cuda", "prbg", "gpu3gpp", receiver_threads=1, slots=2, capture_call=1
    )
    threaded = collect_slot_pages(
        "cuda", "prbg", "gpu3gpp", receiver_threads=3, slots=2, capture_call=1
    )

    assert len(serial["bf_h"]) == len(threaded["bf_h"]) > 0
    assert len(serial["rcov"]) == len(threaded["rcov"]) > 0
    for expected, actual in zip(serial["bf_h"], threaded["bf_h"], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-9)
    for expected, actual in zip(serial["rcov"], threaded["rcov"], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=5e-13)
