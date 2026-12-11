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

"""Fixed-grid retries preserve receiver combining dimensions through TDD runs."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

import aerial_sls as sls
from aerial_sls import sim
from aerial_sls.receiver.receive_batch import _ProcessOutcome, _ProcMeta
from aerial_sls.runtime import RuntimeContext


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("max_mu", [1, 2])
def test_full_buffer_tdd_arbitrates_retries_that_become_due_together(
    monkeypatch: pytest.MonkeyPatch, mode: str, max_mu: int
) -> None:
    """Two UEs retry in separate slots only when their complete allocations cannot coexist.

    Args:
        monkeypatch: Fixture controlling reception outcomes after real PHY evaluation.
        mode: Chase or incremental-redundancy combining mode.
        max_mu: Maximum co-scheduled UEs per PRBG.
    """
    simulation = sls.Simulation(
        runtime=RuntimeContext(device="cpu"),
        scene=sls.Scene(
            num_tiers=0, num_ues_cell=2, bs_ant=(2, 2), bs_subarray=(1, 1), ue_ant=(1, 1)
        ),
        channel=sls.Channel(backend="native"),
        csi=(
            sls.Csi(type="csirs", max_rank=1, availability_rate_ms=2.5),
            sls.Csi(type="srs", availability_rate_ms=2.5),
        ),
        scheduler=sls.Scheduler(
            algorithm="greedy", max_mu_ues=max_mu, num_threads=1, allocation_size_rbs=48
        ),
        harq=sls.Harq(mode=mode, max_retx=1),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        # On this drop UEs 0 and 1 share cell 0 and get overlapping first grants.
        sim=sls.SimConfig(duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=8, seed=0),
    )
    receive = sim._apply_procs
    originals, retries = {}, {}

    def controlled_receive(
        metas: list[_ProcMeta], *args: Any, **kwargs: Any
    ) -> list[_ProcessOutcome]:
        for meta in metas:
            if meta.harq_retr:
                original = originals[meta.ue]
                assert meta.cp == original.cp
                assert meta.prb_inds == original.prb_inds
                assert (meta.rnk_ue, meta.mcs_ue, meta.coded_tbs, meta.payload_bits) == (
                    original.rnk_ue,
                    original.mcs_ue,
                    original.coded_tbs,
                    original.payload_bits,
                )
                assert meta.stored_sinr is not None
                assert meta.stored_sinr.shape == (meta.n_matrices, meta.rnk_ue)
                retries[meta.ue] = meta.slot
            elif (meta.slot, meta.ue) in ((0, 0), (1, 1)):
                originals[meta.ue] = meta
        outcomes = receive(metas, *args, **kwargs)
        controlled = []
        for outcome in outcomes:
            nack = (outcome.harq.slot, outcome.harq.uu) in ((0, 0), (1, 1))
            controlled.append(
                replace(
                    outcome,
                    harq=replace(outcome.harq, is_harq=int(nack)),
                    olla=replace(outcome.olla, nack=nack) if outcome.olla else None,
                )
            )
        return controlled

    monkeypatch.setattr(sim, "_apply_procs", controlled_receive)
    simulation.gen_drop(seed=97)
    assert simulation.drop is not None
    assert simulation.drop.serving_cell[:2].tolist() == [0, 0]
    simulation.run()
    assert set(originals[0].prb_inds).intersection(originals[1].prb_inds)
    assert retries == {0: 5, 1: 6 if max_mu == 1 else 5}


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_native_tdd_retries_preserve_combining_dimensions(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Run real reception with retained per-process frequency support.

    Args:
        monkeypatch: Pytest fixture used to inspect receiver inputs.
        mode: Chase or incremental-redundancy combining mode.
    """
    simulation = sls.Simulation(
        runtime=RuntimeContext(device="cpu"),
        scene=sls.Scene(
            num_tiers=0, num_ues_cell=3, bs_ant=(2, 2), bs_subarray=(1, 1), ue_ant=(1, 1)
        ),
        channel=sls.Channel(backend="native", coherence_slots=1),
        csi=(
            sls.Csi(type="csirs", max_rank=2, cqi_granularity="wideband", availability_rate_ms=160),
            sls.Csi(type="srs", max_rank=2, availability_rate_ms=5, offset_slots=4),
        ),
        scheduler=sls.Scheduler(algorithm="greedy", num_threads=1),
        harq=sls.Harq(mode=mode),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=325, seed=0),
    )
    receive = sim._apply_procs
    attempts = []

    def inspect_attempts(
        metas: list[_ProcMeta], *args: Any, **kwargs: Any
    ) -> list[_ProcessOutcome]:
        for meta in metas:
            if meta.harq_retr:
                assert meta.stored_sinr is not None
                assert meta.stored_sinr.shape[0] == meta.n_matrices
                columns = meta.rnk_ue * (meta.n_attempts if mode == "ir" else 1)
                assert meta.stored_sinr.shape[1] == columns
                attempts.append(meta.n_attempts)
        return receive(metas, *args, **kwargs)

    monkeypatch.setattr(sim, "_apply_procs", inspect_attempts)
    simulation.gen_drop(seed=0)
    result = simulation.run()
    assert attempts
    assert result.downlink is not None
    assert result.downlink.user_tbs.sum() > 0
    assert result.uplink is None
