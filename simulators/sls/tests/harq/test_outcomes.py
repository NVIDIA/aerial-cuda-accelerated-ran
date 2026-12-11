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

"""TB outcomes retain identity and payload before HARQ process release."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, replace
from typing import Any

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.harq import harq_model_from_params
from aerial_sls.harq.history import HarqAllocationHistory, HarqAllocationHistoryStore
from aerial_sls.harq.outcome import HarqOutcome
from aerial_sls.harq.protocol import HarqModel, HarqStepInput
from aerial_sls.harq.transmission import (
    HarqTransmissionId,
    record_transmission,
    transmission_identity,
)
from aerial_sls.state import HarqState, init_link_state


def _setup(mode: str) -> tuple[HarqState, HarqModel]:
    params = sim_params(
        num_tiers=0, num_ues_cell=1, num_slots=30, build_codebook=False, build_phy=False
    )
    state = init_link_state(params, "dl").harq
    model = harq_model_from_params(replace(params.harq, mode=mode))
    return state, model


def _commit(state: HarqState, process: int = 0, slot: int = 2) -> None:
    record_transmission(
        state, 0, process, slot=slot, rank=1, mcs=8, coded_tbs=128.0, payload_bits=100.0
    )


def _input(**changes: Any) -> HarqStepInput:
    return replace(
        HarqStepInput(
            uu=0,
            cp=0,
            is_harq=1,
            n_attempts=0,
            sinr_f=torch.ones((12, 1), dtype=torch.float32),
            slot=2,
            payload_bits=100.0,
            prb_inds=[0],
            ri_harq=1,
            mcs_ue=8,
            coded_tbs=128.0,
        ),
        **changes,
    )


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("final_nack", [False, True])
def test_retry_and_terminal_outcomes_keep_the_committed_identity(
    mode: str, final_nack: bool
) -> None:
    state, model = _setup(mode)
    _commit(state)
    outcomes = []

    def prepare(batch: tuple[HarqOutcome, ...]) -> Callable[[], None]:
        (outcome,) = batch
        assert transmission_identity(state, 0, 0) == outcome.transmission
        assert float(state.payload_bits[0, 0]) == outcome.payload_bits
        return lambda: outcomes.extend(batch)

    for attempt in range(5):
        final = attempt == 4
        slot = 2 + 4 * attempt
        delivered = model.step(
            state,
            [_input(slot=slot, n_attempts=attempt, is_harq=int(final_nack or not final))],
            retx_delay=4,
            max_retrans=4,
            prepare_outcomes=prepare,
        )
        assert delivered == ([100.0] if final and not final_nack else [0.0])
        assert outcomes[-1] == HarqOutcome(
            HarqTransmissionId(0, 0, 2),
            ("drop" if final_nack else "ack") if final else "retry",
            slot,
            100.0,
        )
        assert bool(state.process_occupied[0, 0]) == (not final)

    assert int(state.initial_slot[0, 0]) == -1
    _commit(state, slot=22)
    assert outcomes[-1].transmission != transmission_identity(state, 0, 0)
    assert outcomes[-1].payload_bits == 100.0


def test_disabled_harq_reports_ack_and_drop_before_releasing_either_process() -> None:
    state, model = _setup("off")
    for process in (0, 1):
        _commit(state, process=process)
    outcomes = []

    def prepare(batch: tuple[HarqOutcome, ...]) -> Callable[[], None]:
        assert bool(state.process_occupied[0, :2].all())
        return lambda: outcomes.extend(batch)

    delivered = model.step(
        state,
        [_input(is_harq=0), _input(cp=1)],
        retx_delay=4,
        max_retrans=4,
        prepare_outcomes=prepare,
    )

    assert delivered == [100.0, 0.0]
    assert outcomes == [
        HarqOutcome(HarqTransmissionId(0, 0, 2), "ack", 2, 100.0),
        HarqOutcome(HarqTransmissionId(0, 1, 2), "drop", 2, 100.0),
    ]
    assert not bool(state.process_occupied[0, :2].any())


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
@pytest.mark.parametrize("invalid", ["uncommitted", "payload", "slot"])
def test_invalid_outcome_batch_does_not_notify_or_change_processes(mode: str, invalid: str) -> None:
    state, model = _setup(mode)
    _commit(state)
    if invalid != "uncommitted":
        _commit(state, process=1)
    bad_input = _input(cp=1)
    if invalid == "payload":
        bad_input.payload_bits = 99.0
    elif invalid == "slot":
        bad_input.slot = 1.5  # ty: ignore[invalid-assignment]  # Exercise invalid slot validation.
    outcomes = []

    with pytest.raises(ValueError):
        model.step(
            state,
            [_input(is_harq=0), bad_input],
            retx_delay=4,
            max_retrans=4,
            prepare_outcomes=lambda batch: lambda: outcomes.extend(batch),
        )

    assert outcomes == []
    assert transmission_identity(state, 0, 0) == HarqTransmissionId(0, 0, 2)
    assert not bool(state.num_attempts.any())


def test_outcome_rejects_boolean_payload() -> None:
    with pytest.raises(ValueError, match="payload"):
        HarqOutcome(HarqTransmissionId(0, 0, 2), "ack", 2, True)


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
def test_conflicting_allocation_history_is_rejected_before_preparing_payload(mode: str) -> None:
    state, model = _setup(mode)
    for process in (0, 1):
        _commit(state, process=process)
    history = HarqAllocationHistoryStore()
    records = (
        HarqAllocationHistory(HarqTransmissionId(0, 0, 2), ()),
        HarqAllocationHistory(HarqTransmissionId(0, 1, 1), ()),
    )
    history.record(*records)
    state.allocation_history = history
    before = {
        field.name: value.clone()
        for field in fields(state)
        if isinstance(value := getattr(state, field.name), torch.Tensor)
    }

    def prepare(batch: tuple[HarqOutcome, ...]) -> Callable[[], None]:
        pytest.fail("payload preparation must follow HARQ validation")

    with pytest.raises(ValueError, match="different TB generation"):
        model.step(
            state,
            [_input(is_harq=0), _input(cp=1, is_harq=0)],
            retx_delay=4,
            max_retrans=4,
            prepare_outcomes=prepare,
        )

    for name, value in before.items():
        torch.testing.assert_close(getattr(state, name), value, rtol=0, atol=0)
    assert all(history.get(record.identity) == record for record in records)
