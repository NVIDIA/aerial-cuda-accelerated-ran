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

"""Public SRS-assisted greedy runs retain feedback and HARQ reception contracts."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import aerial_sls as sls
from aerial_sls import engine, sim
from aerial_sls.api.simulation import Simulation
from aerial_sls.harq.protocol import HarqModel, HarqStepInput
from aerial_sls.harq.transmission import HarqTransmissionId, transmission_identity
from aerial_sls.receiver.receive_batch import _ProcessOutcome, _ProcMeta
from aerial_sls.results import SimResults
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.state import HarqState, LinkState


def _simulation(mode: str, granularity: str, dtype: torch.dtype) -> Simulation:
    return sls.Simulation(
        runtime=sls.RuntimeContext(device="cpu", dtype=dtype),
        scene=sls.Scene(
            num_tiers=0, num_ues_cell=1, bs_ant=(2, 2), bs_subarray=(1, 1), ue_ant=(1, 1)
        ),
        channel=sls.Channel(backend="native"),
        csi=(
            sls.Csi(type="csirs", availability_rate_ms=2.5, cqi_granularity=granularity),
            sls.Csi(type="srs", availability_rate_ms=2.5),
        ),
        scheduler=sls.Scheduler(
            num_threads=1,
            parameters={
                "use_srs_channel": True,
                "admission_metric": "full_tb_delta",
                "conditioning_basis": "directions",
            },
        ),
        harq=sls.Harq(mode=mode),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=11, seed=7),
    )


def _assert_public_result(
    result: SimResults, delivered: dict[HarqTransmissionId, float], dtype: torch.dtype
) -> None:
    assert result.feedback.occasion_slots == {"csirs": (0, 5, 10), "srs": (4, 9)}
    assert result.uplink is None
    assert result.downlink is not None
    assert torch.isfinite(result.downlink.user_tbs).all()
    assert result.downlink.user_tbs.sum() > 0
    assert float(result.downlink.user_tbs.sum()) == sum(delivered.values())
    assert result.downlink.user_tbs.dtype == dtype


def _assert_stored_sinr(harq: HarqState, entry: HarqStepInput) -> None:
    stored = harq.sinr_buffer[entry.uu, entry.cp]
    rows, columns = entry.sinr_f.shape
    torch.testing.assert_close(stored[:rows, :columns], entry.sinr_f)
    assert harq.allocation_mask[entry.uu, entry.cp].nonzero().flatten().tolist() == entry.prb_inds


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mode", "granularity", "dtype"),
    [
        ("off", "per_allocation", torch.float32),
        ("off", "wideband", torch.float64),
        ("chase", "per_allocation", torch.float32),
        ("ir", "wideband", torch.float64),
    ],
)
def test_public_srs_greedy_feedback_and_reception(
    monkeypatch: pytest.MonkeyPatch, mode: str, granularity: str, dtype: torch.dtype
) -> None:
    simulation = _simulation(mode, granularity, dtype)
    run_downlink = engine.run_downlink_slot
    receive = sim._apply_procs
    update_harq = sim._slot_harq_update
    originals = {}
    delivered = {}
    retries = []
    warmup_seen = []
    forced = set()

    def inspect_warmup(
        p: SimParams, runtime: DownlinkSlotRuntime, *args: Any, slot: int, **kwargs: Any
    ) -> None:
        if slot == 0:
            assert {
                source: report.updated_slot for source, report in runtime.feedback.reports.items()
            } == {"csirs": -1, "srs": -1}
            warmup_seen.append(slot)
        return run_downlink(p, runtime, *args, slot=slot, **kwargs)

    def inspect_combining(
        metas: list[_ProcMeta], *args: Any, **kwargs: Any
    ) -> list[_ProcessOutcome]:
        for meta in metas:
            if meta.harq_retr:
                columns = meta.rnk_ue * (meta.n_attempts if mode == "ir" else 1)
                assert meta.stored_sinr is not None and meta.stored_sinr.shape == (
                    meta.n_matrices,
                    columns,
                )
                assert torch.isfinite(meta.stored_sinr).all()
                retries.append(meta.n_attempts)
        outcomes = receive(metas, *args, **kwargs)
        for outcome in outcomes:
            assert torch.isfinite(outcome.harq.sinr_f).all()
        return outcomes

    def inspect_delivery(
        model: HarqModel, link: LinkState, params: SimParams, inputs: list[HarqStepInput]
    ) -> list[float]:
        identities = []
        for entry in inputs:
            identity = transmission_identity(link.harq, entry.uu, entry.cp)
            identities.append(identity)
            contract = (
                entry.ri_harq,
                entry.mcs_ue,
                entry.coded_tbs,
                entry.payload_bits,
                tuple(entry.prb_inds),
            )
            if entry.n_attempts == 0:
                originals[identity] = contract
                if mode != "off" and entry.slot == 0:
                    entry.is_harq = 1
                    forced.add(identity)
            else:
                assert contract == originals[identity]
                # Force ACK only after the real receiver has combined the retained samples.
                entry.is_harq = 0
        bits = update_harq(model, link, params, inputs)
        for identity, entry, count in zip(identities, inputs, bits, strict=True):
            if count:
                assert count == entry.payload_bits
                assert identity not in delivered
                delivered[identity] = count
            elif entry.is_harq and mode != "off":
                _assert_stored_sinr(link.harq, entry)
        return bits

    monkeypatch.setattr(engine, "run_downlink_slot", inspect_warmup)
    monkeypatch.setattr(sim, "_apply_procs", inspect_combining)
    monkeypatch.setattr(sim, "_slot_harq_update", inspect_delivery)
    result = simulation.run(verbose=False)

    assert warmup_seen == [0]
    _assert_public_result(result, delivered, dtype)
    if mode != "off":
        assert retries and forced
        assert forced <= delivered.keys()
