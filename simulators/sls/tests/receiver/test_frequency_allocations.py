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

"""Dynamic PRB extents select the correct precoder and interference samples."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import Scheduler
from aerial_sls.feedback.process import FeedbackProcess
from aerial_sls.harq import harq_model_from_params
from aerial_sls.receiver import receive_batch
from aerial_sls.receiver.frequency import frequency_precoder, instance_precoders
from aerial_sls.receiver.pass1_batch import collect_slot_pass1_batched
from aerial_sls.receiver.receive_batch import (
    _apply_procs,
    _batch_all_mmse,
    _collect_ue_pass1,
    _make_slot_prefetch,
)
from aerial_sls.scheduler.baseline.config import BaselineParameters
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler
from aerial_sls.sim_params import SimParams
from aerial_sls.state import PF_AVERAGE_FLOOR, FrequencyInstance, LinkState, init_link_state

COMPLEX = torch.complex64
REAL = torch.float32


@pytest.mark.parametrize("samples_per_prb", [1, 12])
@pytest.mark.parametrize("prb_resolved", [False, True])
def test_serving_and_interference_precoders_share_frequency_mapping(
    samples_per_prb: int, prb_resolved: bool
) -> None:
    precoder = torch.arange(12, dtype=REAL).reshape(2, 2, 3).to(COMPLEX)
    if not prb_resolved:
        precoder = precoder[0]
    instance = FrequencyInstance(0, 8, 2, precoder)
    serving = instance_precoders(
        instance,
        torch.tensor([4, -1, 7]),
        torch.tensor([1, 0, 2]),
        samples_per_prb=samples_per_prb,
    )
    interference = frequency_precoder(instance, samples_per_prb)
    expected = precoder
    if prb_resolved:
        expected = torch.stack([precoder[prb] for prb in range(2) for _ in range(samples_per_prb)])

    torch.testing.assert_close(interference, expected)
    torch.testing.assert_close(serving[..., :1, 0], expected[..., :1])
    torch.testing.assert_close(serving[..., :, 2], expected[..., 1:])
    assert not bool(serving[..., :, 1].any())
    assert not bool(serving[..., 1, 0].any())


def _fixture(
    granularity: str, *, rbs_per_prbg: int = 16
) -> tuple[SimParams, LinkState, dict[int, tuple[int, torch.Tensor]]]:
    p = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False)
    p.scheduler = Scheduler(algorithm="baseline", max_total_ues=4)
    p.num_tx = p.num_antenna_ports_report = p.num_rx = 2
    p.freq_granularity = granularity
    p.rbs_per_prbg = rbs_per_prbg
    samples = {"prbg": 16 // rbs_per_prbg, "prb": 16, "subcarrier": 192}[granularity]
    p.freq_samples_per_prbg = samples
    p.total_res = 17 * samples
    p.subcarrier_inds = torch.arange(p.total_res)
    p.noise_floor_sc = 1.0
    link = init_link_state(p, "dl")
    schedule = link.schedule
    schedule.served_ues[0, 0, 0] = 0
    schedule.served_processes[0, 0, 0] = 0
    schedule.rank[0, 0, 0, 0] = 1
    schedule.mcs[0, 0, 0, 0] = 6
    schedule.tbs[0, 0, 0, 0] = 100
    assert schedule.payload_bits is not None
    schedule.payload_bits[0, 0, 0, 0] = 80
    assert schedule.prb_start is not None
    schedule.prb_start[0, 0] = 8
    assert schedule.prb_length is not None
    schedule.prb_length[0, 0] = 32
    first = torch.tensor([[1], [0]], dtype=COMPLEX)
    second = torch.tensor([[0], [1]], dtype=COMPLEX)
    assert schedule.frequency_instances is not None
    schedule.frequency_instances[0] = [
        FrequencyInstance(0, 8, 8, first),
        FrequencyInstance(0, 16, 16, second),
        FrequencyInstance(0, 32, 8, first),
    ]
    schedule.served_ues[1, 0, 0] = 1
    schedule.served_processes[1, 0, 0] = 0
    schedule.rank[1, 0, 0, 0] = 1
    schedule.prb_start[1, 0] = 12
    schedule.prb_length[1, 0] = 20
    schedule.frequency_instances[1] = [FrequencyInstance(0, 12, 20, 2 * first)]
    channel = torch.eye(2, dtype=COMPLEX).expand(p.num_cells, p.total_res, 2, 2).clone()
    channel[0, :, 1, 1] = 3
    return p, link, {0: (0, channel)}


@pytest.mark.parametrize("granularity", ["prb", "prbg", "subcarrier"])
def test_cross_boundary_allocation_selects_beams_and_masks_idle_interference(
    granularity: str,
) -> None:
    """Apply the selected beams only within occupied physical frequencies."""
    p, link, cache = _fixture(granularity)
    serving = torch.zeros(p.num_ues, dtype=torch.long)
    channels, covariances, metadata, _ = _collect_ue_pass1(
        1,
        p,
        link,
        serving,
        torch.zeros(p.num_cells, dtype=REAL),
        0,
        0,
        0,
        torch.tensor([1]),
        channel_cache=cache,
    )
    samples = 12 if granularity == "subcarrier" else 1
    assert [block.shape[0] for block in channels] == [8 * samples, 16 * samples, 8 * samples]
    expected = torch.zeros(32 * samples, 2, 1, dtype=COMPLEX)
    expected[: 8 * samples, 0, 0] = 1
    expected[8 * samples : 24 * samples, 1, 0] = 3
    expected[24 * samples :, 0, 0] = 1
    torch.testing.assert_close(torch.cat(channels), expected)
    expected_cov = torch.eye(2, dtype=torch.complex128).expand(32 * samples, 2, 2).clone()
    expected_cov[4 * samples : 24 * samples, 0, 0] += 4
    torch.testing.assert_close(torch.cat(covariances), expected_cov)
    (meta,) = metadata
    assert meta.n_matrices == 32 * samples
    assert meta.physical_prbs == 32
    assert meta.prb_inds == [0]
    assert meta.payload_bits == 80
    assert meta.coded_tbs == 100

    (outcome,) = _apply_procs(
        metadata,
        _batch_all_mmse(channels, covariances, 2),
        p,
        harq_model_from_params(p.harq),
        rand_draws=torch.ones(1),
    )
    assert outcome.harq.is_harq == 0
    assert outcome.harq.payload_bits == 80
    assert outcome.harq.coded_tbs == 100


@pytest.mark.parametrize("rbs_per_prbg", [1, 4, 16])
@pytest.mark.parametrize("prb_start", [14, 264])
def test_prbg_sample_width_preserves_physical_frequencies(
    monkeypatch: pytest.MonkeyPatch, rbs_per_prbg: int, prb_start: int
) -> None:
    """Preserve physical frequency positions when PRBG samples span several PRBs."""
    p, link, cache = _fixture("prbg", rbs_per_prbg=rbs_per_prbg)
    channel = cache[0][1]
    channel[:, :, 0, 0] = torch.arange(1, p.total_res + 1, dtype=REAL)
    beam = torch.tensor([[1], [0]], dtype=COMPLEX)
    prb_stop = prb_start + 8
    for cell, start, length, precoder in (
        (0, prb_start, 8, beam),
        (1, prb_start + 2, 4, 2 * beam),
    ):
        assert link.schedule.prb_start is not None
        link.schedule.prb_start[cell, 0] = start
        assert link.schedule.prb_length is not None
        link.schedule.prb_length[cell, 0] = length
        assert link.schedule.frequency_instances is not None
        link.schedule.frequency_instances[cell] = [FrequencyInstance(0, start, length, precoder)]

    observed = []
    report = object()

    def capture_feedback(
        _ue: int,
        _params: SimParams,
        _loss: torch.Tensor,
        _channel: torch.Tensor,
        covariance: torch.Tensor,
        _serving: int,
        **_kwargs: Any,
    ) -> SimpleNamespace:
        observed.append(covariance.clone())
        return SimpleNamespace(persisted=lambda: report)

    monkeypatch.setattr(receive_batch, "generate_user_feedback_prbg", capture_feedback)
    channels, covariances, metadata, _ = _collect_ue_pass1(
        1,
        p,
        link,
        torch.zeros(p.num_ues, dtype=torch.long),
        torch.zeros(p.num_cells, dtype=REAL),
        0,
        0,
        0,
        torch.tensor([1]),
        channel_cache=cache,
        feedback_processes=(FeedbackProcess("csirs", 2, 1, 0, ("D",)),),
        feedback_updates={"csirs": {}},
    )

    gains = (torch.arange(prb_start, prb_stop) // rbs_per_prbg + 1).to(REAL)
    expected_channel = torch.zeros(8, 2, 1, dtype=COMPLEX)
    expected_channel[:, 0, 0] = gains
    torch.testing.assert_close(torch.cat(channels), expected_channel)

    interference = torch.zeros(272, dtype=REAL)
    interference[prb_start + 2 : prb_stop - 2] = (2 * gains[2:-2]).square()
    expected_covariance = torch.eye(2, dtype=torch.complex128).expand(8, 2, 2).clone()
    expected_covariance[:, 0, 0] += interference[prb_start:prb_stop]
    torch.testing.assert_close(torch.cat(covariances), expected_covariance)
    assert metadata[0].physical_prbs == 8

    expected_feedback = 1 + interference.reshape(17, 16).mean(dim=1) / 2
    torch.testing.assert_close(observed[0], expected_feedback)


def test_batched_entry_reuses_prefetched_schedule_and_dynamic_extents() -> None:
    p, link, cache = _fixture("prb")
    serving = torch.zeros(p.num_ues, dtype=torch.long)
    prefetch = _make_slot_prefetch(link, p, serving)
    assert prefetch.scheduled_precoders == {}

    # Meta tensors reject value reads if the receiver bypasses the CPU snapshot.
    link.schedule.served_ues = link.schedule.served_ues.to("meta")
    link.schedule.rank = link.schedule.rank.to("meta")

    channels, covariances, metadata, returned = collect_slot_pass1_batched(
        1,
        p,
        link,
        serving,
        torch.zeros(p.num_cells, p.num_ues, dtype=REAL),
        0,
        [0],
        [0],
        [torch.tensor([1])] * p.num_ues,
        cache,
        prefetch,
    )
    assert returned is link
    assert [block.shape[0] for block in channels] == [8, 16, 8]
    assert len(covariances) == 3
    assert metadata[0].physical_prbs == 32


@pytest.mark.parametrize("nack", [False, True])
def test_padding_never_contributes_to_delivery_or_the_pf_average(
    monkeypatch: pytest.MonkeyPatch, nack: bool
) -> None:
    p, link, cache = _fixture("prb")
    p.harq = replace(p.harq, mode="off")
    harq = harq_model_from_params(p.harq)
    channels, covariances, metadata, _ = _collect_ue_pass1(
        1,
        p,
        link,
        torch.zeros(p.num_ues, dtype=torch.long),
        torch.zeros(p.num_cells, dtype=REAL),
        0,
        0,
        0,
        torch.tensor([1]),
        channel_cache=cache,
    )
    monkeypatch.setattr(receive_batch, "eesm_rx", lambda *args, **kwargs: 0.5)
    (outcome,) = _apply_procs(
        metadata,
        _batch_all_mmse(channels, covariances, 2),
        p,
        harq,
        rand_draws=torch.tensor([0.0 if nack else 1.0]),
    )
    (bits,) = harq.step(link.harq, [outcome.harq], retx_delay=1, max_retrans=0)
    delivered = torch.zeros(p.num_ues, dtype=REAL)
    delivered[0] = bits
    BaselinePfScheduler().observe_delivered_tbs(p, link, delivered, 0)

    assert float(link.schedule.tbs[0, 0, 0, 0]) == 100
    assert link.schedule.payload_bits is not None
    assert float(link.schedule.payload_bits[0, 0, 0, 0]) == 80
    assert bits == (0 if nack else 80)
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    assert float(link.pf_average_tbs[0]) == pytest.approx(
        max(bits / p.scheduler.parameters.pf_window_slots, PF_AVERAGE_FLOOR)
    )


def test_prbg_channel_feedback_averages_partial_bin_interference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p, link, cache = _fixture("prbg")
    observed = []
    report = object()

    def capture_feedback(
        _ue: int,
        _params: SimParams,
        _loss: torch.Tensor,
        _channel: torch.Tensor,
        covariance: torch.Tensor,
        _serving: int,
        **_kwargs: Any,
    ) -> SimpleNamespace:
        observed.append(covariance.clone())
        return SimpleNamespace(persisted=lambda: report)

    monkeypatch.setattr(receive_batch, "generate_user_feedback_prbg", capture_feedback)
    updates = {"csirs": {}}
    _collect_ue_pass1(
        1,
        p,
        link,
        torch.zeros(p.num_ues, dtype=torch.long),
        torch.zeros(p.num_cells, dtype=REAL),
        0,
        0,
        0,
        torch.tensor([1]),
        channel_cache=cache,
        feedback_processes=(FeedbackProcess("csirs", 2, 1, 0, ("D",)),),
        feedback_updates=updates,
    )

    expected = torch.ones(17, dtype=REAL)
    expected[:2] = torch.tensor([1.5, 3.0], dtype=REAL)
    torch.testing.assert_close(observed[0], expected)
    assert updates == {"csirs": {0: report}}


@pytest.mark.parametrize("granularity", ["subcarrier", "prb", "prbg"])
def test_prb_precoders_preserve_serving_and_intra_and_intercell_interference(
    granularity: str,
) -> None:
    """Use each physical PRB's precoder for desired and interfering channels."""
    p, link, cache = _fixture(granularity)
    schedule = link.schedule
    angles = torch.arange(32, dtype=REAL) * 0.17
    own = torch.stack((angles.cos(), angles.sin()), dim=-1).to(COMPLEX)
    peer = torch.stack((-angles.sin(), angles.cos()), dim=-1).to(COMPLEX)
    beams = torch.stack((own, peer), dim=-1) / 2**0.5
    schedule.served_ues[0, 1, 0] = 2
    schedule.served_processes[0, 1, 0] = 0
    schedule.rank[0, 0, 1, 0] = 1
    assert schedule.frequency_instances is not None
    schedule.frequency_instances[0] = [
        FrequencyInstance(0, 8, 8, beams[:8]),
        FrequencyInstance(0, 16, 16, beams[8:24]),
        FrequencyInstance(0, 32, 8, beams[24:]),
    ]
    other_beams = 2 * own[4:24, :, None]
    schedule.frequency_instances[1] = [FrequencyInstance(0, 12, 20, other_beams)]
    channels, covariances, metadata, _ = _collect_ue_pass1(
        1,
        p,
        link,
        torch.zeros(p.num_ues, dtype=torch.long),
        torch.zeros(p.num_cells, dtype=REAL),
        0,
        0,
        0,
        torch.tensor([1]),
        channel_cache=cache,
    )
    samples = 12 if granularity == "subcarrier" else 1
    serving = torch.diag(torch.tensor([1.0, 3.0], dtype=COMPLEX))
    own_channel = serving @ beams[..., :1]
    interfering = serving @ beams[..., 1:]
    interfering = interfering.to(torch.complex128)
    other_beams = other_beams.to(torch.complex128)
    expected_cov = torch.eye(2, dtype=torch.complex128) + interfering @ interfering.mH
    expected_cov[4:24] += other_beams @ other_beams.mH
    torch.testing.assert_close(torch.cat(channels), own_channel.repeat_interleave(samples, dim=0))
    torch.testing.assert_close(
        torch.cat(covariances), expected_cov.repeat_interleave(samples, dim=0)
    )
    assert len(metadata) == 1 and metadata[0].physical_prbs == 32
    assert metadata[0].prb_inds == [0]
