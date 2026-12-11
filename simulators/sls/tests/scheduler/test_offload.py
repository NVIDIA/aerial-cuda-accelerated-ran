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

"""Host scheduler transfers must preserve PHY contents with bounded copy calls."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields, replace
from typing import Any, NoReturn

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.harq.outcome import HarqOutcome
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.phy.parameters import build_phy_params
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler import offload
from aerial_sls.state import HarqState, LinkState, TrafficState, init_link_state
from aerial_sls.traffic import ArrivalSchedule, FileArrival, detect_active_ues
from aerial_sls.traffic.payload import FilePayloadState


def test_every_offload_state_field_has_an_explicit_policy() -> None:
    committed_harq = set(offload._SCHEDULER_HARQ_FIELDS)
    assert {field.name for field in fields(HarqState)} == committed_harq | {
        "num_attempts",  # Copied scheduler input; receive processing owns updates.
        "sinr_buffer",
        "sinr_rows",
        "sinr_cols",
        "ack_nack",  # Empty receiver buffers.
    }
    assert {field.name for field in fields(TrafficState)} == {
        "active_mask",  # Copied scheduler input.
        "file_size_remaining",  # Copied and committed scheduler output.
        "file_queues",  # Payload assignment workspace or copied legacy backlog.
        "arrival_slot",  # Empty receiver-owned buffer.
    }
    assert {field.name for field in fields(LinkState)} == {
        "harq",
        "traffic",
        "schedule",  # Independently staged nested state.
        "tx_precoder",
        "pf_average_tbs",  # Copied and committed scheduler outputs.
        "olla_offsets",  # Copied scheduler input.
        "pf_delivered_window",  # Excluded PF history.
        "direction",
        "pf_window_last_slot",  # Retained immutable metadata.
    }


def test_scheduler_staging_copies_all_mutable_inputs_without_aliases() -> None:
    params = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    link = init_link_state(params, "dl")
    staged = offload._stage_scheduler_link(link)
    for live, workspace, excluded in (
        (link, staged, {"pf_delivered_window"}),
        (link.harq, staged.harq, {"sinr_buffer", "sinr_rows", "sinr_cols", "ack_nack"}),
        (link.traffic, staged.traffic, {"arrival_slot"}),
        (link.schedule, staged.schedule, set()),
    ):
        assert workspace is not live
        for field in fields(live):
            if field.name in excluded:
                continue
            original = getattr(live, field.name)
            actual = getattr(workspace, field.name)
            if isinstance(original, torch.Tensor):
                assert actual is not original
                assert actual.device.type == "cpu"
                torch.testing.assert_close(actual, original, rtol=0, atol=0)
                actual.fill_(0)
                original.fill_(1)
                assert not torch.equal(actual, original) or not original.numel()


def test_inactive_staged_traffic_refresh_does_not_access_receiver_arrival_slots() -> None:
    params = sim_params(
        num_tiers=0, num_ues_cell=1, traffic_model=1, build_codebook=False, build_phy=False
    )
    link = init_link_state(params, "dl")
    arrival_slots = link.traffic.arrival_slot.clone()
    staged = offload._stage_scheduler_link(link)
    staged.traffic.active_mask[0] = True
    staged.traffic.file_size_remaining[0] = 100

    staged.traffic._refresh_payload_view(0)

    assert staged.traffic.file_size_remaining[0] == 0
    assert not staged.traffic.active_mask[0]
    assert staged.traffic.arrival_slot.numel() == 0
    torch.testing.assert_close(link.traffic.arrival_slot, arrival_slots, rtol=0, atol=0)


@pytest.mark.parametrize("completed", [0, 1000])
def test_payload_staging_never_copies_or_traverses_completed_history(
    monkeypatch: pytest.MonkeyPatch, completed: int
) -> None:
    params = sim_params(
        num_tiers=0, num_ues_cell=1, traffic_model=1, build_codebook=False, build_phy=False
    )
    link = init_link_state(params, "dl")
    owner = link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    arrivals = ArrivalSchedule(
        tuple(FileArrival(i, 0, 0, 0, 8, available_slot=0) for i in range(completed + 1)),
        params.num_slots,
    )
    detect_active_ues(link.traffic, params, 0, arrivals)
    for slot in range(completed):
        identity = HarqTransmissionId(0, 0, slot)
        owner.commit(identity, owner.select_payload(0, 8))
        owner.resolve(HarqOutcome(identity, "ack", slot, 8))
    retained = HarqTransmissionId(0, 1, completed)
    owner.commit(retained, owner.select_payload(0, 2))

    class History(dict):
        reads = 0

        def get(self, key: Any, default: Any | None = None) -> Any:
            self.reads += 1
            return super().get(key, default)

        def __getitem__(self, key: Any) -> Any:
            self.reads += 1
            return super().__getitem__(key)

        def forbidden(self, *args: Any, **kwargs: Any) -> NoReturn:
            pytest.fail("scheduler staging must not copy or traverse ledger history")

        __iter__ = keys = values = items = copy = __deepcopy__ = forbidden

    for name in ("_files", "_transmissions", "_processes"):
        setattr(owner, name, History(getattr(owner, name)))
    monkeypatch.setattr(FilePayloadState, "__deepcopy__", History.forbidden, raising=False)
    staged = offload._stage_scheduler_link(link)
    workspace = staged.traffic.payload_state
    assert workspace is not None
    workspace.commit(retained, workspace.payload_for(retained))
    for process, size in ((0, 3), (2, 3)):
        identity = HarqTransmissionId(0, process, completed + 1)
        staged.traffic.commit_payload(identity, workspace.select_payload(0, size))
    assert owner.queued_bits(0) == 6
    assert workspace.queued_bits(0) == 0
    offload._commit_scheduler_workspace(link, staged, torch.device("cpu"))
    assert link.traffic.payload_state is owner
    assert owner.queued_bits(0) == 0
    assert owner.in_flight_bits(0) == 8
    assert owner.file_progress(completed).in_flight_bits == 8
    assert len(owner._transmissions) == 3
    assert (
        sum(getattr(owner, name).reads for name in ("_files", "_transmissions", "_processes")) < 30
    )


def test_output_transfer_failure_does_not_publish_payload_or_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = sim_params(
        num_tiers=0, num_ues_cell=1, traffic_model=1, build_codebook=False, build_phy=False
    )
    link = init_link_state(params, "dl")
    detect_active_ues(
        link.traffic,
        params,
        0,
        ArrivalSchedule((FileArrival(0, 0, 0, 0, 64, available_slot=0),), params.num_slots),
    )
    owner = link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    old = HarqTransmissionId(0, 0, 0)
    old_payload = owner.select_payload(0, 8)
    link.traffic.commit_payload(old, old_payload)
    owner.resolve(HarqOutcome(old, "ack", 0, 8))
    before = owner.balance()
    original_schedule = link.schedule.served_ues.clone()
    staged = offload._stage_scheduler_link(link)
    staged.schedule.served_ues.fill_(0)
    identity = HarqTransmissionId(0, 0, 1)
    assert staged.traffic.payload_state is not None
    staged.traffic.commit_payload(identity, staged.traffic.payload_state.select_payload(0, 24))
    transfer = offload.move_tensors_to_device

    def fail_precoder(obj: Any, device: torch.device) -> Any:
        if obj is staged.tx_precoder:
            raise RuntimeError("output transfer failed")
        return transfer(obj, device)

    monkeypatch.setattr(offload, "move_tensors_to_device", fail_precoder)
    with pytest.raises(RuntimeError, match="output transfer failed"):
        offload._commit_scheduler_workspace(link, staged, torch.device("cpu"))
    assert link.traffic.payload_state is owner
    assert owner.balance() == before
    assert link.traffic.file_size_remaining[0] == 56
    assert owner.payload_for(old) is old_payload
    assert set(owner._transmissions) == {old}
    torch.testing.assert_close(link.schedule.served_ues, original_schedule, rtol=0, atol=0)
    with pytest.raises(KeyError):
        owner.payload_for(identity)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "source_device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
        ),
    ],
)
def test_phy_offload_transfers_each_tensor_field_once(
    dtype: torch.dtype, source_device: str
) -> None:
    runtime = RuntimeContext(device=source_device, dtype=dtype)
    phy = build_phy_params(runtime=runtime)
    tensor_fields = [
        field for field in fields(phy) if isinstance(getattr(phy, field.name), torch.Tensor)
    ]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        host_phy = offload._move_phy_to_cpu(phy)

    transfers = sum(event.count for event in profile.key_averages() if event.key == "aten::to")
    assert transfers <= len(tensor_fields)
    for field in tensor_fields:
        actual = getattr(host_phy, field.name)
        expected = getattr(phy, field.name).cpu()
        assert actual.device.type == "cpu"
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
    assert len(host_phy.bler_sinr) == len(phy.bler_sinr)
    for actual, expected in zip(host_phy.bler_sinr, phy.bler_sinr, strict=True):
        assert actual.device.type == "cpu"
        assert actual.dtype == dtype
        assert torch.equal(actual, expected.cpu())


def test_phy_offload_preserves_an_empty_ragged_curve_list() -> None:
    phy = replace(build_phy_params(), bler_sinr=[])
    host_phy = offload._move_phy_to_cpu(phy)
    assert host_phy.bler_sinr == []
    assert torch.equal(host_phy.bler_sinr_x, phy.bler_sinr_x)
    assert torch.equal(host_phy.bler_sinr_y, phy.bler_sinr_y)


def test_repeated_phy_offload_reuses_curve_transfer_but_refreshes_sizing_tables() -> None:
    phy = build_phy_params()
    first = offload._move_phy_to_cpu(phy)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        second = offload._move_phy_to_cpu(phy)
    bank_copies = sum(event.count for event in profile.key_averages() if event.key == "aten::cat")
    assert bank_copies == 0
    assert second.bler_sinr_x is first.bler_sinr_x
    phy.tbs[0, 0, 0] += 1
    refreshed = offload._move_phy_to_cpu(phy)
    assert torch.equal(refreshed.tbs, phy.tbs)


def test_phy_curve_host_cache_refreshes_after_source_mutation() -> None:
    phy = build_phy_params()
    x = phy.bler_sinr_x.clone()
    y = phy.bler_sinr_y.clone()
    curves = [torch.stack((x[i, :n], y[i, :n])) for i, n in enumerate(phy.bler_sinr_len)]
    phy = replace(phy, bler_sinr_x=x, bler_sinr_y=y, bler_sinr=curves)
    original = offload._move_phy_to_cpu(phy)
    x[0, 0] += 1
    changed = offload._move_phy_to_cpu(phy)
    assert changed.bler_sinr_x is not original.bler_sinr_x
    assert torch.equal(changed.bler_sinr_x, x)


def test_phy_host_copy_accepts_inference_tensors_without_version_counters() -> None:
    phy = build_phy_params()
    with torch.inference_mode():
        phy = replace(phy, bler_sinr_x=phy.bler_sinr_x.clone())
        host = offload._move_phy_to_cpu(phy)
        assert torch.equal(host.bler_sinr_x, phy.bler_sinr_x)


@pytest.mark.parametrize("raise_in_context", [False, True])
def test_phy_offload_batches_ragged_curves_without_mutating_params(
    monkeypatch: pytest.MonkeyPatch, raise_in_context: bool
) -> None:
    phy = build_phy_params()
    params = sim_params(
        num_tiers=0, num_ues_cell=1, traffic_model=1, build_codebook=False, build_phy=False
    )
    link = init_link_state(params, "dl")
    arrivals = ArrivalSchedule((FileArrival(0, 0, 0.0, 0, 64, available_slot=0),), params.num_slots)
    detect_active_ues(link.traffic, params, 0, arrivals)
    sinr_buffer = link.harq.sinr_buffer
    payload_owner = link.traffic.payload_state
    params.phy = phy
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    params.runtime = RuntimeContext(device="cuda")
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *args, **kwargs: self.clone() if kwargs.get("copy") else self,
    )
    host_phy = None
    failure = (
        pytest.raises(RuntimeError, match="scheduler failed") if raise_in_context else nullcontext()
    )
    with failure, offload.cpu_offloaded_scheduler(link, params) as (staged_link, staged_p):
        host_phy = staged_p.phy
        assert params.phy is phy
        assert params.runtime.device is not None
        assert torch.device(params.runtime.device).type == "cuda"
        assert staged_link.harq.sinr_buffer.numel() == 0
        assert staged_link.traffic.payload_state is not None
        selection = staged_link.traffic.payload_state.select_payload(0, 24)
        staged_link.traffic.commit_payload(HarqTransmissionId(0, 0, 0), selection)
        assert staged_link.traffic.payload_state.in_flight_bits(0) == 24
        assert staged_link.traffic.payload_state.queued_bits(0) == 40
        assert link.traffic.file_queues is not None
        assert link.traffic.file_queues.queued_bits(0) == 64
        assert link.traffic.payload_state is not None
        assert link.traffic.payload_state.in_flight_bits(0) == 0
        assert link.traffic.file_size_remaining[0] == 64
        if raise_in_context:
            raise RuntimeError("scheduler failed")

    expected_bits = 64 if raise_in_context else 40
    assert link.traffic.payload_state is payload_owner
    assert isinstance(link.traffic.file_queues, FilePayloadState)
    assert link.traffic.file_queues.pending_files(0) == ((arrivals.events[0], expected_bits),)
    assert link.traffic.file_size_remaining[0] == expected_bits
    assert link.traffic.payload_state is not None
    assert link.traffic.payload_state.in_flight_bits(0) == 64 - expected_bits
    assert params.phy is phy
    assert link.harq.sinr_buffer is sinr_buffer
    assert host_phy is not None
    assert len(host_phy.bler_sinr) == len(phy.bler_sinr)
    assert torch.equal(host_phy.bler_sinr_x, phy.bler_sinr_x)
    assert torch.equal(host_phy.bler_sinr_y, phy.bler_sinr_y)
    for host_curve, original in zip(host_phy.bler_sinr, phy.bler_sinr, strict=True):
        assert host_curve.device.type == "cpu"
        assert torch.equal(host_curve, original)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("raise_in_context", [False, True])
def test_cuda_phy_offload_preserves_values_devices_and_exception_restoration(
    dtype: torch.dtype, raise_in_context: bool
) -> None:
    reference = build_phy_params(runtime=RuntimeContext(device="cpu", dtype=dtype))
    runtime = RuntimeContext(device="cuda", dtype=dtype)
    params = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bw_dl_mhz=20,
        build_codebook=False,
        build_phy=False,
        runtime=runtime,
    )
    params.phy = build_phy_params(runtime=runtime)
    gpu_phy = params.phy
    link = init_link_state(params, "dl")
    sinr_buffer = link.harq.sinr_buffer
    failure = (
        pytest.raises(RuntimeError, match="scheduler failed") if raise_in_context else nullcontext()
    )
    with failure, offload.cpu_offloaded_scheduler(link, params) as (staged_link, staged_p):
        assert staged_p.runtime.device is not None
        assert torch.device(staged_p.runtime.device).type == "cpu"
        assert params.runtime is runtime
        assert staged_link.schedule.served_ues.device.type == "cpu"
        assert staged_link.harq.sinr_buffer.numel() == 0
        for field in fields(reference):
            value = getattr(staged_p.phy, field.name)
            expected = getattr(reference, field.name)
            if isinstance(value, torch.Tensor):
                assert value.device.type == "cpu"
                assert value.dtype == expected.dtype
                assert torch.equal(value, expected)
        assert staged_p.phy is not None
        for actual, expected in zip(staged_p.phy.bler_sinr, reference.bler_sinr, strict=True):
            assert actual.device.type == "cpu"
            assert torch.equal(actual, expected)
        if raise_in_context:
            raise RuntimeError("scheduler failed")
    assert params.runtime.device is not None
    assert torch.device(params.runtime.device).type == "cuda"
    assert params.phy is gpu_phy
    assert all(curve.device.type == "cuda" for curve in gpu_phy.bler_sinr)
    assert link.schedule.served_ues.device.type == "cuda"
    assert link.harq.sinr_buffer is sinr_buffer
    assert link.harq.sinr_buffer.device.type == "cuda"
    gpu_phy.tbs[0, 0, 0] += 1
    gpu_phy.beta_values[0] += 1
    with offload.cpu_offloaded_scheduler(link, params) as (_, staged_p):
        assert staged_p.phy is not None
        assert staged_p.phy.tbs[0, 0, 0].item() == gpu_phy.tbs[0, 0, 0].item()
        assert staged_p.phy.beta_values[0].item() == gpu_phy.beta_values[0].item()
    assert params.phy is gpu_phy
