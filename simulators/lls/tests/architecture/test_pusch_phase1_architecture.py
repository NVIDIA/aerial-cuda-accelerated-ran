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

"""Phase-A architecture gates around the accepted PUSCH workflow."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import aerial_lls.pusch.workflow as pusch_workflow
from aerial_lls.artifacts import (
    write_pusch_fapi_core,
    write_pusch_gnb_core,
    write_pusch_ue_cuphy,
)
from aerial_lls.pusch import (
    AcceptedPuschAggregateExecution,
    AcceptedPuschPerformanceExecution,
    AcceptedPuschWorkflowAdapter,
    PreparedPuschExecution,
    PuschCaseConfig,
    PuschCasePlan,
    PuschMultiUeResult,
    PuschPerformanceResult,
    PuschPerformanceSlotResult,
    PuschRequest,
    PuschWorkflowSpec,
    performance_case_config,
)
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.runtime import (
    DeviceContext,
    DeviceRuntime,
    ExecutionPolicy,
    PlanSignature,
    PreparedPlan,
    RuntimeTelemetry,
    numerical_stage,
)
from aerial_lls.sim import RadioLinkBinding, ServingRelation, SimulationSession
from aerial_lls.sim.session import SimulationTopology
from aerial_lls.validation.compare_h5 import CompareOptions, compare_h5_files
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _config() -> PuschCaseConfig:
    return PuschCaseConfig.from_semantic_manifest(
        json.loads(
            (
                ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json"
            ).read_text()
        )
    )


def _fake_result(device: torch.device) -> SimpleNamespace:
    grid = (
        torch.arange(12, dtype=torch.float64, device=device)
        .to(torch.complex128)
        .reshape(3, 2, 2)
    )
    waveform = (
        torch.arange(8, dtype=torch.float64, device=device)
        .to(torch.complex128)
        .reshape(4, 2)
    )
    decoded = torch.tensor([1, 0, 1], dtype=torch.uint8, device=device)
    error = torch.zeros((), dtype=torch.uint8, device=device)
    transmit = SimpleNamespace(resource_grid=grid, time_waveform=waveform)
    receiver = SimpleNamespace(
        receive_grid=grid,
        decoded_transport_block=decoded,
        transport_block_error=error,
        trace={"decoded_transport_block": decoded},
    )
    return SimpleNamespace(
        payload=decoded,
        transmit=transmit,
        channel_matrix=grid,
        clean_receive_grid=grid,
        channel_noise=grid,
        raw_receive_grid=grid,
        raw_prach_grid=waveform,
        receiver=receiver,
        rng_final_offset=torch.tensor(17, dtype=torch.int64, device=device),
        physical_receive_grid=None,
    )


def test_all_gentv_cases_route_through_the_general_receiver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    assert pusch_gentv_case(7201).configs[0].receiver.pipeline == "general"
    assert pusch_gentv_case(7202).configs[0].receiver.pipeline == "general"
    general_result = object()
    monkeypatch.setattr(
        pusch_workflow,
        "receive_pusch",
        lambda *_args, **_kwargs: general_result,
    )

    plan = object.__new__(PuschCasePlan)
    plan._channel_estimator = object()
    plan._channel_estimators = (object(),)
    plan._uci_route = None
    transmit = SimpleNamespace(trace={"dmrs_sequence": object()})

    plan.config = config
    assert plan._receive(object(), transmit) is general_result


class _FakeAcceptedPlan(PreparedPlan[torch.Tensor | None, object]):
    def __init__(
        self,
        policy: ExecutionPolicy,
        context: DeviceContext,
        telemetry: RuntimeTelemetry,
    ) -> None:
        super().__init__(policy, context=context, telemetry=telemetry)
        self.calls = 0

    def _prepare(self) -> None:
        pass

    def _run(self, inputs: torch.Tensor | None) -> object:
        del inputs
        self.calls += 1
        numerical_stage("stage.ue_phy")
        numerical_stage("stage.radio_link")
        numerical_stage("stage.phy_ru")
        numerical_stage("stage.fronthaul")
        numerical_stage("stage.phy_du")
        return _fake_result(self.context.device)


def test_plan_signature_is_stable_complete_and_fail_closed() -> None:
    config = _config()
    policy = ExecutionPolicy()
    first = PlanSignature.create("pusch", config, policy)
    second = PlanSignature.create("pusch", config, policy)
    changed = PlanSignature.create(
        "pusch",
        replace(config, rnti=config.rnti + 1),
        policy,
    )
    assert first == second
    assert first.cache_key == second.cache_key
    assert first.configuration_sha256 != changed.configuration_sha256
    with pytest.raises(TypeError, match="unsupported plan-signature value"):
        PlanSignature.create("pusch", object(), policy)


def test_adapter_runs_once_reuses_session_context_and_projects_identity() -> None:
    config = _config()
    runtime = DeviceRuntime(ExecutionPolicy(), max_plan_entries=2)
    created: list[_FakeAcceptedPlan] = []

    def factory(
        _config: PuschCaseConfig,
        context: DeviceContext,
        telemetry: RuntimeTelemetry,
    ) -> _FakeAcceptedPlan:
        plan = _FakeAcceptedPlan(runtime.policy, context, telemetry)
        created.append(plan)
        return plan

    adapter = AcceptedPuschWorkflowAdapter(
        runtime,
        config,
        plan_factory=factory,  # type: ignore[arg-type]
    )
    first = adapter.run(PuschRequest(config))
    assert len(created) == 1
    assert created[0].calls == 1
    assert created[0].context is runtime.context
    assert first.numerical_executions == 1
    assert first.adapter_host_materializations == 0
    assert first.lease.valid
    receive = first.accepted.receiver.receive_grid
    assert first.stages.phy_ru.receive_grid is receive
    assert first.stages.ru_fronthaul.receive_grid is receive
    assert first.stages.transport.receive_grid is receive
    assert first.stages.du_fronthaul.receive_grid is receive
    assert first.stages.phy_du.receiver is first.accepted.receiver
    assert first.indication.decoded_transport_block is (
        first.accepted.receiver.decoded_transport_block
    )
    assert all(value.device.type == "cpu" for value in first.trace_bindings.values())

    second = adapter.run()
    assert len(created) == 1
    assert created[0].calls == 2
    assert not first.lease.valid
    with pytest.raises(RuntimeError, match="invalidated"):
        first.lease.assert_valid()
    assert second.lease.valid
    counters = runtime.telemetry.snapshot().counters
    assert counters["cache_miss_count"] == 1
    assert counters["cache_hit_count"] == 1


def test_numerical_stage_boundaries_run_in_reference_order() -> None:
    config = _config()
    runtime = DeviceRuntime(ExecutionPolicy())
    stages: list[str] = []

    def factory(
        _config: PuschCaseConfig,
        context: DeviceContext,
        telemetry: RuntimeTelemetry,
    ) -> _FakeAcceptedPlan:
        return _FakeAcceptedPlan(runtime.policy, context, telemetry)

    AcceptedPuschWorkflowAdapter(
        runtime,
        config,
        plan_factory=factory,  # type: ignore[arg-type]
        stage_hook=stages.append,
    ).run()
    assert stages == [
        "stage.ue_phy",
        "stage.radio_link",
        "stage.phy_ru",
        "stage.fronthaul",
        "stage.phy_du",
    ]


def test_multi_ue_and_performance_assembly_preserve_accepted_views() -> None:
    config = _config()
    runtime = DeviceRuntime(ExecutionPolicy())
    plan = _FakeAcceptedPlan(runtime.policy, runtime.context, runtime.telemetry)
    plan.run(None)
    first = _fake_result(runtime.context.device)
    second = _fake_result(runtime.context.device)
    multi = PuschMultiUeResult(
        users=(first, second),
        clean_receive_grid=first.clean_receive_grid,
        channel_noise=first.channel_noise,
        raw_receive_grid=first.raw_receive_grid,
        raw_prach_grid=first.raw_prach_grid,
        rng_final_offset=first.rng_final_offset,
        group_frontends=(),
    )
    multi_spec = PuschWorkflowSpec.multi_ue((config, config))
    prepared = PreparedPuschExecution(
        request=None,
        spec=multi_spec,
        signature=PlanSignature.create("multi", multi_spec, runtime.policy),
        plan=plan,  # type: ignore[arg-type]
    )
    aggregate = AcceptedPuschWorkflowAdapter.assemble(prepared, multi)
    assert isinstance(aggregate, AcceptedPuschAggregateExecution)
    assert aggregate.accepted is multi
    assert len(aggregate.slots) == 1
    assert len(aggregate.slots[0].users) == 2
    assert aggregate.slots[0].shared_receive_grid is multi.raw_receive_grid

    receiver = SimpleNamespace(
        receive_grid=first.raw_receive_grid,
        decoded_transport_block=first.payload,
        transport_block_error=torch.zeros((), dtype=torch.uint8),
    )
    performance_slot = PuschPerformanceSlotResult(
        slot_index=0,
        payload=first.payload,
        transmit=first.transmit,
        clean_receive_samples=first.clean_receive_grid,
        channel_noise=first.channel_noise,
        raw_receive_samples=first.raw_receive_grid,
        raw_receive_grid=first.raw_receive_grid,
        receiver=receiver,
        rng_final_offset=first.rng_final_offset,
    )
    scalar = torch.zeros(())
    performance = PuschPerformanceResult(
        slots=(performance_slot,),
        code_blocks=scalar,
        code_block_errors=scalar,
        transport_blocks=scalar,
        transport_block_errors=scalar,
        cber=scalar,
        tber=scalar,
        cfo_error_hz=scalar,
        timing_error_microseconds=scalar,
        sinr_measurement_db=scalar,
        post_eq_sinr_measurement_db=scalar,
        dmrs_evm_post_eq_sinr_db=scalar,
        data_evm_post_eq_sinr_db=scalar,
        sinr_error_db=scalar,
        post_eq_sinr_error_db=scalar,
        channel_estimation_nmse_db=scalar,
        csi1_bits=scalar,
        csi1_bit_errors=scalar,
        csi1_ber=scalar,
        csi2_bits=scalar,
        csi2_bit_errors=scalar,
        csi2_ber=scalar,
    )
    perf_spec = PuschWorkflowSpec.performance(config)
    prepared = PreparedPuschExecution(
        request=None,
        spec=perf_spec,
        signature=PlanSignature.create("performance", perf_spec, runtime.policy),
        plan=plan,  # type: ignore[arg-type]
    )
    projected = AcceptedPuschWorkflowAdapter.assemble(prepared, performance)
    assert isinstance(projected, AcceptedPuschPerformanceExecution)
    assert projected.accepted is performance
    assert projected.slots[0].radio_link.raw_receive_grid is (
        performance_slot.raw_receive_grid
    )
    assert projected.slots[0].transport.receive_grid is receiver.receive_grid


def _assert_same_tensor(left: torch.Tensor, right: torch.Tensor) -> None:
    assert left.shape == right.shape
    assert left.stride() == right.stride()
    assert left.dtype == right.dtype
    assert left.device == right.device
    assert torch.equal(left, right)


def _assert_h5_equal(left: Path, right: Path) -> None:
    stats, issues = compare_h5_files(
        left,
        right,
        CompareOptions(rms_rtol=0, zero_ref_atol=0, strict_dtype=True),
    )
    assert stats.failures == 0, issues


@pytest.mark.gpu
def test_gpu_adapter_preserves_tensors_artifacts_rng_and_device_contract(
    tmp_path: Path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = _config()
    policy = ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64")

    direct = PuschCasePlan(config, policy).run(None)
    topology = SimulationTopology(
        gnb_id="site-a",
        du_id="du-alpha",
        cell_id="sector-west",
        radio_unit_id="radio-head-9",
        ue_ids=("terminal-blue",),
        serving_relations=(ServingRelation("terminal-blue", "sector-west"),),
        radio_links=(
            RadioLinkBinding(
                link_id="uplink-blue",
                ue_id="terminal-blue",
                cell_id="sector-west",
                radio_unit_id="radio-head-9",
            ),
        ),
    )
    session = SimulationSession(policy, topology=topology, device_timing=True)
    runtime = session.device_runtime
    runtime.reset_peak_memory_stats()
    execution = session.run_pusch(config)
    adapted = execution.accepted

    pairs = (
        (direct.payload, adapted.payload),
        (direct.transmit.resource_grid, adapted.transmit.resource_grid),
        (direct.transmit.time_waveform, adapted.transmit.time_waveform),
        (direct.channel_matrix, adapted.channel_matrix),
        (direct.clean_receive_grid, adapted.clean_receive_grid),
        (direct.channel_noise, adapted.channel_noise),
        (direct.raw_receive_grid, adapted.raw_receive_grid),
        (direct.raw_prach_grid, adapted.raw_prach_grid),
        (direct.receiver.receive_grid, adapted.receiver.receive_grid),
        (
            direct.receiver.decoded_transport_block,
            adapted.receiver.decoded_transport_block,
        ),
        (
            direct.receiver.transport_block_error,
            adapted.receiver.transport_block_error,
        ),
        (direct.rng_final_offset, adapted.rng_final_offset),
    )
    for left, right in pairs:
        _assert_same_tensor(left, right)

    # Every adapter seam points at an existing accepted tensor. No new signal
    # tensor or host materialization is introduced by assemble().
    assert execution.stages.ue_high_phy.resource_grid.data_ptr() == (
        adapted.transmit.resource_grid.data_ptr()
    )
    receive_pointer = adapted.receiver.receive_grid.data_ptr()
    assert {
        execution.stages.phy_ru.receive_grid.data_ptr(),
        execution.stages.ru_fronthaul.receive_grid.data_ptr(),
        execution.stages.transport.receive_grid.data_ptr(),
        execution.stages.du_fronthaul.receive_grid.data_ptr(),
    } == {receive_pointer}
    assert execution.adapter_host_materializations == 0
    assert {tensor.device.type for tensor in execution.trace_bindings.values()} == {
        "cuda"
    }

    direct_paths = (
        write_pusch_ue_cuphy(
            destination=tmp_path / "direct_ue.h5",
            config=config,
            payload=direct.payload,
            result=direct.transmit,
        ),
        write_pusch_gnb_core(tmp_path / "direct_gnb.h5", config, direct),
        write_pusch_fapi_core(tmp_path / "direct_fapi.h5", config, direct),
    )
    adapted_paths = (
        write_pusch_ue_cuphy(
            destination=tmp_path / "adapted_ue.h5",
            config=config,
            payload=adapted.payload,
            result=adapted.transmit,
        ),
        write_pusch_gnb_core(tmp_path / "adapted_gnb.h5", config, adapted),
        write_pusch_fapi_core(tmp_path / "adapted_fapi.h5", config, adapted),
    )
    for direct_path, adapted_path in zip(direct_paths, adapted_paths, strict=True):
        _assert_h5_equal(direct_path, adapted_path)

    telemetry = runtime.telemetry.snapshot()
    assert telemetry.timings_seconds["pusch.tx_seconds"] > 0
    assert telemetry.timings_seconds["pusch.link_seconds"] > 0
    assert telemetry.timings_seconds["pusch.rx_seconds"] > 0
    assert telemetry.counters["device_timing_synchronization_count"] == 3
    assert telemetry.counters["slot_transaction_commit_count"] == 1
    assert telemetry.counters["checkpoint.stage.ue_phy"] == 1
    assert telemetry.counters["checkpoint.stage.radio_link"] == 1
    assert telemetry.counters["checkpoint.stage.phy_ru"] == 1
    assert telemetry.counters["checkpoint.stage.fronthaul"] == 1
    assert telemetry.counters["checkpoint.stage.phy_du"] == 1
    assert session.rng_state.offset == int(adapted.rng_final_offset.item())
    assert session.last_rng_trace
    assert any(event.site == "pusch.payload" for event in session.last_rng_trace)
    assert any(event.site == "channel.awgn.noise" for event in session.last_rng_trace)
    control = session.last_slot_control
    assert control is not None
    assert len(control.grants) == len(control.requests) == 1
    assert control.grants[0].allocation_id == control.requests[0].request_id
    assert control.grants[0].entities == control.requests[0].entities
    assert control.grants[0].entities.ue_id == "terminal-blue"
    assert session.pusch_state.ue_macs[0].ue_id == "terminal-blue"
    assert len(session.last_fapi_indications) == 1
    assert session.last_fapi_indications[0].rx_data is (
        adapted.receiver.decoded_transport_block
    )
    command = session.last_phy_du_command
    phy_result = session.last_phy_du_result
    assert command is not None and phy_result is not None
    assert command.commands[0].configuration is config
    assert phy_result.results[0].rx_data is (adapted.receiver.decoded_transport_block)
    assert session.last_fapi_indication_bundle.command_id == command.command_id
    assert session.entities.dus[0].mac.state.version == 1
    assert session.entities.ues[0].mac.state.version == 1
    component_key = execution.signature.cache_key
    assert session.entities.ues[0].high_phy.resolve(component_key) is not None
    assert session.entities.ues[0].low_phy.resolve(component_key) is not None
    assert session.entities.radio_links[0].pipeline.resolve(component_key) is not None
    assert session.entities.radio_units[0].phy_ru.resolve(component_key) is not None
    assert session.entities.radio_units[0].fronthaul.resolve(component_key) is not None
    assert (
        session.entities.fronthaul_associations[0].transport.resolve(component_key)
        is not None
    )
    assert session.entities.dus[0].fronthaul.resolve(component_key) is not None
    assert session.entities.dus[0].phy_du.resolve(component_key) is not None
    assert session.entities.ues[0].high_phy.invocation_count("transmit") == 1
    assert session.entities.ues[0].low_phy.invocation_count("transmit") == 1
    assert session.entities.radio_links[0].pipeline.invocation_count("propagate") == 1
    assert session.entities.radio_units[0].phy_ru.invocation_count("receive") == 1
    assert session.entities.radio_units[0].fronthaul.invocation_count("project") == 1
    assert (
        session.entities.fronthaul_associations[0].transport.invocation_count(
            "transfer"
        )
        == 1
    )
    assert session.entities.dus[0].fronthaul.invocation_count("project") == 1
    assert session.entities.dus[0].phy_du.invocation_count("receive") == 1
    assert session.entities.dus[0].phy_du.state("pusch") is (session.pusch_state.phy_du)
    assert runtime.memory_snapshot().peak_allocated_bytes > 0
    session.close()


@pytest.mark.gpu
def test_gpu_every_runtime_owner_failure_restores_rng_and_session_state() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = _config()
    policy = ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64")
    failure_point: str | None = None

    def inject(point: str) -> None:
        if point == failure_point:
            raise RuntimeError(f"injected runtime-owner failure at {point}")

    session = SimulationSession(policy, failure_injector=inject)
    owner_boundaries = (
        "owner.ue-high-phy.transmit",
        "owner.ue-low-phy.transmit",
        "owner.radio-link.propagate",
        "owner.phy-ru.receive",
        "owner.ru-fronthaul-endpoint.project",
        "owner.logical-fronthaul-transport.transfer",
        "owner.du-fronthaul-endpoint.project",
        "owner.phy-du.receive",
    )
    for failure_point in owner_boundaries:
        before = session.state_versions
        with pytest.raises(RuntimeError, match="runtime-owner failure"):
            session.run_pusch(config)
        assert session.state_versions == before
        assert session.rng_state == session.rng_state.__class__()
        assert not session.results.records
        assert session.entities.dus[0].mac.state.version == 0
        assert session.entities.ues[0].mac.state.version == 0
        assert session.last_slot_control is None

    failure_point = None
    execution = session.run_pusch(config)
    assert session.rng_state.offset == int(execution.accepted.rng_final_offset.item())
    telemetry = session.device_runtime.telemetry.snapshot().counters
    assert telemetry["slot_transaction_abort_count"] == len(owner_boundaries)
    assert telemetry["slot_transaction_commit_count"] == 1
    session.close()


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("case_id", "logical_slots"),
    ((7326, 2), (7897, 4)),
)
def test_gpu_dynamic_multi_ue_workflows_enter_runtime_owners_before_execution(
    case_id: int,
    logical_slots: int,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    case = pusch_gentv_case(case_id)
    policy = ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64")
    session = SimulationSession(policy, ue_count=2)
    execution = session.run_pusch(case.workflow)
    assert len(execution.accepted.slots) == logical_slots
    assert all(
        ue.high_phy.invocation_count("transmit") == logical_slots
        for ue in session.entities.ues
    )
    assert (
        session.entities.radio_units[0].phy_ru.invocation_count("receive")
        == logical_slots
    )
    assert session.entities.dus[0].phy_du.invocation_count("receive") == logical_slots
    assert session.entities.dus[0].mac.state.version == 1
    assert all(ue.mac.state.version == 1 for ue in session.entities.ues)
    session.close()


@pytest.mark.gpu
def test_gpu_fast_performance_replay_uses_owned_components_and_state() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = performance_case_config(7001)
    policy = ExecutionPolicy(device="cuda:0", fidelity="fast", precision="fp32")
    session = SimulationSession(policy)
    workflow = PuschWorkflowSpec.performance(config)
    first = session.run_pusch(workflow).accepted
    second = session.run_pusch(workflow).accepted
    expected_slots = workflow.logical_slot_count * 2
    owners = (
        session.entities.ues[0].high_phy,
        session.entities.ues[0].low_phy,
        session.entities.radio_links[0].pipeline,
        session.entities.radio_units[0].phy_ru,
        session.entities.radio_units[0].fronthaul,
        session.entities.fronthaul_associations[0].transport,
        session.entities.dus[0].fronthaul,
        session.entities.dus[0].phy_du,
    )
    assert all(owner.invocation_count("execute") == expected_slots for owner in owners)
    assert first.transport_blocks.item() == second.transport_blocks.item()
    assert session.pusch_state.version == 2
    assert len(session.pusch_state.fading) == 1
    session.close()
