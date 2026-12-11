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

"""Executable contracts for the software-architecture improvement plan."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from dataclasses import FrozenInstanceError, dataclass
from dataclasses import replace as dataclass_replace
from pathlib import Path
from threading import Event

import pytest
import torch

from aerial_lls.regression.gentv_runner import (
    GentvCampaignRunner,
    GentvObservationSubmission,
)
from aerial_lls.runtime import (
    AcceptedResultPipeline,
    Block1Resolver,
    Block1SourceKind,
    CallableObservationConsumer,
    ChannelContributionSpec,
    CompletionToken,
    CompositeSlotSpec,
    ContributionDependency,
    DeviceContext,
    DeviceRuntime,
    ExecutionPolicy,
    ExecutionRequest,
    GentvAcceptedCase,
    GentvObserverRole,
    GpuExecutorSpec,
    MemoryAwareGpuScheduler,
    ObservationKind,
    ObservationSpec,
    PredefinedResolveRequest,
    ResolvedRunSpec,
    ResolvedWorkload,
    ResolveResult,
    ResultStorageDescriptor,
    RuntimeResourceRegistry,
    RuntimeTelemetry,
    SlotIdentity,
    TypedResolveRequest,
    WorkerResourceUsage,
    WorkflowGentvExecutionSource,
    WorkflowPolicy,
    WorkloadResourceEstimate,
    YamlResolveRequest,
    bind_runtime_resources,
    lifecycle_observer,
)
from aerial_lls.runtime import (
    TestCaseSelectionCommand as CaseSelectionCommand,
)
from aerial_lls.runtime import (
    TestConfiguration as TypedTestConfiguration,
)
from aerial_lls.runtime.device_constants import device_owner_value, device_resource
from tests._paths import PROJECT_ROOT


def _contribution(identity: str, channel: str = "pusch"):
    return ChannelContributionSpec(
        allocation_id=identity,
        channel=channel,
        ue_indices=(0,),
        workflow=(channel, identity),
    )


def test_composite_slot_has_stable_dependency_order() -> None:
    slot = CompositeSlotSpec(
        SlotIdentity(slot_index=3, numerology=1),
        (
            _contribution("pusch"),
            _contribution("srs", "srs"),
            _contribution("bfw", "bfw"),
        ),
        (
            ContributionDependency("srs", "bfw", "SrsEstimateInput"),
            ContributionDependency("pusch", "bfw", "SharedReceiveGrid"),
        ),
    )
    assert slot.topological_order() == ("pusch", "srs", "bfw")


def test_composite_slot_rejects_unknown_and_cyclic_dependencies() -> None:
    values = (_contribution("one"), _contribution("two"))
    with pytest.raises(ValueError, match="unknown dependency producer"):
        CompositeSlotSpec(
            SlotIdentity(0, 0),
            values,
            (ContributionDependency("missing", "two", "grid"),),
        )
    with pytest.raises(ValueError, match="contain a cycle"):
        CompositeSlotSpec(
            SlotIdentity(0, 0),
            values,
            (
                ContributionDependency("one", "two", "grid"),
                ContributionDependency("two", "one", "estimate"),
            ),
        )


def test_execution_request_is_typed_immutable_and_state_versioned() -> None:
    request = ExecutionRequest(
        channel="pucch",
        slot=CompositeSlotSpec(SlotIdentity(0, 1), (_contribution("pucch", "pucch"),)),
        workflow={"format": 2},
        payload=None,
        committed_state=("generation", 7),
        state_generation=7,
        control=("grant",),
        command=("fapi",),
    )
    assert request.state_generation == 7
    assert request.control == ("grant",)
    with pytest.raises(FrozenInstanceError):
        request.state_generation = 8  # type: ignore[misc]


def test_all_three_block1_paths_join_one_common_resolution() -> None:
    test = TypedTestConfiguration(scenario=("cell-0",), application="simulation")
    policy = WorkflowPolicy(ExecutionPolicy(device="cpu"), ObservationSpec())

    def resolve_workload(value):
        return ResolvedWorkload(
            value,
            (ResolvedRunSpec("slot-0", 0),),
            resolved=("resolved", value.scenario),
            fingerprint="same-fingerprint",
        )

    yaml_paths = []
    produced = []

    def deserialize_yaml(path):
        yaml_paths.append(path)
        return test, policy

    def produce(selection, selected_policy):
        produced.append((selection, selected_policy))
        return {"SysPar": selection.case_ids}

    resolver = Block1Resolver(
        workload_resolver=resolve_workload,
        yaml_deserializer=deserialize_yaml,
        predefined_producer=produce,
        predefined_deserializer=lambda _value, selected_policy: (test, selected_policy),
    )
    selection = CaseSelectionCommand("pusch", (7201,))
    requests = (
        TypedResolveRequest(test, policy),
        YamlResolveRequest(Path("request.yaml")),
        PredefinedResolveRequest(selection, policy),
    )
    results = tuple(resolver.resolve(value) for value in requests)
    assert all(isinstance(value, ResolveResult) for value in results)
    assert all(value.workload.fingerprint == "same-fingerprint" for value in results)
    assert all(value.execution_policy == policy.execution for value in results)
    assert all(value.observation == policy.observation for value in results)
    assert tuple(value.workload.provenance.source_kind for value in results) == (
        Block1SourceKind.TYPED,
        Block1SourceKind.YAML,
        Block1SourceKind.PREDEFINED,
    )
    assert results[2].workload.provenance.ordered_overrides == selection.overrides
    assert yaml_paths == [Path("request.yaml")]
    assert produced == [(selection, policy)]


def test_production_block1_paths_converge_with_policy_and_provenance(
    tmp_path: Path,
) -> None:
    import yaml

    from aerial_lls.authoring import (
        Scenario,
        resolve_predefined_scenario,
        resolve_scenario_configuration,
        resolve_scenario_yaml,
    )
    from aerial_lls.runtime import ConfigurationOverride

    base = Scenario.from_downlink_case("pdsch", 3001)
    scenario = dataclass_replace(
        base,
        channels=(dataclass_replace(base.channels[0], slot_offset=1),),
    )
    scenario_path = scenario.to_yaml(tmp_path / "scenario.yaml")
    request_path = tmp_path / "request.yaml"
    request_path.write_text(
        yaml.safe_dump(
            {
                "schema": "lls.test-configuration.v1",
                "test_configuration": {
                    "scenario_path": scenario_path.name,
                    "application": "simulation",
                },
                "workflow_policy": {
                    "execution": {"device": "cpu"},
                    "observation": {"kinds": []},
                },
            }
        ),
        encoding="utf-8",
    )
    policy = WorkflowPolicy(ExecutionPolicy(device="cpu"), ObservationSpec())
    typed = resolve_scenario_configuration(scenario, execution_policy=policy.execution)
    authored_yaml = resolve_scenario_yaml(request_path)
    predefined = resolve_predefined_scenario(
        CaseSelectionCommand(
            "pdsch",
            (3001,),
            (
                ConfigurationOverride(
                    "scenario.channels.0.slot_offset", 1, "test-override"
                ),
            ),
        ),
        policy,
    )

    assert {
        typed.workload.fingerprint,
        authored_yaml.workload.fingerprint,
        predefined.workload.fingerprint,
    } == {typed.workload.fingerprint}
    assert tuple(
        value.workload.provenance.source_kind
        for value in (typed, authored_yaml, predefined)
    ) == (
        Block1SourceKind.TYPED,
        Block1SourceKind.YAML,
        Block1SourceKind.PREDEFINED,
    )
    assert predefined.workload.provenance.ordered_overrides[0].source == (
        "test-override"
    )


def test_architecture_types_are_used_by_production_orchestration() -> None:
    root = PROJECT_ROOT / "src" / "aerial_lls"
    executor = (root / "sim/session/executor.py").read_text(encoding="utf-8")
    scenario = (root / "sim/session/scenario_execution.py").read_text(encoding="utf-8")
    gentv = (root / "runtime/gentv.py").read_text(encoding="utf-8")
    parallel_tree = ast.parse(
        (root / "regression/parallel_cases.py").read_text(encoding="utf-8")
    )
    assert "request = ExecutionRequest(" in executor
    assert "_default_slot_spec(" in executor
    assert "resolve_scenario_configuration(" in scenario
    assert "session.prepare_slot(slot, preflight=False)" in scenario
    assert "adapter.preflight(prepared)" in (root / "sim/session/session.py").read_text(
        encoding="utf-8"
    )
    assert "with GentvObservationPipeline(spec)" in gentv
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_MemoryAwareCasePool"
        for node in ast.walk(parallel_tree)
    )
    downlink = (root / "sim/drivers/downlink/common.py").read_text(encoding="utf-8")
    workflow = next(
        node
        for node in ast.walk(ast.parse(downlink))
        if isinstance(node, ast.ClassDef) and node.name == "DownlinkCaseWorkflow"
    )
    fields = {
        node.target.id
        for node in workflow.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert "capture_artifacts" in fields
    assert "output_root" not in fields


def test_slot_execution_result_is_one_accepted_result_contract() -> None:
    from aerial_lls.execution import AcceptedResult
    from aerial_lls.sim.result import SlotExecutionResult

    assert SlotExecutionResult is AcceptedResult


def test_block2_scenario_entrypoint_cannot_receive_observation_policy() -> None:
    from aerial_lls.authoring import resolve_scenario_configuration
    from aerial_lls.execution import execute_resolved_scenario
    from aerial_lls.sim.scenario import Scenario

    assert tuple(inspect.signature(resolve_scenario_configuration).parameters) == (
        "scenario",
        "execution_policy",
        "observation",
        "workflows",
    )
    assert tuple(inspect.signature(execute_resolved_scenario).parameters) == (
        "workload",
        "execution_policy",
    )
    assert "observation" not in inspect.signature(Scenario.run).parameters


def test_simulation_session_delegates_the_only_transaction_implementation() -> None:
    root = PROJECT_ROOT / "src" / "aerial_lls" / "sim" / "session"
    session_tree = ast.parse((root / "session.py").read_text())
    run_channel = next(
        node
        for node in ast.walk(session_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "run_channel"
    )
    assert not [node for node in ast.walk(run_channel) if isinstance(node, ast.Try)]
    executor_source = (root / "executor.py").read_text()
    assert "transaction.after_prepare" in executor_source
    assert "slot_transaction_commit_count" in executor_source


def test_scenario_contribution_dispatch_is_registration_only() -> None:
    from aerial_lls.authoring import Scenario, resolve_scenario_configuration
    from aerial_lls.execution import (
        CallableScenarioContributionResolver,
        RunResult,
        execute_resolved_scenario,
        register_scenario_contribution_resolver,
        unregister_scenario_contribution_resolver,
    )

    scenario = Scenario.from_downlink_case("pdsch", 3001)
    resolution = resolve_scenario_configuration(
        scenario, execution_policy=ExecutionPolicy(device="cpu")
    )
    expected = RunResult(())
    resolver = CallableScenarioContributionResolver(
        "test-only",
        lambda request: request.scenario is scenario,
        lambda _request, _policy: expected,
        priority=1000,
    )
    register_scenario_contribution_resolver(resolver)
    try:
        assert (
            execute_resolved_scenario(resolution.workload, resolution.execution_policy)
            is expected
        )
    finally:
        unregister_scenario_contribution_resolver(resolver.name)


def test_mixed_workloads_have_no_session_specific_transaction_paths() -> None:
    root = PROJECT_ROOT / "src" / "aerial_lls" / "sim" / "session"
    session_source = (root / "session.py").read_text()
    assert "_run_mixed_ul_slot" not in session_source
    assert "_run_mixed_dl_slot" not in session_source
    assert "UlMixCaseConfig" not in session_source
    scenario_source = (root / "scenario_execution.py").read_text()
    assert "bfw.catalogs.gentv" not in scenario_source


def test_runtime_resource_registry_is_bounded_pinned_and_sealable() -> None:
    telemetry = RuntimeTelemetry()
    resources = RuntimeResourceRegistry(torch.device("cpu"), telemetry, max_bytes=24)
    first = resources.get_or_create(
        "table:first",
        lambda: torch.zeros(4, dtype=torch.float32),
        kind="constant",
        family="test",
        estimated_peak_bytes=16,
    )
    with resources.pin("table:first") as pinned:
        assert pinned is first
        with pytest.raises(MemoryError, match="worker budget"):
            resources.get_or_create(
                "table:second",
                lambda: torch.zeros(4, dtype=torch.float32),
                kind="constant",
                family="test",
                estimated_peak_bytes=16,
            )
    resources.get_or_create(
        "table:second",
        lambda: torch.zeros(4, dtype=torch.float32),
        kind="constant",
        family="test",
        estimated_peak_bytes=16,
    )
    assert tuple(record.key for record in resources.records) == ("table:second",)
    resources.seal()
    with pytest.raises(RuntimeError, match="sealed runtime"):
        resources.get_or_create(
            "table:third",
            lambda: torch.zeros(1),
            kind="constant",
            family="test",
        )


def test_plan_cache_limit_is_not_the_worker_resource_capacity() -> None:
    runtime = DeviceRuntime(ExecutionPolicy(device="cpu"), max_plan_cache_bytes=16)
    try:
        # CPU has no inferred device-capacity bound. Most importantly, the
        # prepared-plan retention setting is not reused as a 16-byte limit for
        # all constants, streams, workspaces, and the currently running plan.
        assert runtime.resources.max_bytes is None
    finally:
        runtime.close()


def test_plan_cache_retention_budget_evicts_before_a_new_signature() -> None:
    from aerial_lls.runtime import PlanSignature, PreparedPlan

    class RetainedPlan(PreparedPlan[None, None]):
        def __init__(self, policy, *, context, telemetry):
            super().__init__(policy, context=context, telemetry=telemetry)
            self.payload = None

        def _prepare(self) -> None:
            self.payload = torch.zeros(8, dtype=torch.float32)

        def _run(self, _inputs: None) -> None:
            return None

        def _reset(self) -> None:
            self.payload = None

    policy = ExecutionPolicy(device="cpu", mode="eager")
    runtime = DeviceRuntime(policy, max_plan_cache_bytes=16)
    first_signature = PlanSignature.create("audit", {"case": 1}, policy)
    second_signature = PlanSignature.create("audit", {"case": 2}, policy)

    def factory(owner, counters):
        return RetainedPlan(policy, context=owner, telemetry=counters)

    try:
        first = runtime.plan_cache.resolve(first_signature, factory)
        first.prepare()
        assert first.payload is not None
        assert first_signature in runtime.plan_cache.signatures

        runtime.plan_cache.resolve(second_signature, factory)
        assert first.payload is None
        assert runtime.plan_cache.signatures == (second_signature,)
        assert (
            runtime.telemetry.snapshot().counters["plan_cache_budget_eviction_count"]
            == 1
        )
    finally:
        runtime.close()


def test_cuda_worker_resource_budget_uses_stable_device_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.runtime.device_runtime import _default_resource_budget

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (12, 100))

    assert _default_resource_budget(torch.device("cuda:0")) == 80


def test_failed_plan_byte_reconciliation_cannot_publish_prepared_state() -> None:
    from aerial_lls.runtime import PlanSignature, PreparedPlan
    from aerial_lls.runtime.device_runtime import PlanCache

    class OversizedPlan(PreparedPlan[None, None]):
        preparation_peak_estimate_bytes = 1

        def __init__(self, policy, *, context, telemetry):
            super().__init__(policy, context=context, telemetry=telemetry)
            self.payload = None

        def _prepare(self) -> None:
            self.payload = torch.zeros(8, dtype=torch.float32)

        def _run(self, _inputs: None) -> None:
            return None

        def _reset(self) -> None:
            self.payload = None

    policy = ExecutionPolicy(device="cpu", mode="eager")
    telemetry = RuntimeTelemetry()
    context = DeviceContext.create(policy)
    resources = RuntimeResourceRegistry(torch.device("cpu"), telemetry, max_bytes=16)
    context.resources = resources
    cache = PlanCache(context, telemetry=telemetry, resources=resources)
    signature = PlanSignature.create("audit", {"case": 1}, policy)

    def factory(owner, counters):
        return OversizedPlan(policy, context=owner, telemetry=counters)

    plan = cache.resolve(signature, factory)

    with pytest.raises(MemoryError, match="worker budget"):
        plan.prepare()
    assert not plan.prepared
    assert plan.payload is None
    assert resources.records[0].byte_count == 0

    same = cache.resolve(signature, factory)
    assert same is plan
    with pytest.raises(MemoryError, match="worker budget"):
        same.prepare()
    assert not same.prepared


def test_srs_device_tables_use_runtime_registry_and_bounded_fallback() -> None:
    from types import SimpleNamespace

    from aerial_lls.srs.cuphy_receiver import (
        _SRS_DEVICE_CACHE_LIMIT,
        _cached_srs_tensor,
    )

    telemetry = RuntimeTelemetry()
    resources = RuntimeResourceRegistry(torch.device("cpu"), telemetry)
    table = SimpleNamespace()
    values = torch.arange(4, dtype=torch.float32).numpy()
    with bind_runtime_resources(resources):
        first = _cached_srs_tensor(
            table,
            "weights",
            values,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        second = _cached_srs_tensor(
            table,
            "weights",
            values,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        assert second is first
        assert resources.records[0].family == "srs"
        assert resources.records[0].byte_count == 16
        resources.seal()
        assert (
            _cached_srs_tensor(
                table,
                "weights",
                values,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            is first
        )
        with pytest.raises(RuntimeError, match="sealed runtime"):
            _cached_srs_tensor(
                table,
                "other",
                values,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )

    fallback = SimpleNamespace()
    for index in range(_SRS_DEVICE_CACHE_LIMIT + 3):
        _cached_srs_tensor(
            fallback,
            ("weights", index),
            values,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
    assert len(fallback._lls_tensor_cache) == _SRS_DEVICE_CACHE_LIMIT
    assert len(fallback._lls_tensor_signatures) == _SRS_DEVICE_CACHE_LIMIT


def test_observation_pipeline_runs_consumers_after_stable_host_projection() -> None:
    policy = ExecutionPolicy(device="cpu")
    context = DeviceContext.create(policy)
    telemetry = RuntimeTelemetry()
    completion = CompletionToken.completed(context, telemetry)
    entered = Event()
    release = Event()

    def consume(observation):
        entered.set()
        assert release.wait(timeout=2)
        assert observation.result is None
        return observation.host_snapshot["value"]

    spec = ObservationSpec(
        kinds=(ObservationKind.COMPLIANCE,),
        host_materialize=True,
        queue_capacity=1,
    )
    consumer = CallableObservationConsumer(
        "compliance", ObservationKind.COMPLIANCE, consume
    )
    with AcceptedResultPipeline(spec, (consumer,), telemetry=telemetry) as pipeline:
        source = {"value": torch.tensor(3)}
        receipt = pipeline.submit(
            source,
            completion=completion,
            storage=ResultStorageDescriptor(
                kind="owned_value",
                owner="test",
                valid_until="observer_acknowledgement",
                device="cpu",
            ),
            host_snapshot_factory=lambda value: {"value": int(value["value"].item())},
        )
        assert entered.wait(timeout=2)
        # Submission returned while the persistent observer worker is active.
        assert not receipt.done()
        source["value"].fill_(9)
        release.set()
        resolved = receipt.result(timeout=2)
    assert resolved.succeeded
    assert resolved.values == (("compliance", 3),)


def test_observation_pipeline_uses_role_capacity_across_cases() -> None:
    entered = [Event(), Event()]
    release = Event()

    def consume(observation):
        index = int(observation.host_snapshot)
        entered[index].set()
        assert release.wait(timeout=2)
        return index

    spec = ObservationSpec(
        kinds=(ObservationKind.COMPLIANCE,),
        host_materialize=True,
        queue_capacity=2,
    )
    consumer = CallableObservationConsumer(
        "compliance", ObservationKind.COMPLIANCE, consume
    )
    with AcceptedResultPipeline(
        spec,
        (consumer,),
        role_workers={ObservationKind.COMPLIANCE: 2},
    ) as pipeline:
        receipts = tuple(pipeline.submit_host_snapshot(index) for index in range(2))
        assert all(value.wait(timeout=2) for value in entered)
        release.set()
        resolved = tuple(receipt.result(timeout=2) for receipt in receipts)

    assert all(receipt.succeeded for receipt in resolved)
    assert tuple(receipt.values for receipt in resolved) == (
        (("compliance", 0),),
        (("compliance", 1),),
    )


def test_observer_failure_is_separate_from_numerical_acceptance() -> None:
    policy = ExecutionPolicy(device="cpu")
    context = DeviceContext.create(policy)
    telemetry = RuntimeTelemetry()
    completion = CompletionToken.completed(context, telemetry)
    spec = ObservationSpec(kinds=(ObservationKind.PERFORMANCE,), host_materialize=False)

    def fail(_observation):
        raise LookupError("report backend unavailable")

    consumer = CallableObservationConsumer("report", ObservationKind.PERFORMANCE, fail)
    with AcceptedResultPipeline(spec, (consumer,)) as pipeline:
        receipt = pipeline.submit(
            object(),
            completion=completion,
            storage=ResultStorageDescriptor(
                kind="owned_value",
                owner="test",
                valid_until="observer_acknowledgement",
                device="cpu",
            ),
        ).result(timeout=2)
    assert not receipt.succeeded
    assert receipt.failures[0].error_type == "LookupError"


def test_completion_failure_does_not_strand_receipt_or_dispatcher() -> None:
    class BrokenCompletion:
        def wait(self) -> None:
            raise RuntimeError("completion failed")

    spec = ObservationSpec(kinds=(ObservationKind.PERFORMANCE,), host_materialize=False)
    with AcceptedResultPipeline(spec, ()) as pipeline:
        failed = pipeline.submit(
            object(),
            completion=BrokenCompletion(),  # type: ignore[arg-type]
            storage=ResultStorageDescriptor(
                kind="owned_value",
                owner="test",
                valid_until="observer_acknowledgement",
                device="cpu",
            ),
        ).result(timeout=2)
        assert not failed.succeeded
        assert failed.failures[0].consumer == "completion"
        assert failed.failures[0].error_type == "RuntimeError"
        accepted = pipeline.submit_host_snapshot({"value": 3}).result(timeout=2)
        assert accepted.succeeded


def test_cancelled_observation_receipt_does_not_stop_dispatcher() -> None:
    entered = Event()
    release = Event()

    def consume(observation):
        entered.set()
        assert release.wait(timeout=2)
        return observation.host_snapshot

    spec = ObservationSpec(
        kinds=(ObservationKind.PERFORMANCE,),
        host_materialize=False,
        queue_capacity=2,
    )
    consumer = CallableObservationConsumer(
        "report", ObservationKind.PERFORMANCE, consume
    )
    with AcceptedResultPipeline(spec, (consumer,)) as pipeline:
        first = pipeline.submit_host_snapshot("first")
        assert entered.wait(timeout=2)
        cancelled = pipeline.submit_host_snapshot("cancelled")
        assert cancelled.cancel()
        release.set()
        assert first.result(timeout=2).succeeded
        accepted = pipeline.submit_host_snapshot("last").result(timeout=2)
        assert accepted.succeeded
        assert accepted.values == (("report", "last"),)


def test_device_backed_pipeline_rejects_borrowed_workspace_views() -> None:
    policy = ExecutionPolicy(device="cpu")
    context = DeviceContext.create(policy)
    telemetry = RuntimeTelemetry()
    spec = ObservationSpec(host_materialize=False)
    with AcceptedResultPipeline(spec, ()) as pipeline:
        with pytest.raises(ValueError, match="cannot cross Block 2"):
            pipeline.submit(
                object(),
                completion=CompletionToken.completed(context, telemetry),
                storage=ResultStorageDescriptor(
                    kind="workspace_view",
                    owner="plan",
                    valid_until="next_run_attempt",
                    device="cpu",
                ),
            )


def test_machine_readable_execution_inventory_covers_every_channel() -> None:
    root = PROJECT_ROOT
    inventory = json.loads(
        (
            root
            / "tests"
            / "fixtures"
            / "governance"
            / "lls_execution_paths_2026-09-11.json"
        ).read_text(encoding="utf-8")
    )
    assert inventory["transaction_owner"].endswith(".SlotExecutor")
    assert set(inventory["paths"]) == {
        "ssb",
        "pdcch",
        "pdsch",
        "csirs",
        "prach",
        "pucch",
        "pusch",
        "srs",
        "bfw",
        "dlmix",
        "ulmix",
        "runsim",
    }
    benchmark = json.loads(
        (
            root
            / "tests"
            / "fixtures"
            / "governance"
            / "lls_benchmark_commands_2026-09-11.json"
        ).read_text(encoding="utf-8")
    )
    assert benchmark["physical_gpus"] == [4, 5, 6, 7]
    assert benchmark["gpu_visibility"] == "CUDA_VISIBLE_DEVICES=4,5,6,7"
    validation = json.loads(
        (
            root
            / "tests"
            / "fixtures"
            / "governance"
            / "lls_architecture_validation_2026-09-11.json"
        ).read_text(encoding="utf-8")
    )
    assert validation["physical_gpus"] == [4, 5, 6, 7]
    assert validation["baseline_reproduction"]["reproduced"] == 7
    assert validation["level3_all_channel_gentv"]["current_passes"] == 3
    assert validation["level3_all_channel_gentv"]["median_delta_percent"] <= 3.0
    reaudit = json.loads(
        (
            root
            / "tests"
            / "fixtures"
            / "governance"
            / "lls_architecture_reaudit_2026-09-12.json"
        ).read_text(encoding="utf-8")
    )
    # This dated dirty-tree record belongs to its recorded validation runs.
    # Pin the retained record; current source is checked separately, never
    # relabeled as having passed the historical scientific qualification.
    evidence = (
        root / "tests/fixtures/governance/lls_architecture_reaudit_2026-09-12.json"
    )
    assert (
        hashlib.sha256(evidence.read_bytes()).hexdigest()
        == "996fb4d1b333f44df15fa18445b8fb84a275a6799fc67c3efcb9aa85bd127ce3"
    )
    assert reaudit["schema"] == "lls.architecture-reaudit.v3"
    assert reaudit["physical_gpus"] == [4, 5, 6, 7]
    assert len(reaudit["source_tree_sha256"]) == 64
    assert len(reaudit["source_revision"]) == 40
    assert reaudit["source_file_count"] > 0
    validation = reaudit["validation"]
    assert validation["cpu"]["failed"] == 0
    assert validation["focused"]["failed"] == 0
    assert validation["gpu_architecture"]["failed"] == 0
    assert validation["forced_graph_one_shot"]["passed"] == 1
    assert validation["level1_all_channel_gentv"]["passed"] is True
    assert validation["level2_all_channel_gentv"]["passed"] is True
    assert validation["level3_all_channel_gentv"]["passed"] is True
    assert all(value["command"] for value in validation.values())
    assert validation["cpu"]["node_ids"]


def test_narrow_public_facades_are_explicit_and_legacy_is_compatibility_only() -> None:
    import aerial_lls
    import aerial_lls.authoring as authoring
    import aerial_lls.execution as execution
    import aerial_lls.observation as observation

    assert "Scenario" in authoring.__all__
    assert "SimulationSession" in execution.__all__
    assert "AcceptedResultPipeline" in observation.__all__
    manifest = json.loads(
        (
            PROJECT_ROOT
            / "tests"
            / "fixtures"
            / "governance"
            / "lls_public_api_2026-09-29.json"
        ).read_text(encoding="utf-8")
    )
    assert set(manifest["preferred"].values()) == {
        "aerial_lls",
        "aerial_lls.authoring",
        "aerial_lls.execution",
        "aerial_lls.observation",
    }
    assert manifest["root_exports"] == aerial_lls.__all__
    assert manifest["runtime_only"] == ["BatchAxes", "ExecutionPolicy"]


def test_gpu_scheduler_uses_one_context_memory_admission_and_affinity() -> None:
    scheduler = MemoryAwareGpuScheduler(
        tuple(
            GpuExecutorSpec(f"worker-{index}", f"cuda:{index}", 100)
            for index in range(2)
        )
    )
    first = scheduler.reserve(
        WorkloadResourceEstimate(
            work_id="a", signature="sig-a", resident_bytes=40, peak_scratch_bytes=30
        )
    )
    scheduler.complete("a")
    second = scheduler.reserve(
        WorkloadResourceEstimate(
            work_id="b", signature="sig-a", resident_bytes=40, peak_scratch_bytes=20
        )
    )
    assert second.worker == first.worker
    assert second.affinity_reused
    scheduler.complete("b")
    with pytest.raises(MemoryError, match="no GPU executor"):
        scheduler.reserve(
            WorkloadResourceEstimate(
                work_id="large",
                signature="sig-x",
                resident_bytes=80,
                peak_scratch_bytes=30,
            )
        )
    with pytest.raises(ValueError, match="contexts-per-device"):
        MemoryAwareGpuScheduler(
            (
                GpuExecutorSpec("one", "cuda:0", 100),
                GpuExecutorSpec("two", "cuda:0", 100),
            )
        )


def test_gpu_scheduler_reconciles_admission_with_worker_measurements() -> None:
    scheduler = MemoryAwareGpuScheduler((GpuExecutorSpec("worker", "cuda:0", 100),))
    scheduler.reserve(
        WorkloadResourceEstimate(
            work_id="first",
            signature="shared",
            resident_bytes=20,
            peak_scratch_bytes=20,
        )
    )
    scheduler.complete(
        "first",
        WorkerResourceUsage(
            allocated_bytes=50,
            reserved_bytes=60,
            peak_allocated_bytes=70,
            peak_reserved_bytes=80,
            registered_resource_bytes=55,
        ),
    )

    reused = scheduler.reserve(
        WorkloadResourceEstimate(
            work_id="second", signature="shared", resident_bytes=1, peak_scratch_bytes=1
        )
    )
    assert reused.affinity_reused
    assert reused.admitted_bytes == 80
    scheduler.complete("second")


def test_gpu_scheduler_shares_device_budget_across_uneven_contexts() -> None:
    scheduler = MemoryAwareGpuScheduler(
        (
            GpuExecutorSpec("worker-0", "cuda:0", 100),
            GpuExecutorSpec("worker-1", "cuda:0", 100),
        ),
        contexts_per_device=2,
    )
    scheduler.reserve(
        WorkloadResourceEstimate(
            work_id="large", signature="large", resident_bytes=40, peak_scratch_bytes=10
        ),
        eligible_worker_ids=frozenset(("worker-0",)),
    )
    scheduler.complete(
        "large",
        WorkerResourceUsage(
            allocated_bytes=60,
            reserved_bytes=60,
            peak_allocated_bytes=60,
            peak_reserved_bytes=60,
        ),
    )

    admitted = scheduler.reserve(
        WorkloadResourceEstimate(
            work_id="small", signature="small", resident_bytes=10, peak_scratch_bytes=20
        ),
        eligible_worker_ids=frozenset(("worker-1",)),
    )
    assert admitted.worker.worker_id == "worker-1"
    assert admitted.admitted_bytes == 90
    scheduler.complete("small")

    with pytest.raises(MemoryError, match="device_budget=cuda:0=100"):
        scheduler.reserve(
            WorkloadResourceEstimate(
                work_id="too-large",
                signature="new",
                resident_bytes=20,
                peak_scratch_bytes=30,
            ),
            eligible_worker_ids=frozenset(("worker-1",)),
        )


def test_active_runtime_resource_pin_prevents_budget_eviction() -> None:
    telemetry = RuntimeTelemetry()
    resources = RuntimeResourceRegistry(torch.device("cpu"), telemetry, max_bytes=16)
    first = torch.arange(2, dtype=torch.int32)
    resources.own("first", first, kind="buffer", family="test", byte_count=8)
    resources.acquire("first")
    with pytest.raises(MemoryError, match="runtime resource admission"):
        resources.own(
            "second",
            torch.arange(4, dtype=torch.int32),
            kind="buffer",
            family="test",
            byte_count=16,
        )
    resources.release("first")
    resources.own(
        "second",
        torch.arange(4, dtype=torch.int32),
        kind="buffer",
        family="test",
        byte_count=16,
    )
    assert tuple(record.key for record in resources.records) == ("second",)


def test_device_resources_join_the_worker_inventory() -> None:
    telemetry = RuntimeTelemetry()
    resources = RuntimeResourceRegistry(torch.device("cpu"), telemetry)
    with bind_runtime_resources(resources):
        first = device_resource(
            "test:lookup",
            ("signature", "cpu"),
            lambda: torch.arange(4),
            family="test",
            kind="device-table",
        )
        second = device_resource(
            "test:lookup",
            ("signature", "cpu"),
            lambda: torch.arange(8),
            family="test",
            kind="device-table",
        )
    assert first is second
    assert len(resources.records) == 1
    assert resources.records[0].byte_count == 4 * first.element_size()
    assert resources.records[0].use_count == 1


def test_immutable_device_resources_survive_independent_case_sessions() -> None:
    key = f"test:worker-reuse:{id(object())}"
    builds = 0

    def build() -> torch.Tensor:
        nonlocal builds
        builds += 1
        return torch.arange(4)

    first_telemetry = RuntimeTelemetry()
    first_resources = RuntimeResourceRegistry(
        torch.device("cpu"), first_telemetry, reuse_worker_resources=True
    )
    first = first_resources.get_or_create(
        key,
        build,
        kind="device-table",
        family="test",
    )
    first_resources.close()

    second_telemetry = RuntimeTelemetry()
    second_resources = RuntimeResourceRegistry(
        torch.device("cpu"), second_telemetry, reuse_worker_resources=True
    )
    second = second_resources.get_or_create(
        key,
        build,
        kind="device-table",
        family="test",
    )
    second_resources.close()

    assert second is first
    assert builds == 1
    assert second_telemetry.snapshot().counters["worker_resource_cache_hit_count"] == 1


def test_worker_resource_reuse_is_opt_in_outside_regression_workers() -> None:
    key = f"test:no-worker-reuse:{id(object())}"
    builds = 0

    def build() -> torch.Tensor:
        nonlocal builds
        builds += 1
        return torch.arange(4)

    for _index in range(2):
        resources = RuntimeResourceRegistry(torch.device("cpu"), RuntimeTelemetry())
        resources.get_or_create(
            key,
            build,
            kind="device-table",
            family="test",
        )
        resources.close()

    assert builds == 2


def test_mutable_channel_plans_remain_session_owned() -> None:
    key = f"test:session-owned:{id(object())}"
    builds = 0

    def build() -> object:
        nonlocal builds
        builds += 1
        return object()

    for _index in range(2):
        resources = RuntimeResourceRegistry(torch.device("cpu"), RuntimeTelemetry())
        resources.get_or_create(
            key,
            build,
            kind="prepared-plan",
            family="test",
        )
        resources.close()

    assert builds == 2


def test_equivalent_reconstructed_constant_reuses_sealed_resource() -> None:
    telemetry = RuntimeTelemetry()
    resources = RuntimeResourceRegistry(torch.device("cpu"), telemetry)
    first_owner = torch.arange(3)
    second_owner = first_owner.clone()
    with bind_runtime_resources(resources):
        first = device_owner_value(
            first_owner,
            "lookup",
            first_owner,
            dtype=torch.int64,
            device=torch.device("cpu"),
        )
        resources.seal()
        second = device_owner_value(
            second_owner,
            "lookup",
            second_owner,
            dtype=torch.int64,
            device=torch.device("cpu"),
        )
    assert first is second


def test_equivalent_direct_call_constant_reuses_pre_capture_projection() -> None:
    first_owner = (1_000_001, 1_000_002)
    second_owner = tuple(list(first_owner))
    first = device_owner_value(
        first_owner,
        "direct-pre-capture-lookup",
        first_owner,
        dtype=torch.int64,
        device=torch.device("cpu"),
    )
    second = device_owner_value(
        second_owner,
        "direct-pre-capture-lookup",
        second_owner,
        dtype=torch.int64,
        device=torch.device("cpu"),
    )
    assert first is second


def test_gentv_block3_pipeline_overlaps_a_later_numerical_submission() -> None:
    policy = ExecutionPolicy(device="cpu")
    context = DeviceContext.create(policy)
    telemetry = RuntimeTelemetry()
    observer_entered = Event()
    observer_release = Event()
    execution_order: list[int] = []

    @dataclass(frozen=True, slots=True)
    class Accepted:
        value: int
        completion: CompletionToken
        storage: ResultStorageDescriptor

    @dataclass(frozen=True, slots=True)
    class Execution:
        accepted: Accepted

    def execute(case_id: int) -> Execution:
        execution_order.append(case_id)
        return Execution(
            Accepted(
                case_id,
                CompletionToken.completed(context, telemetry),
                ResultStorageDescriptor(
                    kind="owned_value",
                    owner="accepted",
                    valid_until="observer_acknowledgement",
                    device="cpu",
                ),
            )
        )

    def observe(observation):
        if observation.case_id == 1:
            observer_entered.set()
            assert observer_release.wait(timeout=2)
        return observation.host_snapshot

    consumer = lifecycle_observer("metrics", GentvObserverRole.DISPOSITION, observe)
    spec = ObservationSpec(kinds=(ObservationKind.PERFORMANCE,), host_materialize=True)

    def submissions():
        first = GentvAcceptedCase(
            WorkflowGentvExecutionSource(1, lambda: execute(1)), execute(1)
        )
        yield GentvObservationSubmission(
            first, (consumer,), lambda value: value.accepted.value
        )
        assert observer_entered.wait(timeout=2)
        second = GentvAcceptedCase(
            WorkflowGentvExecutionSource(2, lambda: execute(2)), execute(2)
        )
        assert execution_order == [1, 2]
        observer_release.set()
        yield GentvObservationSubmission(
            second, (consumer,), lambda value: value.accepted.value
        )

    outcomes = GentvCampaignRunner().observe_cases(
        submissions(), observation=spec, telemetry=telemetry
    )
    assert tuple(value.observation("metrics") for value in outcomes) == (1, 2)
    assert telemetry.snapshot().counters["observation_submit_count"] == 2


@pytest.mark.gpu
def test_cuda_completion_uses_stream_dependency_without_host_wait() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    runtime = DeviceRuntime(
        ExecutionPolicy(device="cuda:0", fidelity="fast", precision="fp32")
    )
    try:
        with runtime.context.activate():
            produced = torch.arange(
                8, dtype=torch.float32, device=runtime.context.device
            )
            produced.mul_(2)
        completion = runtime.completion_token()
        consumer = torch.cuda.Stream(device=runtime.context.device)
        completion.wait_on(consumer)
        with torch.cuda.stream(consumer):
            observed = produced.clone()
        consumer.synchronize()
        torch.testing.assert_close(
            observed.cpu(), torch.arange(8, dtype=torch.float32) * 2
        )
        counters = runtime.telemetry.snapshot().counters
        assert counters["result_completion_stream_wait_count"] == 1
        assert counters.get("result_completion_wait_count", 0) == 0
    finally:
        runtime.close()
