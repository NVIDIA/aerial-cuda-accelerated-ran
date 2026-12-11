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

"""Static and CPU-only acceptance for backlog Section 16 call chains."""

from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.artifacts.simulation import (
    CallableAcceptedResultObserver,
    PostAcceptanceObservation,
    observe_accepted_result,
)
from aerial_lls.catalogs.mixed_downlink import resolve_dlmix_case
from aerial_lls.fronthaul import TransferMode
from aerial_lls.regression.gentv import (
    GentvCampaignOutcome,
    GentvCaseContract,
    GentvObserverRole,
    WorkflowGentvExecutionSource,
    artifact_metrics,
    compliance_metrics,
    detection_metrics,
    execute_gentv_case,
    execute_gentv_source,
    lifecycle_observer,
)
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
    AuthoredGentvConfiguration,
    CallablePerformancePointExecutor,
    DeviceCounterAccumulator,
    PerformanceSweepContract,
    PerformanceSweepPoint,
    PerformanceSweepRunner,
    PerformanceSweepStrategy,
    derived_configuration,
    host_snapshot_graph,
    materialize_host_projection,
    observe_host_snapshot,
    require_numerical_execution_scope,
)
from aerial_lls.runtime.gentv_timing import (
    gentv_phase_timing,
    gentv_phase_timing_enabled,
    summarize_gentv_phase_timings,
)
from aerial_lls.sim import (
    DownlinkCaseWorkflow,
    SimulationTopology,
    downlink_allocation_specs,
    resolve_downlink_slot,
)
from aerial_lls.sim.runsim.contribution import (
    RunSimContributionRegistry,
    RunSimSlotContributionRequest,
    default_runsim_contributions,
)
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def test_configuration_resolution_retains_an_ordered_authored_sequence() -> None:
    authored = AuthoredGentvConfiguration(
        family="unit",
        case_id=9,
        value={"row": 9},
        authored_source="unit-table",
        authored_identity="unit-table:9",
    )
    first = authored.resolve({"system": 9}, resolver="unit.resolve")
    native = derived_configuration(first, {"native": 9}, resolver="unit.to-native")
    assert tuple(step.resolver for step in native.provenance.resolution_sequence) == (
        "unit.resolve",
        "unit.to-native",
    )
    assert (
        native.provenance.resolution_sequence[1].input_signature
        == first.provenance.resolved_signature
    )


def test_artifact_inventory_requires_every_kind_to_be_accounted_for() -> None:
    with pytest.raises(ValueError, match="undeclared kinds"):
        ArtifactInventory(
            "unit",
            9,
            (ArtifactDeclaration(ArtifactKind.FAPI, Path("fapi.h5")),),
        )
    inventory = ArtifactInventory(
        family="unit",
        case_id=9,
        declarations=(ArtifactDeclaration(ArtifactKind.FAPI, Path("fapi.h5")),),
        omissions=tuple(
            ArtifactOmission(kind, "not part of this authored case")
            for kind in ArtifactKind
            if kind != ArtifactKind.FAPI
        ),
    )
    assert inventory.declarations[0].path == Path("fapi.h5")


def test_host_snapshot_freezes_mapping_and_sequence_state() -> None:
    snapshot = host_snapshot_graph(
        {
            "values": [1, 2, 3],
            "transfer_mode": TransferMode.TRANSPORTED,
            "namespace": SimpleNamespace(value=4),
        }
    )
    assert snapshot["values"] == (1, 2, 3)
    assert snapshot["transfer_mode"] is TransferMode.TRANSPORTED
    assert snapshot["namespace"].value == 4
    with pytest.raises(TypeError, match="immutable"):
        snapshot.values = ()
    writer_copy = deepcopy(snapshot)
    writer_copy["values"] = (9,)
    assert snapshot["values"] == (1, 2, 3)


def test_gentv_projection_exposes_only_declared_capabilities() -> None:
    class Execution:
        accepted = SimpleNamespace(
            detected=True,
            large_tensor=torch.zeros(1024),
        )

    class Case:
        case_id = 19

    projection = materialize_host_projection(
        Case(),
        PostAcceptanceObservation(19, Execution(), Execution.accepted),
        Path("."),
        include_artifacts=False,
        disposition_projector=lambda _execution, accepted: accepted.detected,
        summary_projector=lambda _execution, _accepted: ("unit", 19),
    )
    assert projection.disposition is True
    assert projection.summary == ("unit", 19)
    assert not hasattr(projection, "execution")
    assert not hasattr(projection, "accepted")


def test_gentv_phase_records_reduce_in_stable_phase_order() -> None:
    summary = summarize_gentv_phase_timings("""
GENTV_PHASE case=2 phase=artifact_render seconds=0.200000000
ignored output
GENTV_PHASE case=1 phase=numerical_execution seconds=0.500000000
GENTV_PHASE case=1 phase=artifact_render seconds=0.100000000
""")
    assert tuple(value.phase for value in summary) == (
        "artifact_render",
        "numerical_execution",
    )
    assert summary[0].cases == 2
    assert summary[0].total_seconds == pytest.approx(0.3)
    assert summary[0].maximum_seconds == pytest.approx(0.2)


def test_gentv_phase_timing_is_explicit_and_scoped() -> None:
    assert not gentv_phase_timing_enabled()
    with gentv_phase_timing():
        assert gentv_phase_timing_enabled()
    assert not gentv_phase_timing_enabled()


def test_post_acceptance_observers_share_one_host_snapshot_in_order() -> None:
    events: list[str] = []
    snapshots = 0

    def snapshot(value: PostAcceptanceObservation) -> object:
        nonlocal snapshots
        snapshots += 1
        assert value.accepted == "accepted"
        return ("host", value.accepted)

    observers = tuple(
        CallableAcceptedResultObserver(
            name,
            lambda value, name=name: events.append(f"{name}:{value.host_snapshot!r}"),
        )
        for name in ("artifacts", "compliance", "report")
    )
    observe_accepted_result(
        PostAcceptanceObservation(7, object(), "accepted"),
        observers,
        host_snapshot_factory=snapshot,
    )
    assert snapshots == 1
    assert all("('host', 'accepted')" in value for value in events)
    assert [value.partition(":")[0] for value in events] == [
        "artifacts",
        "compliance",
        "report",
    ]


def test_snapshot_only_observer_hides_live_state_and_blocks_numerical_reentry() -> None:
    observed = []

    def inspect(value: PostAcceptanceObservation) -> None:
        assert value.execution is None
        assert value.accepted is None
        assert value.host_snapshot == ("trace",)
        with pytest.raises(RuntimeError, match="post-commit observer"):
            require_numerical_execution_scope("test-numerical-operation")
        observed.append(value.host_snapshot)

    observe_host_snapshot(
        11,
        ("trace",),
        (CallableAcceptedResultObserver("inspect", inspect),),
    )
    assert observed == [("trace",)]


def test_observer_rejects_committed_trace_binding_mutation() -> None:
    class Trace:
        _version = 0

    class Execution:
        trace_bindings = {"phy-du.grid": Trace()}

    def mutate(_value: PostAcceptanceObservation) -> None:
        Execution.trace_bindings["phy-du.grid"]._version += 1

    with pytest.raises(RuntimeError, match="mutated accepted trace"):
        observe_accepted_result(
            PostAcceptanceObservation(12, Execution(), object()),
            (CallableAcceptedResultObserver("mutate", mutate),),
        )


def test_observer_rejects_tensor_mutation_outside_named_trace() -> None:
    @dataclass
    class Accepted:
        payload: torch.Tensor

    accepted = Accepted(torch.zeros(2))

    def mutate(value: PostAcceptanceObservation) -> None:
        value.accepted.payload.add_(1)

    with pytest.raises(RuntimeError, match="trace or tensor state"):
        observe_accepted_result(
            PostAcceptanceObservation(13, object(), accepted),
            (CallableAcceptedResultObserver("mutate-payload", mutate),),
        )


def test_gentv_catalog_adapter_runs_exactly_one_execution() -> None:
    class Execution:
        accepted = "accepted"

    class Case:
        case_id = 42

        def __init__(self) -> None:
            self.calls = 0

        def run(self, **arguments):
            assert arguments == {"token": "value"}
            self.calls += 1
            return Execution()

        def emit_tv(self, execution, output_root):
            return execution, output_root

    case = Case()
    accepted = execute_gentv_case(case, run_arguments={"token": "value"})
    assert isinstance(accepted, GentvCaseContract)
    assert accepted.accepted == "accepted"
    assert case.calls == 1


def test_catalog_and_workflow_gentv_share_the_complete_lifecycle() -> None:
    events: list[str] = []

    class Execution:
        accepted = "accepted"

    accepted = execute_gentv_source(
        WorkflowGentvExecutionSource(43, lambda: Execution())
    )
    outcome = accepted.complete(
        (
            lifecycle_observer(
                "artifacts",
                GentvObserverRole.ARTIFACT,
                lambda _value: events.append("artifacts"),
                project_metrics=lambda _value: artifact_metrics(tv=1),
            ),
            lifecycle_observer(
                "compliance",
                GentvObserverRole.COMPLIANCE,
                lambda _value: events.append("compliance") or True,
                project_metrics=compliance_metrics,
            ),
            lifecycle_observer(
                "detection",
                GentvObserverRole.DISPOSITION,
                lambda _value: events.append("detection") or True,
                project_metrics=detection_metrics,
            ),
        )
    )
    campaign = GentvCampaignOutcome.from_cases((outcome,))
    assert events == ["artifacts", "compliance", "detection"]
    assert campaign.metrics.standard_counts() == (1, 0, 1, 0)


def test_public_gentv_applications_have_no_observation_only_bypass() -> None:
    lifecycle = ROOT / "src/aerial_lls/runtime/gentv.py"
    facade = ROOT / "src/aerial_lls/regression/gentv.py"
    assert "observe_gentv_execution" not in lifecycle.read_text(encoding="utf-8")
    assert "observe_gentv_execution" not in facade.read_text(encoding="utf-8")
    applications = tuple(
        (ROOT / "src/aerial_lls/regression/applications/gentv").glob(
            "testCompGenTV_*.py"
        )
    )
    assert applications, "GenTV application boundary scan must inspect real owners"
    for path in applications:
        source = path.read_text(encoding="utf-8")
        assert "observe_gentv_execution" not in source
        assert "observe_accepted_result(" not in source
        assert "gentv_host_projection" not in source
    uplink = ROOT / "src/aerial_lls/sim/slots/uplink.py"
    assert "observe_accepted_result(" not in uplink.read_text(encoding="utf-8")


def test_performance_runner_reuses_only_an_unchanged_signature() -> None:
    contract = PerformanceSweepContract(
        strategy=PerformanceSweepStrategy.DIRECT_PLAN,
        plan_lifetime="signature",
        mutable_state_reset="reset between compatible points",
        rng_lifetime="signature",
        entity_binding="test entity",
        telemetry="test telemetry",
        result_projection="integer result",
    )
    points = (
        PerformanceSweepPoint("a", "sig-a", 1),
        PerformanceSweepPoint("b", "sig-b", 2),
        PerformanceSweepPoint("c", "sig-a", 3),
    )
    created: list[str] = []
    prepared: list[str] = []
    reset: list[int] = []
    closed: list[str] = []

    def factory(point):
        signature = point.signature
        created.append(signature)
        return CallablePerformancePointExecutor(
            lambda value: value * 2,
            reset_state=reset.append,
            close_state=lambda: closed.append(signature),
            prepare_state=lambda: prepared.append(signature),
        )

    assert PerformanceSweepRunner(contract).run(points, factory) == (2, 4, 6)
    assert created == ["sig-a", "sig-b"]
    assert prepared == ["sig-a", "sig-b"]
    assert reset == [3]
    assert closed == ["sig-a", "sig-b"]


def test_performance_counters_accumulate_without_pointer_changes() -> None:
    counters = DeviceCounterAccumulator(("trials", "errors"), device="cpu")
    pointers = tuple(counters.tensor(name).data_ptr() for name in counters.names)
    counters.add({"trials": 10, "errors": torch.tensor(2)})
    counters.add({"trials": 5, "errors": 1})
    assert counters.host_snapshot() == {"trials": 15, "errors": 3}
    assert (
        tuple(counters.tensor(name).data_ptr() for name in counters.names) == pointers
    )
    counters.reset()
    assert counters.host_snapshot() == {"trials": 0, "errors": 0}


def test_every_performance_family_declares_and_uses_its_sweep_lifecycle() -> None:
    declarations = {
        ROOT / "src/aerial_lls/prach/performance.py": ("PERFORMANCE_SWEEP_CONTRACT",),
        ROOT / "src/aerial_lls/pucch/performance.py": ("PERFORMANCE_SWEEP_CONTRACT",),
        ROOT / "src/aerial_lls/srs/performance.py": ("PERFORMANCE_SWEEP_CONTRACT",),
        ROOT / "src/aerial_lls/pusch/catalogs/performance.py": (
            "SESSION_PERFORMANCE_SWEEP_CONTRACT",
            "MMIMO_PERFORMANCE_SWEEP_CONTRACT",
        ),
        ROOT / "src/aerial_lls/pdsch/performance.py": (
            "DOWNLINK_PERFORMANCE_SWEEP_CONTRACT",
            "COSIM_PERFORMANCE_SWEEP_CONTRACT",
        ),
    }
    for path, contracts in declarations.items():
        source = path.read_text(encoding="utf-8")
        assert "PerformanceSweepRunner" in source, path
        for contract in contracts:
            assert contract in source, f"{path}: missing {contract}"

    applications = ("prach", "pucch", "pusch", "srs", "pdsch")
    for channel in applications:
        path = (
            ROOT
            / f"src/aerial_lls/regression/applications/performance/testPerformance_{channel}.py"
        )
        source = path.read_text(encoding="utf-8")
        assert "run_performance_compatibility_campaign(" in source
        tree = ast.parse(source, filename=str(path))
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        assert not names.intersection(
            {
                "PucchPerformancePlan",
                "PuschMmimoPerformancePlan",
                "PuschPerformancePlan",
                "SrsCasePlan",
                "execute_performance_system",
                "execute_native_downlink",
                "execute_native_runsim",
            }
        )


def test_pattern_103_dlmix_exposes_atomic_channel_inventory() -> None:
    resolved = resolve_dlmix_case(7520)
    specs = downlink_allocation_specs(resolved.system)
    workflow = DownlinkCaseWorkflow(
        "dlmix",
        7520,
        int(resolved.system.carrier.mu),
        ue_count=int(resolved.system.SimCtrl.N_UE),
        allocation_specs=specs,
    )
    slot = resolve_downlink_slot(
        workflow, topology=SimulationTopology.with_ues(workflow.ue_count)
    )
    assert {value.channel for value in slot.allocations} == {
        "pdcch",
        "pdsch",
        "csirs",
        "bfw",
    }
    assert all(value.workflow is workflow for value in slot.allocations)
    assert any(len(value.related_ue_ids) > 1 for value in slot.allocations)
    assert any(
        value.external_producer and value.consumer_id == "bfw-0"
        for value in slot.dependencies
    )


def test_dlmix_typed_inventory_preserves_matlab_csirs_before_pdsch_order() -> None:
    resolved = resolve_dlmix_case(106)
    channels = tuple(
        spec.channel for spec in downlink_allocation_specs(resolved.system)
    )
    assert channels == ("pdcch", "pdcch", "csirs", "csirs", "pdsch", "pdsch")


def test_public_bfw_path_cannot_construct_the_numerical_plan() -> None:
    paths = (
        ROOT / "src/aerial_lls/bfw/catalogs/gentv.py",
        ROOT / "src/aerial_lls/regression/applications/gentv/testCompGenTV_bfw.py",
    )
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        assert "BfwCasePlan" not in names


def test_runsim_channel_processing_imports_stay_on_canonical_boundaries() -> None:
    forbidden = (
        "aerial_lls.regression.reference_tv",
        "aerial_lls.regression.applications",
    )
    for path in (ROOT / "src/aerial_lls/sim/runsim").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), (
                    f"RUNSIM alternate processing dependency: {path.name} -> "
                    f"{node.module}"
                )
    approved_plan_owners = {
        ("uplink_transmitter.py", "aerial_lls.pusch.workflow", "PuschCasePlan"),
        ("uplink_receiver.py", "aerial_lls.prach.workflow", "PrachCasePlan"),
        ("uplink_receiver.py", "aerial_lls.pucch.workflow", "PucchCasePlan"),
        ("uplink_receiver.py", "aerial_lls.pusch.workflow", "PuschMultiUePlan"),
        ("uplink_receiver.py", "aerial_lls.srs.workflow", "SrsCasePlan"),
    }
    observed_plan_owners = set()
    for path in (ROOT / "src/aerial_lls/sim/runsim").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            for name in (
                "PuschCasePlan",
                "PuschMultiUePlan",
                "PrachCasePlan",
                "PucchCasePlan",
                "SrsCasePlan",
            ):
                if any(alias.name == name for alias in node.names):
                    observed_plan_owners.add((path.name, node.module, name))
    assert observed_plan_owners == approved_plan_owners


def test_runsim_aggregate_uses_only_typed_child_contributions() -> None:
    path = ROOT / "src/aerial_lls/sim/runsim/native_executor.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    forbidden_symbols = {
        "UEtransmitter",
        "gNBreceiver",
        "gNbDlMacSendPduToPhy",
        "gNbDlPhyGenSig",
        "gNbDlGenTimeDomainSig",
        "UEreceiver",
        "collectData",
        "Channel",
        "addNoise",
    }
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names.intersection(forbidden_symbols)

    forbidden_modules = (
        "aerial_lls.channel",
        "aerial_lls.sim.runsim.uplink_receiver",
        "aerial_lls.sim.runsim.uplink_transmitter",
        "aerial_lls.sim.runsim.metrics",
        "aerial_lls.sim.slots.downlink_receiver",
        "aerial_lls.sim.slots.downlink_transmitter",
    )
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not any(module.startswith(forbidden_modules) for module in imported)


def test_runsim_artifacts_cross_only_the_post_commit_observer_boundary() -> None:
    runsim = ROOT / "src/aerial_lls/sim/runsim"
    plan_source = (runsim / "executor.py").read_text(encoding="utf-8")
    assert "capture_artifact_requests" not in plan_source
    assert "artifact_sink" not in plan_source

    numerical_sources = tuple(
        (runsim / name).read_text(encoding="utf-8")
        for name in (
            "contribution.py",
            "native_executor.py",
            "uplink_contribution.py",
            "uplink_receiver.py",
            "uplink_transmitter.py",
        )
    )
    assert all("artifact_sink" not in source for source in numerical_sources)

    for name in ("api.py", "multi_slot.py"):
        source = (runsim / name).read_text(encoding="utf-8")
        assert "capture_artifact_requests()" in source
        assert "_artifact_consumer" in source
        assert "aerial_lls.artifacts" not in source

    application = (ROOT / "src/aerial_lls/regression/runsim_application.py").read_text(
        encoding="utf-8"
    )
    assert "emit_runsim_artifact" not in application
    assert "GentvArtifactProjection" in application
    assert "FilesystemArtifactSink" in application


def test_runsim_child_registry_is_ordered_and_fail_closed() -> None:
    events: list[tuple[str, int]] = []

    class Child:
        def __init__(self, direction: str) -> None:
            self.direction = direction

        def execute(self, request, context) -> None:
            del context
            events.append((self.direction, request.slot_index))

    registry = RunSimContributionRegistry((Child("ul"), Child("dl")))
    request = RunSimSlotContributionRequest(
        allocation=object(),
        slot_system=object(),
        slot_index=3,
        multi_slot=True,
    )
    registry.execute("ul", request, object())
    registry.execute("dl", request, object())
    assert events == [("ul", 3), ("dl", 3)]
    assert tuple(
        child.direction for child in default_runsim_contributions().children
    ) == ("ul", "dl")

    with pytest.raises(ValueError, match="exactly ordered"):
        RunSimContributionRegistry((Child("dl"), Child("ul")))


def test_all_thin_channel_commands_are_installed() -> None:
    import tomllib

    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["scripts"]
    expected = {
        "testCompGenTV_ssb",
        "testCompGenTV_pdcch",
        "testCompGenTV_pdsch",
        "testCompGenTV_csirs",
        "testPerformance_pdsch",
    }
    assert expected <= set(scripts)
