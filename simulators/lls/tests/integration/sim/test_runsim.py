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

"""RUNSIM YAML and compatibility-boundary tests."""

from __future__ import annotations

import importlib
import re
from contextlib import nullcontext
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from aerial_lls.catalogs.mixed_downlink import compact_dlmix_case_ids
from aerial_lls.catalogs.mixed_uplink import compact_ulmix_case_ids
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.regression.launch_patterns.catalog import (
    general_launch_pattern_cases,
    write_general_launch_pattern,
    write_poc2_launch_patterns,
)
from aerial_lls.regression.launch_patterns.genLaunchPatternFile import (
    genLaunchPatternFile,
)
from aerial_lls.regression.launch_patterns.genLP_POC2 import genLP_POC2
from aerial_lls.regression.regression_profile import coverage_profile
from aerial_lls.regression.runsim_harq import export_harq_configs
from aerial_lls.regression.runsim_regression import runsim_profile
from aerial_lls.runtime import DeviceContext, ExecutionPolicy, RuntimeTelemetry
from aerial_lls.sim.errors import ScenarioSchemaError
from aerial_lls.sim.runsim.api import (
    _runtime_yaml_values,
    _validate_runtime_document,
    runSim,
)
from aerial_lls.sim.runsim.configuration import (
    ConfigurationDelta,
    resolve_runsim_configuration,
    resolve_runsim_observation,
    resolve_runsim_workload,
    typed_uplink_slot,
    uses_legacy_csi2_metadata,
)
from aerial_lls.sim.runsim.configuration import (
    ResolvedRunSimConfiguration as ResolvedRunSimConfiguration,
)
from aerial_lls.sim.runsim.executor import RunSimPlan, RunSimWorkflow
from aerial_lls.sim.runsim.multi_slot import _resolve_schedule_config
from tests._paths import PROJECT_ROOT


def test_runtime_yaml_values_restore_integral_indices() -> None:
    assert _runtime_yaml_values({"a": 1.0, "b": [2.0, 2.5]}) == {
        "a": 1,
        "b": [2, 2.5],
    }


def test_yaml_view_preserves_empty_ml_model_path_as_string() -> None:
    from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view

    system = struct(
        SimCtrl=struct(
            negTV=struct(enable=0, channel=[]),
            genTV=struct(slotIdx=0),
            alg=struct(LDPC_DMI_ML_model_path=""),
        ),
        carrier=struct(),
        pusch=[],
        pdsch=[],
        pdcch=[],
    )

    view = syspar_yaml_view(system)

    assert view.SimCtrl.alg.LDPC_DMI_ML_model_path == ""


def test_runsim_restore_republishes_control_and_rng_context() -> None:
    from aerial_lls.interop.matlab.payload import matlab_global_rng
    from aerial_lls.runtime.configuration_context import getSimCtrl, setSimCtrl
    from aerial_lls.sim.runsim.contribution import RunSimExecutionContext
    from aerial_lls.sim.runsim.native_executor import (
        NativeRunSimExecution,
        restore_native_runsim,
        snapshot_native_runsim,
    )

    original_rng = struct(marker="before")
    control = struct(marker="before", matlabRngStream=original_rng)
    system = struct(SimCtrl=control)
    context = RunSimExecutionContext(
        configuration=None,
        runtime_state=struct(),
        owners=None,
        system=system,
        control=control,
        users=[],
        gnb=struct(),
        uplink_channels=[],
        downlink_channels=[],
        interferers=[],
    )
    prepared = NativeRunSimExecution(
        configuration=None,
        owners=None,
        contributions=None,
        context=context,
        base_tv_name="tv",
    )
    setSimCtrl(control)
    snapshot = snapshot_native_runsim(prepared)
    control.marker = "preflight-mutated"
    control.matlabRngStream = struct(marker="preflight-mutated")

    restore_native_runsim(prepared, snapshot)

    assert getSimCtrl() is prepared.context.control
    assert getSimCtrl().marker == "before"
    assert matlab_global_rng() is prepared.context.control.matlabRngStream


@pytest.mark.parametrize("case_id", (505, 7520))
def test_runsim_syspar_ingestion_matches_ulmix_native_requests(case_id: int) -> None:
    """RUNSIM and ULMIX must not maintain independent UL field mappings."""

    from aerial_lls.catalogs.mixed_uplink import (
        build_ulmix_case_config,
        resolve_ulmix_case,
    )

    expected = build_ulmix_case_config(case_id)
    source = resolve_ulmix_case(case_id).system
    accepted = typed_uplink_slot(source)
    # Cell-config table indices are catalog metadata rather than numerical
    # SysPar state; arbitrary YAML legitimately uses the zero sentinel.
    assert replace(accepted.mixed, configuration_provenance=None) == replace(
        expected, cell_config_index=0, configuration_provenance=None
    )
    assert (
        accepted.mixed.configuration_provenance.authored_identity
        == expected.configuration_provenance.authored_identity
    )
    assert (accepted.prach is not None) == (expected.prach is not None)
    assert (accepted.pucch is not None) == (expected.pucch is not None)
    assert len(accepted.pusch) == len(expected.pusch)
    assert (accepted.srs is not None) == (expected.srs is not None)


def test_runsim_srs_ingestion_defaults_optional_estimate_buffer() -> None:
    """Generic YAML SRS does not require ULMIX-only buffer metadata."""

    from aerial_lls.sim.configuration.initSysPar import initSysPar

    allocation = struct(
        dl=0,
        ul=1,
        ssb=0,
        pdcch=0,
        pdsch=0,
        csirs=0,
        prach=0,
        pucch=0,
        pusch=0,
        srs=1,
        bfw=0,
    )
    system = initSysPar(allocation)
    system.srs[0].pop("srsChestBufferIndex", None)
    accepted = typed_uplink_slot(system)
    assert accepted.srs is not None
    assert accepted.srs.config.pdus[0].estimate_buffer_index == (
        int(system.srs[0].RNTI) - 1
    )


def test_runsim_pusch_ingestion_preserves_noncontiguous_dmrs_ports() -> None:
    """Capture YAML may assign noncontiguous DMRS ports to adjacent layers."""

    from aerial_lls.sim.configuration.initSysPar import initSysPar

    allocation = struct(
        dl=0,
        ul=1,
        ssb=0,
        pdcch=0,
        pdsch=0,
        csirs=0,
        prach=0,
        pucch=0,
        pusch=1,
        srs=0,
        bfw=0,
    )
    system = initSysPar(allocation)
    system.pusch[0].nrOfLayers = 2
    system.pusch[0].portIdx = [0, 2]
    accepted = typed_uplink_slot(system)
    assert accepted.pusch[0].config.dmrs.port_indices == (1, 3)


def test_runsim_pusch_scalar_dmrs_port_expands_across_layers() -> None:
    """A scalar YAML port is the first port of a contiguous layer range."""

    from aerial_lls.sim.configuration.initSysPar import initSysPar

    allocation = struct(
        dl=0,
        ul=1,
        ssb=0,
        pdcch=0,
        pdsch=0,
        csirs=0,
        prach=0,
        pucch=0,
        pusch=1,
        srs=0,
        bfw=0,
    )
    system = initSysPar(allocation)
    system.pusch[0].nrOfLayers = 2
    system.pusch[0].portIdx = 0
    accepted = typed_uplink_slot(system)
    assert accepted.pusch[0].config.dmrs.port_indices == (1, 2)


@pytest.mark.parametrize(
    ("enabled", "configured", "expected"),
    (
        (1, 9, (9,)),
        (1, [14, 9], (14, 9)),
        (0, 9, (9,)),
    ),
)
def test_runsim_capture_compression_widths_accept_scalar_and_list(
    enabled, configured, expected
) -> None:
    """Capture YAML supports either one BFP width or the default width list."""

    from aerial_lls.sim.runsim.uplink_receiver import _capture_compression_widths

    sim_ctrl = struct(
        capSamp=struct(enable=enabled, isComp=1),
        oranComp=struct(iqWidth=configured),
    )
    assert _capture_compression_widths(sim_ctrl) == expected


def test_runsim_cfg_list_converts_only_explicit_dynamic_csi2_metadata() -> None:
    ordinary = struct(pusch=[struct(pduBitmap=35, calcCsi2Size_nPart1Prms=[0] * 16)])
    harq = struct(pusch=[struct(pduBitmap=35, calcCsi2Size_nPart1Prms=[[1], [0]])])

    assert uses_legacy_csi2_metadata(ordinary, multi_slot=False)
    assert not uses_legacy_csi2_metadata(ordinary, multi_slot=True)
    assert uses_legacy_csi2_metadata(harq, multi_slot=True)


def _pusch_system():
    from aerial_lls.sim.configuration.initSysPar import initSysPar

    return initSysPar(
        struct(
            dl=0,
            ul=1,
            ssb=0,
            pdcch=0,
            pdsch=0,
            csirs=0,
            prach=0,
            pucch=0,
            pusch=1,
            srs=0,
            bfw=0,
        )
    )


def test_runsim_resolution_is_immutable_repeatable_and_isolated() -> None:
    first = resolve_runsim_configuration(_pusch_system(), source="fixture")
    second = resolve_runsim_configuration(_pusch_system(), source="fixture")
    assert first.signature_sha256 == second.signature_sha256
    assert (
        first.signature_sha256
        == resolve_runsim_configuration(
            _pusch_system(), source="another-entry-name"
        ).signature_sha256
    )
    assert first.topology.topology_sha256 == second.topology.topology_sha256
    assert first.provenance.event("runsim.source").origin == "authored"
    assert (
        first.provenance.event("runsim.components.system.frame_count").origin
        == "normalized"
    )
    with pytest.raises(FrozenInstanceError):
        first.signature_sha256 = "mutable"  # type: ignore[misc]

    left = first.materialize_runtime()
    right = first.materialize_runtime()
    left.system.SimCtrl.N_UE = 99
    assert right.system.SimCtrl.N_UE != 99
    assert first.materialize_runtime().system.SimCtrl.N_UE != 99


def test_multislot_resolution_has_one_stable_typed_workflow_contract() -> None:
    schedule = [
        struct(SysParUl=_pusch_system()),
        struct(SysParUl=_pusch_system()),
    ]
    resolved = resolve_runsim_configuration(schedule, source="schedule.yaml")
    assert resolved.logical_slot_count == 2
    assert len(resolved.components.mac) == 2
    assert len(resolved.components.uplink_slots) == 2
    assert all(value is not None for value in resolved.components.uplink_slots)
    assert resolved.topology.ue_ids == ("ue-0",)


def test_single_system_resolution_preserves_runsim_campaign_cardinality() -> None:
    complete_frame = _pusch_system()
    complete_frame.SimCtrl.N_slot_run = 0
    resolved = resolve_runsim_configuration(complete_frame, source="fixture")
    timing = resolved.components.system
    expected = (
        timing.frame_count * timing.subframes_per_frame * timing.slots_per_subframe
    )
    assert resolved.logical_slot_count == expected
    assert tuple(slot.ordinal for slot in resolved.slots) == tuple(range(expected))

    early_stop = _pusch_system()
    early_stop.SimCtrl.N_slot_run = 4
    resolved = resolve_runsim_configuration(early_stop, source="fixture")
    assert resolved.logical_slot_count == 4
    assert tuple(
        (slot.frame, slot.subframe, slot.slot_in_subframe) for slot in resolved.slots
    ) == ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1))


def test_runsim_signature_changes_with_resolved_configuration() -> None:
    original = _pusch_system()
    changed = _pusch_system()
    changed.SimCtrl.N_frame += 1
    assert (
        resolve_runsim_configuration(original, source="fixture").signature_sha256
        != resolve_runsim_configuration(changed, source="fixture").signature_sha256
    )


def test_runsim_output_root_is_block3_only_and_not_in_plan_identity(
    tmp_path: Path,
) -> None:
    first = _pusch_system()
    second = _pusch_system()
    first.SimCtrl.genTV.enable = 1
    second.SimCtrl.genTV.enable = 1
    first.SimCtrl.genTV.tvDirName = str(tmp_path / "first")
    second.SimCtrl.genTV.tvDirName = str(tmp_path / "second")

    first_observation = resolve_runsim_observation(first)
    second_observation = resolve_runsim_observation(second)
    first_resolved = resolve_runsim_configuration(first, source="fixture")
    second_resolved = resolve_runsim_configuration(second, source="fixture")

    assert first_resolved.signature_sha256 == second_resolved.signature_sha256
    assert first_resolved.materialize_runtime().system.SimCtrl.genTV.tvDirName == "."
    assert not hasattr(first_resolved.components, "artifacts")
    assert first_observation.spec.output_root == tmp_path / "first"
    assert second_observation.spec.output_root == tmp_path / "second"

    from aerial_lls.runtime import Block1SourceKind

    boundary = resolve_runsim_workload(
        first,
        execution_policy=ExecutionPolicy(device="cpu", mode="eager"),
        source="typed:audit",
        source_kind=Block1SourceKind.TYPED,
    )
    assert boundary.workload.resolved.signature_sha256 == (
        first_resolved.signature_sha256
    )
    assert tuple(run.value for run in boundary.workload.runs) == (
        boundary.workload.resolved.slots
    )
    assert boundary.observation.output_root == tmp_path / "first"


def test_runsim_resolution_distinguishes_authored_and_defaulted_fields() -> None:
    resolved = resolve_runsim_configuration(
        _pusch_system(),
        source="fixture.yaml",
        authored_paths=(("SimCtrl.N_frame",),),
    )
    assert (
        resolved.provenance.event("runsim.configuration[0].SimCtrl.N_frame").origin
        == "authored"
    )
    assert (
        resolved.provenance.event("runsim.configuration[0].SimCtrl.N_slot_run").origin
        == "defaulted"
    )


def test_runsim_workflow_requires_resolved_configuration() -> None:
    resolved = resolve_runsim_configuration(_pusch_system(), source="fixture")
    workflow = RunSimWorkflow(
        resolved, resolved.signature_sha256, ue_count=resolved.ue_count
    )
    assert workflow.configuration is resolved
    with pytest.raises(TypeError, match="resolved configuration"):
        RunSimWorkflow(object(), "legacy")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must match"):
        RunSimWorkflow(resolved, "unstable")


def test_runsim_plan_tracks_transactional_multislot_tensor_state() -> None:
    resolved = resolve_runsim_configuration(_pusch_system(), source="fixture")
    workflow = RunSimWorkflow(
        resolved,
        resolved.signature_sha256,
        logical_slot_count=2,
        ue_count=resolved.ue_count,
        simulator=lambda _system: "accepted",
    )
    policy = ExecutionPolicy()
    plan = RunSimPlan(
        workflow,
        policy,
        context=DeviceContext.create(policy),
        telemetry=RuntimeTelemetry(),
    )
    plan.run(None)
    assert plan.persistent_state.tensor("slot_index").item() == 2
    assert plan.persistent_state.generation == 1
    assert plan.graph_supported
    assert plan.graph_blockers == ()
    snapshot = plan.snapshot_runtime_state()
    plan.run(None)
    assert plan.persistent_state.tensor("slot_index").item() == 4
    plan.restore_runtime_state(snapshot)
    assert plan.persistent_state.tensor("slot_index").item() == 2
    assert plan.persistent_state.generation == 1


def test_runsim_campaign_commits_each_logical_slot_through_common_executor(
    monkeypatch,
) -> None:
    from aerial_lls.sim import SimulationSession
    from aerial_lls.sim.runsim.executor import (
        RunSimWorkflowDriver,
        execute_prepared_runsim_campaign,
        prepare_runsim_campaign,
    )

    schedule = [
        struct(SysParUl=_pusch_system()),
        struct(SysParUl=_pusch_system()),
    ]
    resolved = resolve_runsim_configuration(schedule, source="schedule.yaml")
    workflow = RunSimWorkflow(
        resolved,
        resolved.signature_sha256,
        logical_slot_count=resolved.logical_slot_count,
        ue_count=resolved.ue_count,
        simulator=lambda system: system,
    )
    with SimulationSession(
        ExecutionPolicy(),
        topology=resolved.topology,
        channel_drivers=(RunSimWorkflowDriver(),),
        rng_shadow_validation=False,
    ) as session:
        prepared = prepare_runsim_campaign(session, workflow, reusable=True)
        snapshots = 0
        original_snapshot = RunSimPlan.snapshot_runtime_state

        def track_snapshot(plan):
            nonlocal snapshots
            snapshots += 1
            return original_snapshot(plan)

        monkeypatch.setattr(RunSimPlan, "snapshot_runtime_state", track_snapshot)
        execution = execute_prepared_runsim_campaign(session, prepared)
        assert execution.accepted.raw is not None
        assert prepared.reusable
        assert session.sealed
        assert session.clock.absolute_slot == 2
        assert len(session.results.records) == 2
        assert session.channel_state("runsim").version == 2
        counters = session.device_runtime.telemetry.snapshot().counters
        assert counters["preparation_count"] == 1
        assert counters["prepare_reuse_count"] >= 1
        assert counters["plan_preflight_count"] == 1
        assert counters["runsim_preflight_slot_count"] == 2
        assert counters["simulation_session_seal_count"] == 1
        assert snapshots == 2


def test_eager_runsim_campaign_executes_once_without_speculative_preflight(
    monkeypatch,
) -> None:
    from aerial_lls.sim import SimulationSession
    from aerial_lls.sim.runsim.executor import (
        RunSimWorkflowDriver,
        execute_prepared_runsim_campaign,
        prepare_runsim_campaign,
    )

    schedule = [
        struct(SysParUl=_pusch_system()),
        struct(SysParUl=_pusch_system()),
    ]
    resolved = resolve_runsim_configuration(schedule, source="schedule.yaml")
    calls: list[int] = []

    def simulator(system: object) -> object:
        calls.append(len(calls))
        return system

    workflow = RunSimWorkflow(
        resolved,
        resolved.signature_sha256,
        logical_slot_count=resolved.logical_slot_count,
        ue_count=resolved.ue_count,
        simulator=simulator,
    )
    with SimulationSession(
        ExecutionPolicy(mode="eager"),
        topology=resolved.topology,
        channel_drivers=(RunSimWorkflowDriver(),),
        rng_shadow_validation=False,
    ) as session:
        prepared = prepare_runsim_campaign(session, workflow)
        assert not prepared.reusable
        assert not session.sealed
        monkeypatch.setattr(
            RunSimPlan,
            "snapshot_runtime_state",
            lambda _plan: pytest.fail(
                "one-shot RUNSIM must not snapshot every logical slot"
            ),
        )
        execution = execute_prepared_runsim_campaign(session, prepared)
        assert execution.accepted.raw is not None
        assert calls == [0, 1]
        assert session.clock.absolute_slot == 2
        counters = session.device_runtime.telemetry.snapshot().counters
        assert counters["simulation_session_deferred_preflight_count"] == 1
        assert counters["runsim_one_shot_campaign_prepare_count"] == 1
        assert counters["runsim_one_shot_campaign_execute_count"] == 1
        assert counters["runsim_one_shot_snapshot_skip_count"] == 1
        assert counters.get("plan_preflight_count", 0) == 0
        assert counters.get("simulation_session_seal_count", 0) == 0
        with pytest.raises(RuntimeError, match="already been consumed"):
            execute_prepared_runsim_campaign(session, prepared)


def test_one_shot_runsim_failure_discards_session_without_plan_restore(
    monkeypatch,
) -> None:
    from aerial_lls.sim import SimulationSession
    from aerial_lls.sim.runsim.executor import (
        RunSimWorkflowDriver,
        execute_prepared_runsim_campaign,
        prepare_runsim_campaign,
    )

    schedule = [
        struct(SysParUl=_pusch_system()),
        struct(SysParUl=_pusch_system()),
    ]
    resolved = resolve_runsim_configuration(schedule, source="schedule.yaml")
    calls = 0

    def simulator(system: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected one-shot failure")
        return system

    workflow = RunSimWorkflow(
        resolved,
        resolved.signature_sha256,
        logical_slot_count=resolved.logical_slot_count,
        ue_count=resolved.ue_count,
        simulator=simulator,
    )
    session = SimulationSession(
        ExecutionPolicy(mode="eager"),
        topology=resolved.topology,
        channel_drivers=(RunSimWorkflowDriver(),),
        rng_shadow_validation=False,
    )
    prepared = prepare_runsim_campaign(session, workflow, reusable=False)
    snapshots = 0

    def track_snapshot(_plan):
        nonlocal snapshots
        snapshots += 1
        return None

    monkeypatch.setattr(RunSimPlan, "snapshot_runtime_state", track_snapshot)
    with pytest.raises(RuntimeError, match="injected one-shot failure"):
        execute_prepared_runsim_campaign(session, prepared)

    assert calls == 2
    assert snapshots == 0
    assert session.closed
    counters = session.device_runtime.telemetry.snapshot().counters
    assert counters["slot_transaction_abort_count"] == 1
    assert counters["slot_transaction_discard_session_count"] == 1


def test_configuration_delta_is_typed_and_validated() -> None:
    assert (
        ConfigurationDelta(
            absolute_slot=0, frame=0, subframe=0, slot_in_subframe=0, direction="ul"
        ).direction
        == "ul"
    )
    with pytest.raises(ValueError, match="nonnegative"):
        ConfigurationDelta(
            absolute_slot=-1, frame=0, subframe=0, slot_in_subframe=0, direction="ul"
        )
    with pytest.raises(ValueError, match="ul or dl"):
        ConfigurationDelta(
            absolute_slot=0, frame=0, subframe=0, slot_in_subframe=0, direction="mixed"
        )


def test_runsim_yaml_rejects_unknown_top_level_fields() -> None:
    defaults = _pusch_system()
    with pytest.raises(ScenarioSchemaError, match="unknown RUNSIM YAML fields"):
        _validate_runtime_document({"unsupportedOwner": {}}, defaults)


def test_native_executor_has_no_legacy_configuration_imports() -> None:
    source = (PROJECT_ROOT / "src/aerial_lls/sim/runsim/native_executor.py").read_text(
        encoding="utf-8"
    )
    for forbidden in (
        "initSysPar",
        "updateAlloc",
        "updateCarrier",
        "updateUE",
        "updategNB",
        "legacy_config_adapter",
    ):
        assert forbidden not in source


def test_schedule_config_prefers_schedule_sibling(tmp_path: Path) -> None:
    schedule = tmp_path / "cfg_list.yaml"
    config = tmp_path / "slot.yaml"
    config.write_text("testAlloc: {}\n", encoding="utf-8")
    assert _resolve_schedule_config(schedule, "slot.yaml") == config


def test_runsim_applies_tv_and_capture_overrides(monkeypatch, tmp_path: Path) -> None:
    from aerial_lls.sim.configuration.initSysPar import initSysPar
    from aerial_lls.sim.runsim.configuration import ResolvedRunSimConfiguration

    allocation = struct(
        dl=0,
        ul=1,
        ssb=0,
        pdcch=0,
        pdsch=0,
        csirs=0,
        prach=0,
        pucch=0,
        pusch=1,
        srs=0,
        bfw=0,
    )
    system = initSysPar(allocation)
    system.SimCtrl.seed = 7
    monkeypatch.setattr(
        "aerial_lls.sim.runsim.api.initSysPar", lambda *args, **kwargs: system
    )
    monkeypatch.setattr("aerial_lls.sim.runsim.api.ReadYaml", lambda path: {})
    monkeypatch.setattr(
        "aerial_lls.sim.runsim.api.updateStruct",
        lambda destination, source: destination,
    )
    monkeypatch.setattr("aerial_lls.sim.runsim.api.updateAlgFlag", lambda value: value)
    monkeypatch.setattr(
        "aerial_lls.sim.runsim.api.reset_matlab_global_rng",
        lambda seed, generator: struct(seed=seed, generator=generator),
    )
    native_calls = []

    def execute_native(value, owners):
        del owners
        assert isinstance(value, ResolvedRunSimConfiguration)
        native_calls.append(value.signature_sha256)
        return value.materialize_runtime().system, [], struct()

    class PreparedNative:
        pass

    monkeypatch.setattr(
        "aerial_lls.sim.runsim.executor.prepare_native_runsim",
        lambda value, owners: PreparedNative(),
    )
    monkeypatch.setattr(
        "aerial_lls.sim.runsim.executor.snapshot_native_runsim",
        lambda prepared: prepared,
    )
    monkeypatch.setattr(
        "aerial_lls.sim.runsim.executor.restore_native_runsim",
        lambda prepared, snapshot: None,
    )
    monkeypatch.setattr(
        "aerial_lls.sim.runsim.executor.execute_native_runsim_slot",
        lambda prepared, slot: execute_native(
            resolve_runsim_configuration(system, source="test-hook"), object()
        ),
    )
    monkeypatch.setattr("aerial_lls.sim.runsim.api.checkDetError", lambda *args: 0)

    error, accepted, _, _ = runSim(
        tmp_path / "input.yaml", "TVnr_RUNSIM", "capture.txt"
    )
    assert error == 0
    assert accepted.SimCtrl.genTV.enable == 1
    assert accepted.SimCtrl.genTV.TVname == "TVnr_RUNSIM"
    assert accepted.SimCtrl.genTV.slotIdx == [0]
    assert accepted.SimCtrl.capSamp.fileName == "capture.txt"
    assert accepted.SimCtrl.enableUeRx == 1
    assert accepted.SimCtrl.matlabRngStream.generator == "threefry"
    # One-shot eager execution must not duplicate the numerical workload.
    assert len(native_calls) == 1
    assert len(native_calls[0]) == 64


def test_runsim_level1_profile_uses_supported_generator_wave() -> None:
    profile = runsim_profile(1)
    full = runsim_profile(0)
    assert profile.pcap == (
        "pusch",
        "uciOnPusch",
        "prach",
        "ssb",
        "pdcch",
        "pdsch",
    )
    assert not profile.run_perf_ss_json
    assert not profile.run_perf_ss_bwc
    assert profile.perf_bands == ()
    assert profile.vf_ueg_sheets == ()
    assert not profile.run_perf_example
    assert not profile.run_perf_vf
    assert not profile.run_cuphycp
    assert not profile.run_lp_cuphycp
    assert profile.lp_poc2_case_set == "compact"
    assert full.lp_poc2_case_set == "full"
    assert full.pcap == profile.pcap
    assert full.launch_pattern_cases == profile.launch_pattern_cases
    assert profile.launch_pattern_cases == tuple(range(1, 2008))
    assert profile.run_nvbug


def test_bwc_parallelizes_only_rng_independent_f14_cases(monkeypatch) -> None:
    from aerial_lls.regression.launch_patterns import genCfgTV_perf_ss_bwc as module

    cases = [
        ("F14 - PDSCH", "F14-DS-01", [1]),
        ("F14 - PDSCH", "F14-DS-02", [2]),
    ]
    calls = []
    serial = []

    def run_calls(payloads, workers, *, chunksize):
        calls.extend(payloads)
        assert workers == 4
        assert chunksize == 1
        return [(0, "first\n"), (1, "second\n")]

    monkeypatch.setattr(module, "run_case_calls", run_calls)
    monkeypatch.setattr(module, "replay_output", lambda value: None)
    monkeypatch.setattr(
        module,
        "_execute_bwc_case",
        lambda *case: serial.append(case) or 0,
    )

    assert module._execute_bwc_cases(cases, 4, parallel=True) == 1
    assert [payload[2] for payload in calls] == cases
    assert serial == []

    assert module._execute_bwc_cases(cases, 4, parallel=False) == 0
    assert serial == cases


def test_bwc_authors_extension_free_stem_for_artifact_api(
    monkeypatch, tmp_path: Path
) -> None:
    from aerial_lls.regression.launch_patterns import genCfgTV_perf_ss_bwc as module

    system = module.initSysPar(
        module.struct(
            dl=1,
            ul=0,
            ssb=0,
            pdcch=0,
            pdsch=0,
            csirs=0,
            prach=0,
            pucch=0,
            pusch=0,
            srs=0,
            bfw=1,
        )
    )
    observed = []

    def execute(value, owners):
        value.SimCtrl.results = module.struct(bfw=[module.struct(minBfSinr=30)])
        return module.struct(SysPar=value)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "initSysPar", lambda *args, **kwargs: system)
    monkeypatch.setattr(
        module, "prepare_native_downlink", lambda value, **kwargs: value
    )
    monkeypatch.setattr(
        module,
        "execute_native_downlink",
        execute,
    )
    monkeypatch.setattr(module, "capture_artifact_requests", lambda: nullcontext(()))
    monkeypatch.setattr(
        module,
        "emit_artifact_sequence",
        lambda artifacts: observed.append(system.SimCtrl.genTV.TVname),
    )

    values = [0] * 14
    values[2], values[3], values[4] = 8, 4, 48
    values[12], values[13] = 2, 2
    assert module._execute_bwc_case("F09 - PDSCH", "F09-DS-03", values) == 0
    assert observed == ["bfw2_TV_cuphy_F09-BW-03_slot0_MIMO4x8_PRB48"]


def test_all_general_launch_pattern_documents_are_registered() -> None:
    cases = general_launch_pattern_cases()
    assert len(cases) == 239
    assert min(cases) == 1
    assert max(cases) == 2007


def test_nr_sim_90608_uses_slot_specific_ul_bfw_tvs(tmp_path: Path) -> None:
    path = write_general_launch_pattern(608, tmp_path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    schedule = {
        int(row["slot"]): row["config"][0]["channels"] for row in document["SCHED"]
    }
    assert schedule[23] == ["TVnr_9279_gNB_FAPI_s0.h5"]
    assert schedule[24][0] == "TVnr_9821_gNB_FAPI_s0.h5"
    assert schedule[33] == ["TVnr_9823_gNB_FAPI_s0.h5"]
    assert schedule[34][0] == "TVnr_9825_gNB_FAPI_s0.h5"


def test_nr_sim_90637_reuses_the_matlab_bfw_tv(tmp_path: Path) -> None:
    path = write_general_launch_pattern(637, tmp_path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    schedule = {
        int(row["slot"]): row["config"][0]["channels"] for row in document["SCHED"]
    }
    assert schedule[24][0] == "TVnr_9279_gNB_FAPI_s0.h5"
    assert schedule[33] == ["TVnr_9279_gNB_FAPI_s0.h5"]
    assert schedule[34][0] == "TVnr_9279_gNB_FAPI_s0.h5"


def test_general_launch_pattern_parallel_output_matches_serial(
    tmp_path: Path,
) -> None:
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    cases = (2, 7, 11, 12)
    genLaunchPatternFile(cases, tv_dir=serial, workers=1)
    genLaunchPatternFile(cases, tv_dir=parallel, workers=4)
    assert {path.name: path.read_bytes() for path in serial.glob("*.yaml")} == {
        path.name: path.read_bytes() for path in parallel.glob("*.yaml")
    }


def test_poc2_parallel_output_matches_serial(tmp_path: Path) -> None:
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    genLP_POC2(52.1, tv_dir=serial, workers=1)
    genLP_POC2(52.1, tv_dir=parallel, workers=4)
    assert {path.name: path.read_bytes() for path in serial.glob("*.yaml")} == {
        path.name: path.read_bytes() for path in parallel.glob("*.yaml")
    }


def test_full_poc2_catalog_tracks_expanded_qa_inventory(tmp_path: Path) -> None:
    paths = write_poc2_launch_patterns("full", tmp_path)
    names = {path.name for path in paths}

    assert len(paths) == 631
    assert "launch_pattern_F08_15C_48.yaml" in names
    assert "launch_pattern_F08_16C_49.yaml" in names
    assert "launch_pattern_F08_10C_50.yaml" in names
    assert "launch_pattern_F08_16C_56.yaml" in names
    assert "launch_pattern_F08_20C_61.yaml" in names
    assert "launch_pattern_F08_40C_103.yaml" in names
    assert "launch_pattern_F08_18C_107.yaml" in names
    assert {
        "launch_pattern_F08_1C_109.yaml",
        "launch_pattern_F08_1C_110.yaml",
        "launch_pattern_F08_6C_203.yaml",
    } <= names
    assert {
        "launch_pattern_F08_2C_109.yaml",
        "launch_pattern_F08_2C_110.yaml",
        "launch_pattern_F08_7C_203.yaml",
    }.isdisjoint(names)


def test_compact_poc2_catalog_uses_live_pattern_103_cell_limit(
    tmp_path: Path,
) -> None:
    (tmp_path / "launch_pattern_F08_21C_103.yaml").write_text("stale")
    (tmp_path / "launch_pattern_F08_24C_103.yaml").write_text("stale")
    (tmp_path / "launch_pattern_F08_1C_61.yaml").write_text("stale")
    (tmp_path / "launch_pattern_F08_20C_65a.yaml").write_text("stale")
    paths = write_poc2_launch_patterns("compact", tmp_path)
    names = {path.name for path in paths}

    assert len(paths) == 188
    assert "launch_pattern_F08_40C_103.yaml" in names
    assert "launch_pattern_F08_21C_103.yaml" in names
    assert not tuple(tmp_path.glob("launch_pattern_F08_*C_61.yaml"))
    assert (tmp_path / "launch_pattern_F08_24C_103.yaml").exists()
    assert not (tmp_path / "launch_pattern_F08_20C_65a.yaml").exists()
    assert "launch_pattern_F08_6C_203.yaml" in names
    assert {
        "launch_pattern_F08_1C_109.yaml",
        "launch_pattern_F08_1C_110.yaml",
        "launch_pattern_F08_7C_203.yaml",
    }.isdisjoint(names)


def test_translated_pattern_103_uses_current_tv_ranges(tmp_path: Path) -> None:
    genLP_POC2(103, 1, tv_dir=tmp_path)
    document = yaml.safe_load((tmp_path / "launch_pattern_F08_1C_103.yaml").read_text())

    assert document["Cell_Configs"] == ["TVnr_DLMIX_7520_gNB_FAPI_s0.h5"]
    assert document["UL_Cell_Configs"] == ["TVnr_ULMIX_8752_gNB_FAPI_s0.h5"]
    assert document["SCHED"][3]["config"][0]["channels"] == [
        "TVnr_DLMIX_7600_gNB_FAPI_s0.h5"
    ]
    assert document["SCHED"][35]["config"][0]["channels"] == [
        "TVnr_ULMIX_8832_gNB_FAPI_s0.h5"
    ]


def test_level1_compact_profile_covers_pattern_103_tv_references(
    tmp_path: Path,
) -> None:
    genLP_POC2(103, 12, tv_dir=tmp_path)
    document = yaml.safe_load(
        (tmp_path / "launch_pattern_F08_12C_103.yaml").read_text()
    )
    referenced: dict[str, set[int]] = {"dlmix": set(), "ulmix": set()}
    filename = re.compile(r"^TVnr_(DLMIX|ULMIX)_(\d+)_gNB_FAPI_s\d+\.h5$")

    def collect(value: object) -> None:
        if isinstance(value, dict):
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)
        elif isinstance(value, str) and (match := filename.match(value)):
            referenced[match.group(1).lower()].add(int(match.group(2)))

    collect(document)
    profile = coverage_profile(1)

    assert profile.tv["dlmix"] == "compact"
    assert profile.tv["ulmix"] == "compact"
    assert referenced["dlmix"] <= set(compact_dlmix_case_ids())
    assert referenced["ulmix"] <= set(compact_ulmix_case_ids())


def test_translated_pattern_107_uses_fdd_dl_and_ul_tv_ranges(
    tmp_path: Path,
) -> None:
    genLP_POC2(107, 1, tv_dir=tmp_path)
    document = yaml.safe_load((tmp_path / "launch_pattern_F08_1C_107.yaml").read_text())
    assert document["Cell_Configs"] == ["TVnr_DLMIX_7640_gNB_FAPI_s0.h5"]
    assert document["UL_Cell_Configs"] == ["TVnr_ULMIX_8872_gNB_FAPI_s0.h5"]
    assert document["SCHED"][1]["config"][0]["channels"] == [
        "TVnr_DLMIX_7640_gNB_FAPI_s0.h5",
        "TVnr_ULMIX_8908_gNB_FAPI_s0.h5",
    ]
    assert "PRACH" in document["SCHED"][1]["config"][0]["type"]
    assert "CSI_RS" not in document["SCHED"][11]["config"][0]["type"]
    assert document["config_static_harq_proc_id"] == 1.0


def test_translated_pattern_61_uses_current_tv_ranges_and_channels(
    tmp_path: Path,
) -> None:
    genLP_POC2(61, 1, tv_dir=tmp_path)
    document = yaml.safe_load((tmp_path / "launch_pattern_F08_1C_61.yaml").read_text())

    assert document["Cell_Configs"] == ["TVnr_DLMIX_7872_gNB_FAPI_s0.h5"]
    assert document["UL_Cell_Configs"] == ["TVnr_ULMIX_3380_gNB_FAPI_s0.h5"]
    assert document["SCHED"][13]["config"][0]["channels"] == [
        "TVnr_DLMIX_8252_gNB_FAPI_s0.h5"
    ]
    assert document["SCHED"][5]["config"][0]["type"] == ["PUCCH", "PRACH"]
    assert document["SCHED"][55]["config"][0]["type"] == [
        "PUSCH",
        "PUCCH",
        "PRACH",
    ]


def test_translated_pattern_103_writes_complete_forty_cell_document(
    tmp_path: Path,
) -> None:
    genLP_POC2(103, 40, tv_dir=tmp_path)
    document = yaml.safe_load(
        (tmp_path / "launch_pattern_F08_40C_103.yaml").read_text()
    )
    assert len(document["Cell_Configs"]) == 40
    assert len(document["UL_Cell_Configs"]) == 40
    assert len(document["SCHED"]) == 40
    assert all(len(slot["config"]) == 40 for slot in document["SCHED"])


def test_genlp_poc2_generates_requested_translated_pattern_103_cells(
    tmp_path: Path,
) -> None:
    assert genLP_POC2(103, 2, tv_dir=tmp_path) == 0
    assert sorted(path.name for path in tmp_path.glob("*.yaml")) == [
        "launch_pattern_F08_1C_103.yaml",
        "launch_pattern_F08_2C_103.yaml",
    ]


def test_harq_export_covers_complete_40_slot_fixture(tmp_path: Path) -> None:
    paths = export_harq_configs(tmp_path)
    assert len(paths) == 44
    assert len(list(tmp_path.glob("cfg_HARQ_DLMIX_s*.yaml"))) == 32
    assert len(list(tmp_path.glob("cfg_HARQ_ULMIX_s*.yaml"))) == 12
    assert (tmp_path / "cfg_HARQ_DLMIX_s39.yaml").is_file()
    assert (tmp_path / "cfg_HARQ_ULMIX_s35.yaml").is_file()
    ulmix = yaml.safe_load(
        (tmp_path / "cfg_HARQ_ULMIX_s4.yaml").read_text(encoding="utf-8")
    )
    vectors = ulmix["pusch"][0]["calcCsi2Size_nPart1Prms"]
    assert vectors
    assert all(
        isinstance(value, list) and len(value) == 1 and not isinstance(value[0], list)
        for value in vectors
    )


def test_multislot_cli_tees_console_output(monkeypatch, tmp_path: Path) -> None:
    module = importlib.import_module("aerial_lls.test.runSim_multiSlot")
    service = importlib.import_module("aerial_lls.regression.runsim_application")
    common = importlib.import_module("aerial_lls.test._runsim_command")
    monkeypatch.setattr(
        common,
        "execution_policy",
        lambda args: SimpleNamespace(),
    )
    monkeypatch.setattr(
        service,
        "runSim_multiSlot",
        lambda schedule, tv_name, *, _policy: (
            print(f"schedule={schedule} tv={tv_name}") or 0,
            [],
            [],
            None,
        ),
    )

    assert (
        module.main(
            [
                "schedule.yaml",
                "--tv-name",
                "fixture",
                "--workdir",
                str(tmp_path),
                "--output",
                "multi-slot.log",
            ]
        )
        == 0
    )
    assert (tmp_path / "multi-slot.log").read_text(encoding="utf-8") == (
        "schedule=schedule.yaml tv=fixture\n"
    )


def test_multislot_cli_calls_the_canonical_service_without_signature_inspection(
    monkeypatch, tmp_path
):
    cli = importlib.import_module("aerial_lls.test.runSim_multiSlot")
    service = importlib.import_module("aerial_lls.regression.runsim_application")
    common = importlib.import_module("aerial_lls.test._runsim_command")
    policy = object()
    calls = []

    class Runner:
        @property
        def __signature__(self):
            raise AssertionError("the CLI must call the canonical service signature")

        def __call__(self, schedule, tv_name, *, _policy):
            calls.append((schedule, tv_name, _policy))
            return 0, [], [], None

    monkeypatch.setattr(service, "runSim_multiSlot", Runner())
    monkeypatch.setattr(common, "execution_policy", lambda args: policy)
    assert (
        cli.main(["schedule.yaml", "--tv-name", "fixture", "--workdir", str(tmp_path)])
        == 0
    )
    assert calls == [(Path("schedule.yaml"), "fixture", policy)]
