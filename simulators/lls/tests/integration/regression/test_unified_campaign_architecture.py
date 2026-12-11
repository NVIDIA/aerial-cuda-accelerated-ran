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

"""Fail-closed governance for the unified regression campaign boundary."""

from __future__ import annotations

import inspect
import pickle
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import aerial_lls.regression.applications.performance.run_perfsim as run_perfsim
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.regression import performance_campaign
from aerial_lls.regression.campaign import (
    CAMPAIGN_ADAPTERS,
    VALUE_OBSERVER,
    AcceptanceSpec,
    CampaignKind,
    CampaignObserverRef,
    CampaignPlan,
    CampaignScheduler,
    CampaignWorkItem,
    CaptureSpec,
    FailureMode,
    NumericalOutcome,
)
from aerial_lls.regression.campaign import (
    CampaignAdapterRef as CampaignAdapterRef,
)
from aerial_lls.regression.gentv_campaign import GENTV_ADAPTERS, GentvCaseRequest
from aerial_lls.regression.performance_campaign import (
    CompatibilityPerformanceCase,
    PerformancePointRequest,
    PerformanceReportRecord,
    PerformanceSweepResult,
    performance_campaign_plan,
    run_performance_compatibility_campaign,
    run_pusch_performance_point,
)
from aerial_lls.regression.regression_profile import coverage_profile
from aerial_lls.regression.runregression_gentv import (
    build_runregression_gentv_plan,
)
from aerial_lls.regression.runregression_performance import (
    _legacy_stage_lines,
    build_runregression_performance_plan,
    project_runregression_performance,
)
from aerial_lls.regression.runsim_campaign import build_runsim_campaign_plan
from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec
from aerial_lls.runtime.artifact_value import capture_h5_artifacts
from aerial_lls.runtime.gentv_materialization import (
    FrozenHostMapping,
    host_snapshot_graph,
)
from aerial_lls.runtime.numerical_policy import active_optimization_backend
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _active_backend_adapter(
    resolved: object,
    policy: ExecutionPolicy,
    sweep: object,
    capture: CaptureSpec,
) -> NumericalOutcome:
    del resolved, policy, sweep, capture
    return NumericalOutcome(active_optimization_backend())


BACKEND_ADAPTER = CAMPAIGN_ADAPTERS.register(
    "test.active-backend", __name__, "_active_backend_adapter"
)


def _global_rng_adapter(
    resolved: object,
    policy: ExecutionPolicy,
    sweep: object,
    capture: CaptureSpec,
) -> NumericalOutcome:
    del resolved, policy, sweep, capture
    from aerial_lls.interop.matlab.payload import matlab_global_rng

    return NumericalOutcome(float(matlab_global_rng().rand(1)[0]))


GLOBAL_RNG_ADAPTER = CAMPAIGN_ADAPTERS.register(
    "test.global-rng", __name__, "_global_rng_adapter"
)


@dataclass(frozen=True, slots=True)
class _Rejected:
    message: str = "rejected by test observer"

    @property
    def campaign_passed(self) -> bool:
        return False


def _reject_observer(item: object, execution: object) -> _Rejected:
    del item, execution
    return _Rejected()


REJECT_OBSERVER = CampaignObserverRef(
    name="reject",
    kind=ObservationKind.LOG,
    module=__name__,
    function="_reject_observer",
)


def _item(
    identity: str,
    *,
    policy: ExecutionPolicy,
    index: int,
    dependency: str | None = None,
    observer: CampaignObserverRef = VALUE_OBSERVER,
) -> CampaignWorkItem[object]:
    return CampaignWorkItem(
        identity=identity,
        stage="test",
        channel="test",
        kind=CampaignKind.PERFORMANCE,
        resolved=None,
        execution_policy=policy,
        observation=ObservationSpec(
            kinds=(ObservationKind.LOG,),
            host_materialize=True,
            destinations_managed_by_consumers=True,
        ),
        sweep=None,
        capture=CaptureSpec(),
        acceptance=AcceptanceSpec(),
        dependencies=() if dependency is None else (dependency,),
        affinity_key=identity,
        resource_class="test",
        presentation_index=index,
        adapter=BACKEND_ADAPTER,
        observers=(observer,),
    )


def test_every_campaign_contract_is_frozen_and_path_free() -> None:
    for contract in (
        CampaignPlan,
        CampaignWorkItem,
        AcceptanceSpec,
        CaptureSpec,
        ExecutionPolicy,
    ):
        parameters = getattr(contract, "__dataclass_params__")
        assert parameters.frozen, contract.__name__
    request_fields = {
        value.name
        for value in fields(
            __import__(
                "aerial_lls.regression.gentv_campaign",
                fromlist=("GentvCaseRequest",),
            ).GentvCaseRequest
        )
    }
    assert not request_fields & {"output_root", "workdir", "report_path"}


def test_channel_adapters_are_registered_and_fail_closed() -> None:
    expected = {
        "pusch",
        "prach",
        "ssb",
        "pdcch",
        "pdsch",
        "csirs",
        "pucch",
        "srs",
        "ulmix",
        "dlmix",
        "bfw",
    }
    assert set(GENTV_ADAPTERS) == expected
    assert {value.name for value in GENTV_ADAPTERS.values()} == {
        f"gentv.{value}" for value in expected
    }
    assert set(performance_campaign.PERFORMANCE_ADAPTERS) == {
        "pusch",
        "pucch",
        "prach",
        "pdsch",
        "srs",
    }


def test_level3_channel_plans_use_role_observers_and_explicit_bfw_edges(
    tmp_path: Path,
) -> None:
    resolved = tuple(
        build_runregression_gentv_plan(
            coverage_profile(3),
            selected_channels=(channel,),
            selected_modes=("gentv",),
            policy=ExecutionPolicy(device="cpu"),
            workdir=tmp_path,
            dependency_tv_dir=None,
        )
        for channel in ("pusch", "srs", "ulmix", "bfw")
    )
    bfw = tuple(
        value
        for plan in resolved
        for value in plan.campaign.items
        if value.stage == "bfw"
    )
    assert bfw
    assert next(value for value in bfw if value.identity == "bfw:9469").dependencies
    for item in (value for plan in resolved for value in plan.campaign.items):
        names = {value.name for value in item.observers}
        assert "gentv-disposition" in names
        assert "gentv-artifact" in names
        assert "gentv-compliance" not in names
        request = item.resolved
        if hasattr(request, "kwargs"):
            kwargs = dict(request.kwargs)
            assert "output_root" not in kwargs
            assert "mode" not in kwargs
            assert not {
                "device",
                "fidelity",
                "precision",
                "noise_backend",
                "torch_threads",
                "_device",
                "_fidelity",
                "_precision",
                "_noise_backend",
                "_torch_threads",
            } & set(kwargs)
        if getattr(request, "mapping_argument", None) is not None:
            mapping = dict(request.mapping_argument)
            assert "output_root" not in mapping
            assert "mode" not in mapping
            assert not {
                "device",
                "fidelity",
                "precision",
                "noise_backend",
                "torch_threads",
            } & set(mapping)
        if hasattr(request, "execution_policy_bindings"):
            assert request.execution_policy_bindings
        if item.channel in {
            "pusch",
            "prach",
            "ssb",
            "pdcch",
            "pdsch",
            "csirs",
            "pucch",
            "srs",
        }:
            assert request.capture_mode_argument == "mode"
        if item.channel in {"ssb", "pdcch", "pdsch", "csirs"}:
            assert item.observation.output_root == tmp_path


@pytest.mark.parametrize(
    "level, selector, dlmix_count, ulmix_count",
    ((1, "compact", 2722, 1180), (0, "full", 5895, 2495)),
)
def test_level0_and_level1_mixed_plans_use_live_catalogs(
    tmp_path: Path,
    level: int,
    selector: str,
    dlmix_count: int,
    ulmix_count: int,
) -> None:
    plans = {
        channel: build_runregression_gentv_plan(
            coverage_profile(level),
            selected_channels=(channel,),
            selected_modes=("gentv",),
            policy=ExecutionPolicy(device="cpu"),
            workdir=tmp_path,
            dependency_tv_dir=None,
        )
        for channel in ("dlmix", "ulmix")
    }

    dlmix = plans["dlmix"].campaign.items
    ulmix = plans["ulmix"].campaign.items
    assert len(dlmix) == dlmix_count
    assert len(ulmix) == ulmix_count
    assert dict(dlmix[0].resolved.mapping_argument)["execution_scope"] == selector
    assert (
        dict(dlmix[0].resolved.mapping_argument)["resolved_selector_context"]
        == selector
    )
    assert all(
        dict(item.resolved.mapping_argument)["generate_ue_tv"] is False
        and dict(item.resolved.mapping_argument)["enable_ue_rx"] is False
        for item in dlmix
    )
    assert dict(ulmix[0].resolved.kwargs)["_selector_context"] == selector
    assert dict(ulmix[0].resolved.kwargs)["_perf_pattern"] is None


def test_runsim_generator_and_numerical_roles_share_one_dag(tmp_path: Path) -> None:
    plan = build_runsim_campaign_plan(
        3,
        execution_policy=ExecutionPolicy(device="cpu"),
        output_root=tmp_path,
    )
    generators = tuple(
        value for value in plan.items if value.kind == CampaignKind.GENERATOR
    )
    numerical = tuple(value for value in plan.items if value.kind == CampaignKind.GENTV)
    assert generators and numerical
    assert all(
        value.observation.output_root == tmp_path / "GPU_test_input"
        for value in numerical
    )
    assert all(
        value.resource_class == "cpu"
        for value in generators
        if value.adapter.name == "runsim.generator"
    )
    assert all(
        value.resource_class == "runsim"
        for value in generators
        if value.adapter.name == "runsim.composite-generator"
    )
    assert all(
        {observer.kind for observer in value.observers}
        == {ObservationKind.LOG, ObservationKind.TEST_VECTOR}
        for value in numerical
    )
    dl = plan.items[3]
    assert "runsim:generate-dl-template" in dl.dependencies


def test_runsim_profile_excludes_retired_performance_generators(
    tmp_path: Path,
) -> None:
    plan = build_runsim_campaign_plan(
        2,
        execution_policy=ExecutionPolicy(device="cuda:0"),
        output_root=tmp_path,
    )
    channel_generators = tuple(
        item
        for item in plan.items
        if item.identity.startswith("runsim:performance-")
        and item.identity.endswith("-configurations")
        and any(
            f"performance-{channel}-" in item.identity
            for channel in ("ssb", "pdcch", "pucch", "prach", "srs", "csirs")
        )
    )

    assert not channel_generators
    demo = next(
        item for item in plan.items if item.identity == "runsim:demo-configurations"
    )
    assert demo.resource_class == "runsim"
    assert demo.adapter.name == "runsim.composite-generator"


def test_level1_runsim_declares_current_generator_dependencies(
    tmp_path: Path,
) -> None:
    plan = build_runsim_campaign_plan(
        1,
        execution_policy=ExecutionPolicy(device="cpu"),
        output_root=tmp_path,
    )
    by_identity = {item.identity: item for item in plan.items}

    assert not any(
        identity.startswith("runsim:performance-") for identity in by_identity
    )
    assert by_identity["runsim:execute-dl-template"].dependencies == (
        "runsim:generate-dl-template",
    )
    assert by_identity["runsim:execute-ul-template"].dependencies == (
        "runsim:generate-ul-template",
    )
    assert "runsim:poc2-launch-patterns" in by_identity
    assert "runsim:general-launch-patterns" in by_identity


def test_runregression_gentv_builder_enforces_mode_channel_units(
    tmp_path: Path,
) -> None:
    common = {
        "profile": coverage_profile(1),
        "policy": ExecutionPolicy(device="cpu"),
        "workdir": tmp_path,
        "dependency_tv_dir": None,
    }
    with pytest.raises(ValueError, match="exactly one channel"):
        build_runregression_gentv_plan(
            common.pop("profile"),
            selected_channels=("runsim", "csirs"),
            selected_modes=("gentv",),
            **common,
        )
    with pytest.raises(ValueError, match="exactly one mode"):
        build_runregression_gentv_plan(
            coverage_profile(1),
            selected_channels=("csirs",),
            selected_modes=("gentv", "compliance"),
            policy=ExecutionPolicy(device="cpu"),
            workdir=tmp_path,
            dependency_tv_dir=None,
        )


def test_observer_rejection_cancels_only_declared_dependents() -> None:
    policy = ExecutionPolicy(device="cpu", optimization_backend="original")
    plan = CampaignPlan(
        "observer-failure",
        (
            _item("rejected", policy=policy, index=0, observer=REJECT_OBSERVER),
            _item("dependent", policy=policy, index=1, dependency="rejected"),
            _item("independent", policy=policy, index=2),
        ),
        FailureMode.COLLECT_ALL,
    )
    outcome = CampaignScheduler(1).run(plan)
    assert outcome.by_identity("rejected").status == "FAIL"
    assert outcome.by_identity("dependent").status == "CANCELLED"
    assert outcome.by_identity("independent").status == "PASS"


def test_each_work_item_activates_its_own_optimization_backend() -> None:
    original = ExecutionPolicy(device="cpu", optimization_backend="original")
    prepared = ExecutionPolicy(device="cpu", optimization_backend="prepared")
    outcome = CampaignScheduler(1).run(
        CampaignPlan(
            "per-item-policy",
            (
                _item("original", policy=original, index=0),
                _item("prepared", policy=prepared, index=1),
            ),
        )
    )
    assert tuple(value.value for value in outcome.work) == ("original", "prepared")


def test_gentv_payload_is_released_after_observer_acknowledgement() -> None:
    policy = ExecutionPolicy(device="cpu", optimization_backend="original")
    item = replace(
        _item("gentv", policy=policy, index=0),
        kind=CampaignKind.GENTV,
    )

    outcome = CampaignScheduler(1).run(CampaignPlan("gentv-payload-lifetime", (item,)))

    work = outcome.by_identity("gentv")
    assert work.value is None
    assert dict(work.observations)["campaign-value"] == "original"


def test_independent_work_items_reset_donor_global_rng() -> None:
    policy = ExecutionPolicy(device="cpu", optimization_backend="original")
    first = replace(_item("first", policy=policy, index=0), adapter=GLOBAL_RNG_ADAPTER)
    second = replace(
        _item("second", policy=policy, index=1), adapter=GLOBAL_RNG_ADAPTER
    )

    outcome = CampaignScheduler(1).run(CampaignPlan("rng-isolation", (first, second)))

    assert outcome.work[0].value == outcome.work[1].value


def test_immutable_host_snapshot_round_trips_across_process_boundary() -> None:
    snapshot = host_snapshot_graph({"outer": {"value": 7}})

    restored = pickle.loads(pickle.dumps(snapshot))

    assert restored == snapshot
    assert isinstance(restored, FrozenHostMapping)
    assert isinstance(restored["outer"], FrozenHostMapping)
    with pytest.raises(TypeError, match="immutable"):
        restored["outer"] = {"value": 8}


def test_gentv_request_deeply_freezes_compatibility_arguments() -> None:
    request = GentvCaseRequest(
        "builtins",
        "abs",
        ([1, {"value": [2]}],),
        mapping_argument=(("nested", {"items": [3]}),),
    )

    assert request.args[0][0] == 1
    assert isinstance(request.args[0][1], FrozenHostMapping)
    assert request.args[0][1]["value"] == (2,)
    nested = dict(request.mapping_argument or ())["nested"]
    assert isinstance(nested, FrozenHostMapping)
    with pytest.raises(TypeError, match="immutable"):
        nested["items"] = (4,)


def test_yaml_writer_joins_the_block3_artifact_capture(tmp_path: Path) -> None:
    path = tmp_path / "captured.yaml"

    with capture_h5_artifacts() as artifacts:
        WriteYaml(path, {"value": 7})

    assert not path.exists()
    assert len(artifacts) == 1
    assert artifacts[0].path == path
    assert artifacts[0].media_type == "application/yaml; charset=utf-8"
    assert artifacts[0].payload == b"{value: 7.0}\n"


def test_known_performance_points_prepare_as_one_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = run_perfsim.PerformanceTask(
        family_id=22,
        channel="pdsch",
        case_id=3704,
        family="mMIMO",
        metric="TBER",
        target=0.3,
        required_snr_db=-3.0,
        trials_per_frame=1,
        frames=1,
        strict_target=True,
    )
    calls: list[tuple[float, ...]] = []

    def run(**kwargs: object) -> object:
        offsets = tuple(kwargs["snr_offsets_db"])
        calls.append(offsets)
        rates = (0.2, 0.4)
        return SimpleNamespace(
            points=tuple(
                SimpleNamespace(
                    transport_blocks=10,
                    transport_block_errors=round(10 * rate),
                    tber=rate,
                    cber=None,
                )
                for rate in rates
            )
        )

    monkeypatch.setattr(
        performance_campaign,
        "pdsch_performance_case",
        lambda _case_id: SimpleNamespace(
            row=SimpleNamespace(required_snr_db=-3.0),
            run=run,
        ),
    )
    policy = ExecutionPolicy(device="cpu", optimization_backend="original")
    plan = performance_campaign_plan(
        (task, task),
        execution_policy=policy,
        observation=ObservationSpec(
            kinds=(ObservationKind.PERFORMANCE,),
            host_materialize=True,
            destinations_managed_by_consumers=True,
        ),
        point_offsets=(0.0, -0.5),
    )
    assert len(plan.items) == 1
    assert plan.items[0].sweep.points == (0.0, -0.5)
    outcome = CampaignScheduler(1).run(plan)
    assert calls == [(0.0, -0.5)]
    envelope = outcome.work[0].value
    assert isinstance(envelope, PerformanceSweepResult)
    record = dict(outcome.work[0].observations)["performance-result"]
    assert isinstance(record, PerformanceReportRecord)
    assert record.accepted == (True, False)


def test_required_graph_evidence_is_part_of_block3_acceptance() -> None:
    task = run_perfsim.PerformanceTask(
        family_id=22,
        channel="pdsch",
        case_id=3704,
        family="mMIMO",
        metric="TBER",
        target=0.3,
        required_snr_db=-3.0,
        trials_per_frame=1,
        frames=1,
        strict_target=True,
    )
    point = run_perfsim.PerformanceResult(task, trials=10, errors=1, error_rate=0.1)
    result = PerformanceSweepResult((point,), (0.1,))
    policy = ExecutionPolicy(device="cpu")
    object.__setattr__(policy, "require_graph", True)
    record = performance_campaign.observe_performance_result(
        SimpleNamespace(
            stage="family-22",
            channel="pdsch",
            acceptance=AcceptanceSpec(metric="TBER", threshold=0.3, strict=True),
            execution_policy=policy,
        ),
        SimpleNamespace(
            succeeded=True,
            outcome=NumericalOutcome(
                result,
                0.1,
                run_perfsim.PerformanceDiagnostics(
                    backend="graph",
                    rng_final_offset=None,
                    peak_allocated_bytes=0,
                    peak_reserved_bytes=0,
                    telemetry_counters=(),
                ),
            ),
            error_type=None,
            error_message=None,
        ),
    )
    assert not record.graph_qualified
    assert record.verdicts == (False,)
    assert "capture or replay" in record.message


def test_compatibility_projection_preserves_graph_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = run_perfsim.PerformanceTask(
        family_id=22,
        channel="pdsch",
        case_id=3704,
        family="mMIMO",
        metric="TBER",
        target=0.3,
        required_snr_db=-3.0,
        trials_per_frame=1,
        frames=1,
        strict_target=True,
    )
    point = run_perfsim.PerformanceResult(task, trials=10, errors=1, error_rate=0.1)
    record = PerformanceReportRecord(
        stage="compatibility-0",
        channel="pdsch",
        case_id=3704,
        result=PerformanceSweepResult((point,), (0.1,)),
        accepted=(True,),
        graph_qualified=False,
        message="missing graph evidence",
    )

    class Scheduler:
        def __init__(self, workers: int, *, native_threads: int) -> None:
            del workers, native_threads

        def run(self, plan: object) -> object:
            del plan
            return SimpleNamespace(
                work=(
                    SimpleNamespace(
                        status="FAIL",
                        value=record.result,
                        observations=(("performance-result", record),),
                        identity="compatibility",
                        error=record.message,
                        output="",
                        runtime_seconds=1.0,
                    ),
                )
            )

    import aerial_lls.regression.campaign as campaign_module

    monkeypatch.setattr(campaign_module, "CampaignScheduler", Scheduler)
    policy = ExecutionPolicy(device="cpu", optimization_backend="original")
    projected = run_performance_compatibility_campaign(
        (task,),
        ((0.0,),),
        execution_policy=policy,
        workers=1,
    )

    assert isinstance(projected[0], CompatibilityPerformanceCase)
    assert projected[0].accepted == (False,)


def test_runregression_bler_collapses_known_offsets(tmp_path: Path) -> None:
    resolved = build_runregression_performance_plan(
        coverage_profile(1),
        selected_channels=("pusch",),
        performance_groups=("bler",),
        execution_policy=ExecutionPolicy(device="cpu"),
        group_policies={},
        report_root=tmp_path,
    )
    assert resolved.campaign.items
    assert all(len(value.sweep.points) == 3 for value in resolved.campaign.items)
    assert all(
        value.acceptance.bypass_reason == "PUSCH BLER is accepted at curve level"
        for value in resolved.campaign.items
    )


@pytest.mark.parametrize(
    ("tbers", "expected_status", "expected_crossings"),
    [
        ((0.635, 0.060, 0.005), "PASS", "crossings=1/1"),
        ((0.200, 0.250, 0.005), "FAIL", "crossings=0/1"),
        ((0.200, 0.100, 0.005), "FAIL", "crossings=0/1"),
    ],
)
def test_runregression_bler_is_accepted_as_a_curve(
    tmp_path: Path,
    tbers: tuple[float, ...],
    expected_status: str,
    expected_crossings: str,
) -> None:
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceMeasurements,
        PerformanceResult,
    )

    resolved = build_runregression_performance_plan(
        coverage_profile(1),
        selected_channels=("pusch",),
        performance_groups=("bler",),
        execution_policy=ExecutionPolicy(device="cpu"),
        group_policies={},
        report_root=tmp_path,
    )
    item = resolved.campaign.items[0]
    offsets = tuple(float(value) for value in item.sweep.points)
    task = item.resolved.task
    points = tuple(
        PerformanceResult(
            task,
            trials=200,
            errors=round(200 * tber),
            error_rate=tber,
            snr_offset_db=offset,
            details=PerformanceMeasurements(
                cber=tber,
                tber=tber,
                csi1_ber=0.0,
                csi2_ber=0.0,
                cfo_error_hz=0.0,
                timing_error_microseconds=0.0,
                sinr_error_db=0.0,
                post_eq_sinr_error_db=0.0,
                channel_estimation_nmse_db=float("nan"),
                code_blocks=200,
                code_block_errors=round(200 * tber),
                transport_blocks=200,
                transport_block_errors=round(200 * tber),
            ),
        )
        for offset, tber in zip(offsets, tbers, strict=True)
    )
    record = PerformanceReportRecord(
        stage=item.stage,
        channel="pusch",
        case_id=task.case_id,
        result=PerformanceSweepResult(points, tbers),
        accepted=tuple(tber <= 0.5 for tber in tbers),
    )
    work = SimpleNamespace(
        stage=item.stage,
        channel="pusch",
        status="PASS",
        runtime_seconds=1.0,
        observations=(("performance-result", record),),
        identity=item.identity,
        error=None,
        timing=None,
    )

    summaries = project_runregression_performance(
        resolved,
        SimpleNamespace(work=(work,)),
    )

    assert summaries[0][1] == expected_status
    assert expected_crossings in summaries[0][3]
    report = (tmp_path / "refPuschBler.txt").read_text(encoding="utf-8")
    assert f"PASS = {int(expected_status == 'PASS')}" in report


def test_runregression_performance_keeps_group_policies_in_one_campaign(
    tmp_path: Path,
) -> None:
    normal = ExecutionPolicy(device="cpu", optimization_backend="original")
    bler = ExecutionPolicy(device="cpu", optimization_backend="prepared")

    resolved = build_runregression_performance_plan(
        coverage_profile(1),
        selected_channels=("pusch",),
        performance_groups=("normal", "bler"),
        execution_policy=normal,
        group_policies={"normal": normal, "bler": bler},
        report_root=tmp_path,
    )

    assert resolved.campaign.identity == ("runregression-level-1-performance-pusch")
    assert {
        item.execution_policy.optimization_backend
        for item in resolved.campaign.items
        if item.stage.startswith("normal:")
    } == {"original"}
    assert {
        item.execution_policy.optimization_backend
        for item in resolved.campaign.items
        if item.stage.startswith("bler:")
    } == {"prepared"}


def test_runregression_block3_preserves_parseable_legacy_report_abi(
    tmp_path: Path,
) -> None:
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceMeasurements,
        PerformanceResult,
    )
    from aerial_lls.validation.performance_report import parse_report

    task = run_perfsim.PerformanceTask(
        family_id=100,
        channel="pusch",
        case_id=7001,
        family="mode 0",
        metric="TBER",
        target=0.3,
        required_snr_db=-2.8,
        trials_per_frame=1,
        frames=1,
        pusch_mode=0,
    )
    result = PerformanceResult(
        task,
        trials=20,
        errors=0,
        error_rate=0.0,
        details=PerformanceMeasurements(
            snr_db=-2.8,
            cber=0.0,
            tber=0.0,
            csi1_ber=0.0,
            csi2_ber=0.0,
            cfo_error_hz=1.0,
            timing_error_microseconds=0.0,
            sinr_error_db=0.1,
            post_eq_sinr_error_db=0.2,
            channel_estimation_nmse_db=float("nan"),
            code_blocks=80,
            code_block_errors=0,
        ),
    )
    record = PerformanceReportRecord(
        stage="normal:pusch:mode-0:batch-100",
        channel="pusch",
        case_id=7001,
        result=PerformanceSweepResult((result,), (0.0,)),
        accepted=(True,),
    )
    work = SimpleNamespace(
        stage=record.stage,
        status="PASS",
        runtime_seconds=1.25,
        observations=(("performance-result", record),),
        identity="normal-pusch-7001",
        error=None,
    )
    report = tmp_path / "refPerf.txt"
    report.write_text(
        "\n".join(_legacy_stage_lines((work,))) + "\n",
        encoding="utf-8",
    )

    parsed = parse_report(report)

    assert [group.heading for group in parsed] == [
        "Test PUSCH data detection performance:"
    ]
    assert set(parsed[0].rows) == {(7001, "0.0")}


def test_pusch_report_keeps_tb_counts_independent_of_acceptance_metric() -> None:
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceMeasurements,
        PerformanceResult,
    )
    from aerial_lls.regression.runregression_performance import _pusch_lines

    task = run_perfsim.PerformanceTask(
        family_id=2,
        channel="pusch",
        case_id=7051,
        family="UCI CSI Part 1",
        metric="CSI1 BER",
        target=0.001,
        required_snr_db=5.4,
        trials_per_frame=1,
        frames=1,
        pusch_mode=1,
    )
    result = PerformanceResult(
        task,
        trials=20,
        errors=0,
        error_rate=0.0,
        details=PerformanceMeasurements(
            snr_db=5.4,
            cber=0.8,
            tber=0.85,
            csi1_ber=0.0,
            csi2_ber=0.0,
            cfo_error_hz=0.0,
            timing_error_microseconds=0.0,
            sinr_error_db=0.0,
            post_eq_sinr_error_db=0.0,
            channel_estimation_nmse_db=float("nan"),
            code_blocks=40,
            code_block_errors=32,
            transport_blocks=20,
            transport_block_errors=17,
        ),
    )
    row = _pusch_lines(
        (SimpleNamespace(runtime_seconds=1.0, observations=(object(),)),),
        ((result, True),),
    )[4].split()

    assert row[12:15] == ["20", "17", "0.850"]


def test_pusch_catalog_verdict_does_not_replace_tb_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.pusch.catalogs import performance as pusch_performance

    point = SimpleNamespace(
        accepted=SimpleNamespace(slots=()),
        transport_blocks=torch.tensor(20),
        transport_block_errors=torch.tensor(7),
        per_user_transport_blocks=None,
        per_user_transport_block_errors=None,
        snr_db=-8.75,
        cber=torch.tensor(0.35),
        tber=torch.tensor(0.35),
        csi1_ber=torch.tensor(0.0),
        csi2_ber=torch.tensor(0.0),
        cfo_error_hz=torch.tensor(0.0),
        timing_error_microseconds=torch.tensor(0.0),
        sinr_measurement_db=torch.tensor(-8.75),
        post_eq_sinr_measurement_db=torch.tensor(-8.75),
        dmrs_evm_post_eq_sinr_db=torch.tensor(-8.75),
        data_evm_post_eq_sinr_db=torch.tensor(-8.75),
        sinr_error_db=torch.tensor(0.0),
        post_eq_sinr_error_db=torch.tensor(0.0),
        channel_estimation_nmse_db=torch.tensor(float("nan")),
        code_blocks=torch.tensor(20),
        code_block_errors=torch.tensor(7),
    )
    case = SimpleNamespace(
        spec=SimpleNamespace(required_snr_db=-8.75),
        acceptance=SimpleNamespace(failed=lambda _point: True),
        run=lambda **_kwargs: SimpleNamespace(points=(point,)),
    )
    monkeypatch.setattr(
        pusch_performance,
        "pusch_performance_case",
        lambda _case_id: case,
    )
    task = run_perfsim.PerformanceTask(
        family_id=24,
        channel="pusch",
        case_id=7978,
        family="mode 11 AWGN BLER boundary",
        metric="TBER",
        target=0.3,
        required_snr_db=-8.75,
        trials_per_frame=20,
        frames=1,
        pusch_mode=11,
        catalog_acceptance=True,
    )

    outcome = run_pusch_performance_point(
        resolved=PerformancePointRequest(
            task=task,
            snr_offsets_db=(0.0,),
            version="38.104.v16.4",
            legacy_slot_channel=False,
        ),
        policy=ExecutionPolicy(device="cpu", optimization_backend="original"),
        sweep=None,
        capture=CaptureSpec(performance_counters=("TBER",), diagnostics=True),
    )
    result = outcome.value.points[0]

    assert (result.trials, result.errors, result.error_rate) == (20, 7, 0.35)
    assert result.accepted is False
    assert result.details.transport_blocks == 20
    assert result.details.transport_block_errors == 7
    assert outcome.value.measured_values == (1.0,)


def test_production_commands_do_not_reenter_legacy_task_dispatch() -> None:
    perfsim = inspect.getsource(run_perfsim._execute)
    group2 = (
        ROOT
        / "src/aerial_lls/regression/applications/reporting/generate_group2_perfsim_report.py"
    ).read_text(encoding="utf-8")
    assert "_run_task(" not in perfsim
    assert "run_case_calls(" not in perfsim
    assert "_run_task(" not in group2
    assert "run_case_calls(" not in group2
