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

"""Contracts for the unified command/campaign regression architecture."""

from __future__ import annotations

import importlib
from dataclasses import FrozenInstanceError, replace

import pytest

import aerial_lls.regression.applications.performance.run_perfsim as run_perfsim
from aerial_lls.regression.campaign import (
    GENERATOR_ADAPTER,
    VALUE_OBSERVER,
    AcceptanceSpec,
    CampaignKind,
    CampaignObserverRef,
    CampaignPlan,
    CampaignRngStart,
    CampaignScheduler,
    CampaignWorkItem,
    CaptureSpec,
    FailureMode,
    GeneratorRequest,
    TimingSpan,
    WorkTiming,
    _execute_campaign_item,
    summarize_work_timing,
)
from aerial_lls.regression.performance_campaign import performance_campaign_plan
from aerial_lls.regression.runsim_campaign import _generator_requests
from aerial_lls.regression.runsim_regression import runsim_profile
from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec

_COMPLIANCE_OBSERVER_CALLS: list[int] = []


def _complete_test_compliance(
    _item: CampaignWorkItem[object], execution: object
) -> int:
    outcome = execution.outcome
    assert outcome is not None
    value = int(outcome.value)
    _COMPLIANCE_OBSERVER_CALLS.append(value)
    return value


def _fail_test_compliance(_item: CampaignWorkItem[object], _execution: object) -> None:
    raise LookupError("synthetic compliance failure")


def _generator_item(
    identity: str,
    value: object,
    *,
    dependency: str | None = None,
    presentation_index: int = 0,
) -> CampaignWorkItem[object]:
    observation = ObservationSpec(
        kinds=(ObservationKind.LOG,),
        host_materialize=True,
        destinations_managed_by_consumers=True,
    )
    return CampaignWorkItem(
        identity=identity,
        stage="generator",
        channel=None,
        kind=CampaignKind.GENERATOR,
        resolved=GeneratorRequest("builtins", "abs", (value,)),
        execution_policy=ExecutionPolicy(),
        observation=observation,
        sweep=None,
        capture=CaptureSpec(),
        acceptance=AcceptanceSpec(),
        dependencies=() if dependency is None else (dependency,),
        affinity_key="cpu-generator",
        resource_class="cpu",
        presentation_index=presentation_index,
        adapter=GENERATOR_ADAPTER,
        observers=(VALUE_OBSERVER,),
    )


def test_campaign_contract_is_immutable_and_validates_dag() -> None:
    first = _generator_item("first", -2)
    second = _generator_item("second", -3, dependency="first", presentation_index=1)
    plan = CampaignPlan("typed", (first, second))

    with pytest.raises(FrozenInstanceError):
        plan.identity = "mutable"  # type: ignore[misc]
    with pytest.raises(ValueError, match="unknown dependency"):
        CampaignPlan("unknown", (_generator_item("bad", -1, dependency="missing"),))
    with pytest.raises(ValueError, match="cycle"):
        CampaignPlan(
            "cycle",
            (
                _generator_item("left", -1, dependency="right"),
                _generator_item("right", -2, dependency="left", presentation_index=1),
            ),
        )


@pytest.mark.parametrize(
    "case_id,metric,catalog_acceptance",
    [
        (7911, "measurement", True),
        (7001, "TBER", False),
        (7051, "CSI1 BER", False),
        (7053, "CSI2 BER", False),
    ],
)
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), -0.01])
def test_campaign_preserves_invalid_metric_failure(
    monkeypatch: pytest.MonkeyPatch,
    case_id: int,
    metric: str,
    catalog_acceptance: bool,
    invalid: float,
) -> None:
    import torch

    from aerial_lls.pusch.catalogs.performance import (
        PuschPerformanceCase,
        PuschPerformancePoint,
        PuschPerformanceResult,
    )
    from aerial_lls.pusch.performance import PuschPerformanceResult as ReceiverResult
    from aerial_lls.regression.performance_campaign import (
        PerformancePointRequest,
        observe_performance_result,
        run_pusch_performance_point,
    )

    task = run_perfsim.PerformanceTask(
        23,
        "pusch",
        case_id,
        "synthetic metric rejection",
        metric,
        0.5,
        20.0,
        1,
        frames=1,
        catalog_acceptance=catalog_acceptance,
    )
    receiver = ReceiverResult(
        slots=(),
        code_blocks=torch.tensor(1),
        code_block_errors=torch.tensor(0),
        transport_blocks=torch.tensor(1),
        transport_block_errors=torch.tensor(0),
        cber=torch.tensor(0.0),
        tber=torch.tensor(invalid if metric == "TBER" else 0.0),
        cfo_error_hz=torch.tensor(invalid),
        timing_error_microseconds=torch.tensor(0.0),
        sinr_measurement_db=torch.tensor(20.0),
        post_eq_sinr_measurement_db=torch.tensor(20.0),
        dmrs_evm_post_eq_sinr_db=torch.tensor(20.0),
        data_evm_post_eq_sinr_db=torch.tensor(20.0),
        sinr_error_db=torch.tensor(0.0),
        post_eq_sinr_error_db=torch.tensor(0.0),
        channel_estimation_nmse_db=torch.tensor(-20.0),
        csi1_bits=torch.tensor(0),
        csi1_bit_errors=torch.tensor(0),
        csi1_ber=torch.tensor(invalid),
        csi2_bits=torch.tensor(0),
        csi2_bit_errors=torch.tensor(0),
        csi2_ber=torch.tensor(invalid if metric == "CSI2 BER" else float("nan")),
    )

    # Inject a receiver outcome without running a complete radio simulation;
    # catalog acceptance and campaign/result projection remain real.
    def run(case: PuschPerformanceCase, **_kwargs: object) -> PuschPerformanceResult:
        return PuschPerformanceResult(
            case,
            1,
            (PuschPerformancePoint(case_id, 0.0, 20.0, receiver),),
        )

    monkeypatch.setattr(PuschPerformanceCase, "run", run)
    if not catalog_acceptance:
        plan = performance_campaign_plan(
            (task,),
            execution_policy=ExecutionPolicy(),
            observation=ObservationSpec(
                kinds=(ObservationKind.PERFORMANCE,),
                host_materialize=True,
            ),
        )
        execution = _execute_campaign_item(plan.items[0])
        assert not execution.succeeded
        assert execution.error_type == "ValueError"
        assert metric in execution.error_message
        # A finite CSI rate above its zero catalog limit still follows the
        # ordinary task's 0.5 target, rather than inheriting catalog rejection.
        receiver = replace(
            receiver, csi1_ber=torch.tensor(0.001), csi2_ber=torch.tensor(0.001)
        )
        if metric == "TBER":
            receiver = replace(receiver, tber=torch.tensor(0.0))
        execution = _execute_campaign_item(plan.items[0])
        assert execution.succeeded
        assert observe_performance_result(plan.items[0], execution).verdicts == (True,)
        return

    outcome = run_pusch_performance_point(
        PerformancePointRequest(task, (0.0,), "38.104.v16.4", False),
        ExecutionPolicy(),
        None,
        CaptureSpec(),
    )

    (result,) = outcome.value.points
    assert not result.passed
    assert outcome.value.measured_values == (1.0,)


def test_generator_request_deep_freezes_compatibility_arguments() -> None:
    nested = [1, {"selected": [2, 3]}]
    request = GeneratorRequest(
        module="synthetic.module",
        function="generate",
        args=(nested,),
        kwargs=(("options", {"bands": ["F08"]}),),
    )

    nested.append(4)
    nested[1]["selected"].append(5)

    assert request.args == ((1, {"selected": (2, 3)}),)
    assert dict(request.kwargs) == {"options": {"bands": ("F08",)}}


def test_generator_request_owns_explicit_rng_start() -> None:
    item = replace(
        _generator_item("rng", -1),
        resolved=GeneratorRequest(
            "aerial_lls.interop.matlab.payload",
            "matlab_global_rng",
            rng_start=CampaignRngStart(0, "threefry", 212648),
        ),
    )

    execution = _execute_campaign_item(item)

    assert execution.succeeded
    assert execution.outcome is not None
    stream = execution.outcome.value
    assert stream.generator == "threefry"
    assert stream.offset == 212648


def test_level_one_channel_estimation_generator_resolves() -> None:
    requests = {
        name: request
        for name, request, _dependencies in _generator_requests(runsim_profile(1))
    }

    request = requests["channel-estimation-coefficients"]
    callback = getattr(importlib.import_module(request.module), request.function)

    assert request.module == "aerial_lls.artifacts.channel_estimation_coefficients"
    assert request.function == "genCuPhyChEstCoeffs"
    assert callable(callback)


def test_campaign_scheduler_executes_dag_and_observes_in_presentation_order() -> None:
    plan = CampaignPlan(
        "ordered",
        (
            _generator_item("later", -4, presentation_index=1),
            _generator_item("first", -3, presentation_index=0),
        ),
        FailureMode.COLLECT_ALL,
    )

    outcome = CampaignScheduler(1).run(plan)

    assert outcome.passed
    assert tuple(value.identity for value in outcome.work) == ("first", "later")
    assert tuple(value.value for value in outcome.work) == (3, 4)
    assert dict(outcome.work[0].observations)["campaign-value"] == 3


def test_campaign_scheduler_preserves_end_to_end_work_timing() -> None:
    outcome = CampaignScheduler(1).run(
        CampaignPlan(
            "timed",
            (
                _generator_item("first", -3, presentation_index=0),
                _generator_item("second", -4, presentation_index=1),
            ),
        )
    )

    assert all(isinstance(value.timing, WorkTiming) for value in outcome.work)
    for value in outcome.work:
        assert value.timing is not None
        assert (
            value.timing.submitted_at_seconds
            <= value.timing.execution_started_at_seconds
        )
        assert (
            value.timing.execution_started_at_seconds
            <= value.timing.execution_completed_at_seconds
        )
        assert (
            value.timing.execution_completed_at_seconds
            <= value.timing.result_received_at_seconds
        )
        assert (
            value.timing.result_received_at_seconds
            <= value.timing.observation_completed_at_seconds
        )
        assert value.timing.wall_seconds >= value.runtime_seconds
    span = summarize_work_timing(outcome.work)
    assert isinstance(span, TimingSpan)
    assert span.item_count == 2
    assert span.wall_seconds >= span.max_item_numerical_seconds
    assert span.wall_seconds <= outcome.elapsed_seconds


def test_compliance_observer_completes_once_in_the_case_worker() -> None:
    _COMPLIANCE_OBSERVER_CALLS.clear()
    item = replace(
        _generator_item("compliance", -7),
        kind=CampaignKind.COMPLIANCE,
        observation=ObservationSpec(
            kinds=(ObservationKind.COMPLIANCE,),
            host_materialize=True,
            destinations_managed_by_consumers=True,
        ),
        observers=(
            CampaignObserverRef(
                name="test-compliance",
                kind=ObservationKind.COMPLIANCE,
                module=__name__,
                function="_complete_test_compliance",
            ),
        ),
    )

    outcome = CampaignScheduler(1).run(CampaignPlan("compliance", (item,)))

    assert outcome.passed
    assert _COMPLIANCE_OBSERVER_CALLS == [7]
    assert outcome.work[0].value is None
    assert outcome.work[0].observations == (("test-compliance", 7),)


def test_worker_local_compliance_failure_remains_an_observer_failure() -> None:
    item = replace(
        _generator_item("compliance-failure", -7),
        kind=CampaignKind.COMPLIANCE,
        observation=ObservationSpec(
            kinds=(ObservationKind.COMPLIANCE,),
            host_materialize=True,
            destinations_managed_by_consumers=True,
        ),
        observers=(
            CampaignObserverRef(
                name="test-compliance-failure",
                kind=ObservationKind.COMPLIANCE,
                module=__name__,
                function="_fail_test_compliance",
            ),
        ),
    )

    execution = _execute_campaign_item(item)
    assert execution.succeeded
    assert execution.outcome is not None
    assert execution.precompleted_observations[0][1].error_type == "LookupError"

    outcome = CampaignScheduler(1).run(
        CampaignPlan(
            "compliance-failure",
            (item,),
            FailureMode.COLLECT_ALL,
        )
    )
    assert not outcome.passed
    assert outcome.work[0].status == "FAIL"
    assert "LookupError: synthetic compliance failure" in outcome.work[0].error


def test_group_1_and_2_items_do_not_invent_report_dependencies() -> None:
    observation = ObservationSpec(
        kinds=(ObservationKind.PERFORMANCE,),
        host_materialize=True,
        destinations_managed_by_consumers=True,
    )
    policy = ExecutionPolicy(
        device="cpu", fidelity="fast", precision="fp32", noise_backend="torch"
    )
    group1 = performance_campaign_plan(
        run_perfsim.build_plan(test_group=1, frame_override=1),
        execution_policy=policy,
        observation=observation,
        identity="group-1",
    )
    group2 = performance_campaign_plan(
        run_perfsim.build_plan(test_group=2, frame_override=1),
        execution_policy=policy,
        observation=observation,
        identity="group-2",
    )

    assert len(group1.items) == 37
    assert len(group2.items) == 28
    assert not any(value.dependencies for value in (*group1.items, *group2.items))
    assert {value.stage for value in group2.items} == {"family-21", "family-22"}
    assert {value.adapter.name for value in group2.items} == {
        "performance.pusch",
        "performance.pdsch",
    }
