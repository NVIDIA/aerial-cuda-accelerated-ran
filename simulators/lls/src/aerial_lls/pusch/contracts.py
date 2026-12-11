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

"""Phase-A typed contracts around the accepted PUSCH numerical workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Mapping, TypeAlias

import torch

from aerial_lls.fronthaul import FronthaulTransfer
from aerial_lls.runtime import (
    CompletionToken,
    DeviceContext,
    DeviceRuntime,
    EntityIds,
    PlanSignature,
    PreparedPlan,
    ResultLease,
    ResultStorageDescriptor,
    RuntimeTelemetry,
    numerical_stage_capture,
)

from .config import PuschCaseConfig
from .harq import (
    PuschHarqPlan,
    PuschHarqResult,
    PuschMultiUeHarqPlan,
    PuschMultiUeHarqResult,
    PuschMultiUePersistentPlan,
    PuschMultiUePersistentResult,
)
from .performance import (
    PuschPerformancePlan,
    PuschPerformanceResult,
    PuschPerformanceSlotResult,
)
from .receiver import PuschRxResult
from .receiver_performance import PuschPerformanceRxResult
from .transmitter import PuschTxResult
from .workflow import (
    PuschCasePlan,
    PuschCaseResult,
    PuschMultiUePlan,
    PuschMultiUeResult,
)

PuschWorkflowKind = Literal[
    "single",
    "multi_ue",
    "harq",
    "multi_ue_harq",
    "persistent",
    "performance",
]

PuschAcceptedResult: TypeAlias = (
    PuschCaseResult
    | PuschMultiUeResult
    | PuschHarqResult
    | PuschMultiUeHarqResult
    | PuschMultiUePersistentResult
    | PuschPerformanceResult
)


@dataclass(frozen=True, slots=True)
class PuschWorkflowSpec:
    """Immutable plan identity for every accepted PUSCH workflow family."""

    kind: PuschWorkflowKind
    configs: tuple[PuschCaseConfig, ...]
    redundancy_versions: tuple[int, ...] = ()
    new_data_indicators: tuple[int, ...] = ()
    transmission_configs: tuple[PuschCaseConfig, ...] = ()
    forced_harq_schedule: bool = False
    transmissions: int = 1
    increment_harq_process_on_success: bool = False
    slots: int = 1
    snr_decrement_db: float = 0.0
    schema: str = "lls.pusch-workflow.v1"

    def _validate_single_ue_harq_schedule(self) -> None:
        """Validate single-UE HARQ schedules and reject schedules for other workflow kinds."""
        if self.kind == "harq":
            if not self.redundancy_versions or not self.new_data_indicators:
                raise ValueError("single-UE HARQ requires RV and NDI schedules")
            if len(self.redundancy_versions) != len(self.new_data_indicators):
                raise ValueError("HARQ RV and NDI schedules must have equal lengths")
            if self.transmission_configs and len(self.transmission_configs) != len(
                self.redundancy_versions
            ):
                raise ValueError("HARQ transmission configs must match its schedule")
            if self.transmissions != len(self.redundancy_versions):
                raise ValueError("HARQ transmission count must match its schedule")
        elif (
            self.redundancy_versions
            or self.new_data_indicators
            or self.transmission_configs
            or self.forced_harq_schedule
        ):
            raise ValueError("HARQ schedules apply only to single-UE HARQ")

    def __post_init__(self) -> None:
        if not self.configs:
            raise ValueError("a PUSCH workflow requires at least one configuration")
        if self.kind in {"single", "harq", "performance"} and len(self.configs) != 1:
            raise ValueError(f"{self.kind} PUSCH requires exactly one configuration")
        if (
            self.kind in {"multi_ue", "multi_ue_harq", "persistent"}
            and len(self.configs) < 2
        ):
            raise ValueError(f"{self.kind} PUSCH requires at least two configurations")
        if self.transmissions < 1:
            raise ValueError("PUSCH transmission count must be positive")
        if self.slots < 1:
            raise ValueError("PUSCH slot count must be positive")
        self._validate_single_ue_harq_schedule()
        if self.kind not in {"harq", "multi_ue_harq"} and self.transmissions != 1:
            raise ValueError("transmission count applies only to HARQ workflows")
        if self.kind != "multi_ue_harq" and self.increment_harq_process_on_success:
            raise ValueError("HARQ-process increment applies only to multi-UE HARQ")
        if self.kind != "persistent" and (
            self.slots != 1 or self.snr_decrement_db != 0.0
        ):
            raise ValueError("slot count and SNR decrement apply only to persistence")

    @classmethod
    def single(cls, config: PuschCaseConfig) -> PuschWorkflowSpec:
        return cls("single", (config,))

    @classmethod
    def multi_ue(cls, configs: tuple[PuschCaseConfig, ...]) -> PuschWorkflowSpec:
        return cls("multi_ue", tuple(configs))

    @classmethod
    def harq(
        cls,
        config: PuschCaseConfig,
        *,
        redundancy_versions: tuple[int, ...] = (0, 2, 3, 1),
        new_data_indicators: tuple[int, ...] = (1, 0, 0, 0),
        transmission_configs: tuple[PuschCaseConfig, ...] = (),
        forced_schedule: bool = False,
    ) -> PuschWorkflowSpec:
        return cls(
            "harq",
            (config,),
            redundancy_versions=redundancy_versions,
            new_data_indicators=new_data_indicators,
            transmission_configs=transmission_configs,
            forced_harq_schedule=forced_schedule,
            transmissions=len(redundancy_versions),
        )

    @classmethod
    def multi_ue_harq(
        cls,
        configs: tuple[PuschCaseConfig, ...],
        *,
        transmissions: int,
        increment_harq_process_on_success: bool = False,
    ) -> PuschWorkflowSpec:
        return cls(
            "multi_ue_harq",
            tuple(configs),
            transmissions=transmissions,
            increment_harq_process_on_success=increment_harq_process_on_success,
        )

    @classmethod
    def persistent(
        cls,
        configs: tuple[PuschCaseConfig, ...],
        *,
        slots: int,
        snr_decrement_db: float,
    ) -> PuschWorkflowSpec:
        return cls(
            "persistent",
            tuple(configs),
            slots=slots,
            snr_decrement_db=snr_decrement_db,
        )

    @classmethod
    def performance(cls, config: PuschCaseConfig) -> PuschWorkflowSpec:
        return cls("performance", (config,))

    @property
    def logical_slot_count(self) -> int:
        if self.kind == "harq":
            return len(self.redundancy_versions)
        if self.kind == "multi_ue_harq":
            return self.transmissions
        if self.kind == "persistent":
            return self.slots
        if self.kind == "performance":
            config = self.configs[0]
            return config.channel.frame_count * 10 * 2**config.carrier.numerology
        return 1


PuschEntityIds = EntityIds


@dataclass(frozen=True, slots=True)
class PuschRequest:
    """Typed MAC/FAPI-side request accepted by the Phase-A facade."""

    config: PuschCaseConfig
    payload: torch.Tensor | None = None
    entities: PuschEntityIds = PuschEntityIds()
    schema: str = "lls.pusch-request.v1"

    @property
    def case_id(self) -> int:
        return self.config.case_id


@dataclass(frozen=True, slots=True)
class UeHighPhyProduct:
    resource_grid: torch.Tensor
    transmit: PuschTxResult


@dataclass(frozen=True, slots=True)
class UeLowPhyProduct:
    time_waveform: torch.Tensor


@dataclass(frozen=True, slots=True)
class RadioLinkProduct:
    channel_truth: torch.Tensor
    clean_receive_grid: torch.Tensor
    channel_noise: torch.Tensor
    raw_receive_grid: torch.Tensor


@dataclass(frozen=True, slots=True)
class PuschPerformanceRadioLinkProduct:
    clean_receive_samples: torch.Tensor
    channel_noise: torch.Tensor
    raw_receive_samples: torch.Tensor
    raw_receive_grid: torch.Tensor


@dataclass(frozen=True, slots=True)
class PhyRuProduct:
    receive_grid: torch.Tensor


FronthaulEndpointProduct: TypeAlias = FronthaulTransfer
LogicalFronthaulProduct: TypeAlias = FronthaulTransfer


@dataclass(frozen=True, slots=True)
class PhyDuRxProduct:
    receiver: PuschRxResult | PuschPerformanceRxResult


@dataclass(frozen=True, slots=True)
class PuschIndication:
    decoded_transport_block: torch.Tensor
    transport_block_error: torch.Tensor
    schema: str = "lls.pusch-indication.v1"


@dataclass(frozen=True, slots=True)
class PuschStageProducts:
    ue_high_phy: UeHighPhyProduct
    ue_low_phy: UeLowPhyProduct
    radio_link: RadioLinkProduct
    phy_ru: PhyRuProduct
    ru_fronthaul: FronthaulEndpointProduct
    transport: LogicalFronthaulProduct
    du_fronthaul: FronthaulEndpointProduct
    phy_du: PhyDuRxProduct


@dataclass(frozen=True, slots=True)
class PuschUserExecutionView:
    config: PuschCaseConfig
    entities: PuschEntityIds
    accepted: PuschCaseResult
    stages: PuschStageProducts
    indication: PuschIndication
    trace_bindings: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class PuschSlotExecutionView:
    users: tuple[PuschUserExecutionView, ...]
    shared_receive_grid: torch.Tensor
    rng_final_offset: torch.Tensor


@dataclass(frozen=True, slots=True)
class PuschPerformanceSlotExecutionView:
    accepted: PuschPerformanceSlotResult
    ue_high_phy: UeHighPhyProduct
    ue_low_phy: UeLowPhyProduct
    radio_link: PuschPerformanceRadioLinkProduct
    phy_ru: PhyRuProduct
    ru_fronthaul: FronthaulEndpointProduct
    transport: LogicalFronthaulProduct
    du_fronthaul: FronthaulEndpointProduct
    phy_du: PhyDuRxProduct
    indication: PuschIndication


@dataclass(frozen=True, slots=True)
class PreparedPuschExecution:
    request: PuschRequest | None
    spec: PuschWorkflowSpec
    signature: PlanSignature
    plan: PreparedPlan[object, PuschAcceptedResult]
    stage_hook: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class AcceptedPuschExecution:
    """Identity projection of one accepted numerical result onto Phase-A seams."""

    request: PuschRequest
    signature: PlanSignature
    accepted: PuschCaseResult
    stages: PuschStageProducts
    indication: PuschIndication
    trace_bindings: Mapping[str, torch.Tensor]
    lease: ResultLease
    numerical_executions: int = 1
    adapter_host_materializations: int = 0
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


@dataclass(frozen=True, slots=True)
class AcceptedPuschAggregateExecution:
    spec: PuschWorkflowSpec
    signature: PlanSignature
    accepted: (
        PuschMultiUeResult
        | PuschHarqResult
        | PuschMultiUeHarqResult
        | PuschMultiUePersistentResult
    )
    slots: tuple[PuschSlotExecutionView, ...]
    lease: ResultLease
    numerical_executions: int = 1
    adapter_host_materializations: int = 0
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


@dataclass(frozen=True, slots=True)
class AcceptedPuschPerformanceExecution:
    spec: PuschWorkflowSpec
    signature: PlanSignature
    accepted: PuschPerformanceResult
    slots: tuple[PuschPerformanceSlotExecutionView, ...]
    lease: ResultLease
    numerical_executions: int = 1
    adapter_host_materializations: int = 0
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


PuschExecution: TypeAlias = (
    AcceptedPuschExecution
    | AcceptedPuschAggregateExecution
    | AcceptedPuschPerformanceExecution
)

type PuschPlanFactory = Callable[
    [PuschCaseConfig, DeviceContext, RuntimeTelemetry],
    PreparedPlan[torch.Tensor | None, PuschCaseResult],
]


def _default_single_plan_factory(
    config: PuschCaseConfig,
    context: DeviceContext,
    telemetry: RuntimeTelemetry,
) -> PreparedPlan[torch.Tensor | None, PuschCaseResult]:
    return PuschCasePlan(
        config,
        context.policy,
        context=context,
        telemetry=telemetry,
    )


def _entities_for(config: PuschCaseConfig) -> PuschEntityIds:
    return PuschEntityIds(ue_id=f"ue-{config.ue_index}")


def _project_user(
    config: PuschCaseConfig,
    accepted: PuschCaseResult,
    entities: PuschEntityIds | None = None,
) -> PuschUserExecutionView:
    from .stages import PuschAcceptedStagePipeline

    projection = PuschAcceptedStagePipeline().project(accepted)
    return PuschUserExecutionView(
        config=config,
        entities=entities or _entities_for(config),
        accepted=accepted,
        stages=projection.stages,
        indication=projection.indication,
        trace_bindings=projection.trace_bindings,
    )


class AcceptedPuschWorkflowAdapter:
    """Prepare/apply/assemble facade around all accepted PUSCH plans.

    ``apply`` invokes one selected numerical plan exactly once. ``assemble``
    creates typed objects referring to existing tensors directly; it performs
    no tensor operation, copy, dtype conversion, or host transfer.
    """

    def __init__(
        self,
        runtime: DeviceRuntime,
        workflow: PuschCaseConfig | PuschWorkflowSpec,
        *,
        plan_factory: PuschPlanFactory = _default_single_plan_factory,
        channel_estimator: Callable[..., torch.Tensor | None] | None = None,
        stage_hook: Callable[[str], None] | None = None,
    ) -> None:
        """Configure prepared execution for an existing workflow.

        Args:
            runtime: Device runtime owning prepared plans.
            workflow: Resolved case configuration or workflow specification.
            plan_factory: Single-UE plan factory; keep the default when supplying
                channel_estimator.
            channel_estimator: Optional ``estimate(ls_pilots, *, config)`` returning
                a channel tensor or None for the configured built-in estimator.
                Cannot be combined with a custom plan_factory.
            stage_hook: Optional callback receiving each accepted stage name.
        """
        if (
            channel_estimator is not None
            and plan_factory is not _default_single_plan_factory
        ):
            raise ValueError(
                "channel_estimator and plan_factory are mutually exclusive"
            )
        self.runtime = runtime
        self.spec = (
            PuschWorkflowSpec.single(workflow)
            if isinstance(workflow, PuschCaseConfig)
            else workflow
        )
        self.config = self.spec.configs[0]
        self._channel_estimator = channel_estimator
        self.signature = self._signature(self.spec)
        self._single_plan_factory = plan_factory
        self._stage_hook = stage_hook

    def _signature(self, spec: PuschWorkflowSpec) -> PlanSignature:
        configuration: object = spec.configs[0] if spec.kind == "single" else spec
        if self._channel_estimator is not None:
            configuration = (
                configuration,
                id(self._channel_estimator),
            )
        return PlanSignature.create(
            f"pusch.accepted-{spec.kind.replace('_', '-')}",
            configuration,
            self.runtime.policy,
        )

    def _create_plan(
        self, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> PreparedPlan[object, PuschAcceptedResult]:
        policy = self.runtime.policy
        spec = self.spec
        if spec.kind == "single":
            if self._channel_estimator is not None:
                return PuschCasePlan(  # type: ignore[return-value]
                    spec.configs[0],
                    policy,
                    context=context,
                    telemetry=telemetry,
                    ext_estimate_func=self._channel_estimator,
                )
            return self._single_plan_factory(  # type: ignore[return-value]
                spec.configs[0], context, telemetry
            )
        if spec.kind == "multi_ue":
            return PuschMultiUePlan(  # type: ignore[return-value]
                spec.configs,
                policy,
                context=context,
                telemetry=telemetry,
                ext_estimate_func=self._channel_estimator,
            )
        if spec.kind == "harq":
            return PuschHarqPlan(
                spec.configs[0],
                policy,
                redundancy_versions=spec.redundancy_versions,
                new_data_indicators=spec.new_data_indicators,
                transmission_configs=spec.transmission_configs or None,
                forced_schedule=spec.forced_harq_schedule,
                context=context,
                telemetry=telemetry,
                ext_estimate_func=self._channel_estimator,
            )  # type: ignore[return-value]
        if spec.kind == "multi_ue_harq":
            return PuschMultiUeHarqPlan(
                spec.configs,
                policy,
                transmissions=spec.transmissions,
                increment_harq_process_on_success=(
                    spec.increment_harq_process_on_success
                ),
                context=context,
                telemetry=telemetry,
                ext_estimate_func=self._channel_estimator,
            )  # type: ignore[return-value]
        if spec.kind == "persistent":
            return PuschMultiUePersistentPlan(
                spec.configs,
                policy,
                slots=spec.slots,
                snr_decrement_db=spec.snr_decrement_db,
                context=context,
                telemetry=telemetry,
                ext_estimate_func=self._channel_estimator,
            )  # type: ignore[return-value]
        if self._channel_estimator is not None:
            raise ValueError("custom channel estimation requires a GenTV workflow")
        return PuschPerformancePlan(
            spec.configs[0], policy, context=context, telemetry=telemetry
        )  # type: ignore[return-value]

    def prepare(self, request: PuschRequest | None = None) -> PreparedPuschExecution:
        if request is not None and self.spec.kind not in {"single", "harq"}:
            raise ValueError(
                "explicit PUSCH requests apply only to single-UE workflows"
            )
        if request is not None:
            request_signature = PlanSignature.create(
                "pusch.request-config",
                request.config,
                self.runtime.policy,
            )
            expected_signature = PlanSignature.create(
                "pusch.request-config",
                self.config,
                self.runtime.policy,
            )
            if request_signature != expected_signature:
                raise ValueError(
                    "PUSCH request does not match the adapter configuration"
                )
        resolved_request = request
        if self.spec.kind == "single" and resolved_request is None:
            resolved_request = PuschRequest(self.config)
        plan = self.runtime.plan_cache.resolve(
            self.signature,
            self._create_plan,
        )
        plan.prepare()
        return PreparedPuschExecution(
            request=resolved_request,
            spec=self.spec,
            signature=self.signature,
            plan=plan,
            stage_hook=self._stage_hook,
        )

    @staticmethod
    def apply(prepared: PreparedPuschExecution) -> PuschAcceptedResult:
        payload = prepared.request.payload if prepared.request is not None else None
        with numerical_stage_capture(prepared.stage_hook):
            return prepared.plan.run(payload)

    @staticmethod
    def _aggregate_slots(
        spec: PuschWorkflowSpec,
        accepted: (
            PuschHarqResult | PuschMultiUeHarqResult | PuschMultiUePersistentResult
        ),
    ) -> tuple[PuschSlotExecutionView, ...]:
        if spec.kind == "harq":
            return tuple(
                PuschSlotExecutionView(
                    users=(_project_user(config, result),),
                    shared_receive_grid=result.receiver.receive_grid,
                    rng_final_offset=result.rng_final_offset,
                )
                for config, result in zip(accepted.configs, accepted.slots, strict=True)
            )
        configs_by_slot = accepted.configs
        results = accepted.slots
        slots = []
        for slot_index, result in enumerate(results):
            configs = configs_by_slot[slot_index]
            if len(configs) != len(result.users):
                raise RuntimeError(
                    f"{spec.kind} result does not match its workflow configs"
                )
            slots.append(
                PuschSlotExecutionView(
                    users=tuple(
                        _project_user(config, user)
                        for config, user in zip(configs, result.users, strict=True)
                    ),
                    shared_receive_grid=result.raw_receive_grid,
                    rng_final_offset=result.rng_final_offset,
                )
            )
        return tuple(slots)

    @staticmethod
    def _performance_slots(
        accepted: PuschPerformanceResult,
    ) -> tuple[PuschPerformanceSlotExecutionView, ...]:
        from .stages import PuschAcceptedStagePipeline

        pipeline = PuschAcceptedStagePipeline()
        return tuple(pipeline.project_performance(slot) for slot in accepted.slots)

    @staticmethod
    def assemble(
        prepared: PreparedPuschExecution,
        accepted: PuschAcceptedResult,
    ) -> PuschExecution:
        lease = prepared.plan.lease_result()
        if prepared.spec.kind == "single":
            if prepared.request is None:
                raise RuntimeError("single-PDU projection requires a request")
            user = _project_user(
                prepared.request.config,
                accepted,
                prepared.request.entities,
            )
            return AcceptedPuschExecution(
                request=prepared.request,
                signature=prepared.signature,
                accepted=accepted,
                stages=user.stages,
                indication=user.indication,
                trace_bindings=user.trace_bindings,
                lease=lease,
            )
        if prepared.spec.kind == "performance":
            return AcceptedPuschPerformanceExecution(
                spec=prepared.spec,
                signature=prepared.signature,
                accepted=accepted,
                slots=AcceptedPuschWorkflowAdapter._performance_slots(accepted),
                lease=lease,
            )
        if prepared.spec.kind == "multi_ue":
            users = tuple(
                _project_user(config, user)
                for config, user in zip(
                    prepared.spec.configs, accepted.users, strict=True
                )
            )
            slots = (
                PuschSlotExecutionView(
                    users=users,
                    shared_receive_grid=accepted.raw_receive_grid,
                    rng_final_offset=accepted.rng_final_offset,
                ),
            )
        else:
            slots = AcceptedPuschWorkflowAdapter._aggregate_slots(
                prepared.spec, accepted
            )
        return AcceptedPuschAggregateExecution(
            spec=prepared.spec,
            signature=prepared.signature,
            accepted=accepted,
            slots=slots,
            lease=lease,
        )

    def run(self, request: PuschRequest | None = None) -> PuschExecution:
        prepared = self.prepare(request)
        accepted = self.apply(prepared)
        return self.assemble(prepared, accepted)


__all__ = [
    "AcceptedPuschAggregateExecution",
    "AcceptedPuschExecution",
    "AcceptedPuschPerformanceExecution",
    "AcceptedPuschWorkflowAdapter",
    "FronthaulEndpointProduct",
    "LogicalFronthaulProduct",
    "PhyDuRxProduct",
    "PhyRuProduct",
    "PreparedPuschExecution",
    "PuschEntityIds",
    "PuschExecution",
    "PuschIndication",
    "PuschPerformanceRadioLinkProduct",
    "PuschPerformanceSlotExecutionView",
    "PuschRequest",
    "PuschSlotExecutionView",
    "PuschStageProducts",
    "PuschUserExecutionView",
    "PuschWorkflowKind",
    "PuschWorkflowSpec",
    "RadioLinkProduct",
    "UeHighPhyProduct",
    "UeLowPhyProduct",
]
