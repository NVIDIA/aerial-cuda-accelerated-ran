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

"""PUSCH plug-in for the channel-neutral transactional simulation session."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from aerial_lls.pusch import (
    AcceptedPuschWorkflowAdapter,
    PuschCaseConfig,
    PuschCasePlan,
    PuschCaseResult,
    PuschHarqPlan,
    PuschHarqResult,
    PuschMultiUeHarqPlan,
    PuschMultiUeHarqResult,
    PuschMultiUePersistentPlan,
    PuschMultiUePersistentResult,
    PuschMultiUePlan,
    PuschMultiUeResult,
    PuschPerformancePlan,
    PuschPerformanceResult,
    PuschPerformanceRuntimeState,
    PuschRequest,
    PuschWorkflowSpec,
)
from aerial_lls.runtime import (
    ChannelWorkflowAdapter,
    DeviceRuntime,
    EntityIds,
    EntityResolver,
    PlanSignature,
    StageHook,
    WorkflowMetadata,
)
from aerial_lls.sim.control.fapi import (
    DuMacState,
    FapiIndication,
    HarqProcessState,
    PhyDuChannelResult,
    PhyDuResult,
    PhyDuSlotCommand,
    PhyFapiAdapter,
    SchedulerRuntime,
    SlotControl,
    UeGrant,
    UeMacState,
)
from aerial_lls.sim.drivers.contracts import SessionChannelDriver
from aerial_lls.sim.session.components import (
    RuntimeComponentBinding,
    RuntimeOwnerRef,
)
from aerial_lls.sim.session.state import SharedStateUpdate
from aerial_lls.sim.slots.stages import (
    ChannelRxInput,
    ChannelStageContext,
    ChannelStageView,
    ChannelTxOutput,
    RadioLinkOutput,
    RuAggregate,
    uplink_fronthaul_transfers,
)


@dataclass(frozen=True, slots=True)
class HarqSoftBufferState:
    ue_index: int
    harq_process_id: int
    redundancy_version: int
    new_data_indicator: int
    values: torch.Tensor


@dataclass(frozen=True, slots=True)
class PersistentReceiverState:
    ue_index: int
    fo_compensation_buffer: torch.Tensor


@dataclass(frozen=True, slots=True)
class FadingState:
    ue_index: int
    signature: PlanSignature
    runtime_state: PuschPerformanceRuntimeState


@dataclass(frozen=True, slots=True)
class PuschPhyDuState:
    harq_buffers: tuple[HarqSoftBufferState, ...] = ()
    persistent_receivers: tuple[PersistentReceiverState, ...] = ()


@dataclass(frozen=True, slots=True)
class PuschRadioLinkState:
    fading: tuple[FadingState, ...] = ()


@dataclass(frozen=True, slots=True)
class PuschSessionState:
    version: int = 0
    du_mac: DuMacState = DuMacState()
    ue_macs: tuple[UeMacState, ...] = ()
    phy_du: PuschPhyDuState = PuschPhyDuState()
    radio_links: PuschRadioLinkState = PuschRadioLinkState()

    @property
    def harq_buffers(self) -> tuple[HarqSoftBufferState, ...]:
        return self.phy_du.harq_buffers

    @property
    def persistent_receivers(self) -> tuple[PersistentReceiverState, ...]:
        return self.phy_du.persistent_receivers

    @property
    def fading(self) -> tuple[FadingState, ...]:
        return self.radio_links.fading


PuschAdapterFactory = Callable[..., AcceptedPuschWorkflowAdapter]


class PuschWorkflowDriver(SessionChannelDriver):
    """Project PUSCH configuration and state onto the common session core."""

    channel = "pusch"
    direction = "ul"
    audited_rng = True
    publishes_shared_state = True

    def __init__(
        self,
        adapter_factory: PuschAdapterFactory = AcceptedPuschWorkflowAdapter,
    ) -> None:
        self._adapter_factory = adapter_factory

    @staticmethod
    def normalize(
        workflow: PuschCaseConfig | PuschWorkflowSpec,
    ) -> PuschWorkflowSpec:
        return (
            PuschWorkflowSpec.single(workflow)
            if isinstance(workflow, PuschCaseConfig)
            else workflow
        )

    def initial_state(self) -> PuschSessionState:
        return PuschSessionState()

    def reset_state(self, committed: object) -> PuschSessionState:
        if not isinstance(committed, PuschSessionState):
            raise TypeError("PUSCH committed state has an invalid type")
        return PuschSessionState(version=committed.version + 1)

    def state_version(self, state: object) -> int:
        if not isinstance(state, PuschSessionState):
            raise TypeError("PUSCH state has an invalid type")
        return state.version

    def metadata(self, workflow: object) -> WorkflowMetadata:
        if not isinstance(workflow, (PuschCaseConfig, PuschWorkflowSpec)):
            raise TypeError("PUSCH workflow has an invalid type")
        spec = self.normalize(workflow)
        numerology = spec.configs[0].carrier.numerology
        if any(config.carrier.numerology != numerology for config in spec.configs):
            raise ValueError("one PUSCH workflow must use one carrier numerology")
        return WorkflowMetadata(
            channel=self.channel,
            kind=spec.kind,
            logical_slot_count=spec.logical_slot_count,
            numerology=numerology,
            ue_indices=tuple(dict.fromkeys(config.ue_index for config in spec.configs)),
            case_ids=tuple(config.case_id for config in spec.configs),
        )

    def create_adapter(
        self,
        runtime: DeviceRuntime,
        workflow: object,
        *,
        stage_hook: StageHook | None,
    ) -> ChannelWorkflowAdapter:
        if not isinstance(workflow, (PuschCaseConfig, PuschWorkflowSpec)):
            raise TypeError("PUSCH workflow has an invalid type")
        return self._adapter_factory(
            runtime,
            self.normalize(workflow),
            stage_hook=stage_hook,
        )

    def create_request(
        self,
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
    ) -> PuschRequest | None:
        if not isinstance(workflow, (PuschCaseConfig, PuschWorkflowSpec)):
            raise TypeError("PUSCH workflow has an invalid type")
        spec = self.normalize(workflow)
        if spec.kind not in {"single", "harq"}:
            return None
        config = spec.configs[0]
        return PuschRequest(
            config,
            payload,
            entities_for_ue(config.ue_index),
        )

    def create_slot_control(
        self,
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
        *,
        scheduler: SchedulerRuntime | None = None,
    ) -> SlotControl:
        if not isinstance(workflow, (PuschCaseConfig, PuschWorkflowSpec)):
            raise TypeError("PUSCH workflow has an invalid type")
        spec = self.normalize(workflow)

        def grant(index: int) -> UeGrant:
            config = spec.configs[index]
            ndi = (
                spec.new_data_indicators[0]
                if spec.kind == "harq" and spec.new_data_indicators
                else 1
            )
            return UeGrant(
                allocation_id=f"pusch-{config.case_id}-{index}",
                channel=self.channel,
                workflow=config,
                entities=entities_for_ue(config.ue_index),
                payload=payload if index == 0 else None,
                harq_process_id=config.harq_process_id,
                redundancy_version=config.coding.redundancy_version,
                new_data_indicator=int(ndi),
                # A physical UE may carry more than one independently
                # configured PUSCH PDU in the same slot (TC7713).  Entity
                # identity alone is therefore too coarse for persistent FAPI
                # configuration ownership.  The authored PDU position is
                # stable within the workflow and keeps those configurations
                # distinct without changing scheduling order.
                configuration_id=f"cfg-pusch-{config.case_id}-{index}",
            )

        return (scheduler or SchedulerRuntime()).schedule(len(spec.configs), grant)

    def request_from_control(
        self,
        workflow: object,
        control: SlotControl,
    ) -> PuschRequest | None:
        spec = self.normalize(workflow)  # type: ignore[arg-type]
        if spec.kind not in {"single", "harq"}:
            return None
        request = control.requests[0]
        return PuschRequest(
            spec.configs[0],
            PhyFapiAdapter.request_payload(request),
            request.entities,
        )

    def request_from_phy_command(
        self,
        workflow: object,
        command: PhyDuSlotCommand,
    ) -> PuschRequest | None:
        spec = self.normalize(workflow)  # type: ignore[arg-type]
        if spec.kind not in {"single", "harq"}:
            return None
        if len(command.commands) != len(spec.configs):
            raise ValueError("PUSCH PHY-DU command does not match its workflow")
        pdu = command.commands[0]
        if pdu.channel != self.channel or pdu.configuration != spec.configs[0]:
            raise ValueError("PUSCH PHY-DU command has an invalid configuration")
        return PuschRequest(spec.configs[0], pdu.payload, pdu.entities)

    def create_execution_request(
        self,
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
        control: SlotControl | None,
        command: PhyDuSlotCommand | None,
    ) -> PuschRequest | None:
        if command is not None:
            return self.request_from_phy_command(workflow, command)
        if control is not None:
            return self.request_from_control(workflow, control)
        return self.create_request(workflow, payload, entities_for_ue)

    @staticmethod
    def phy_result_from_control(
        control: SlotControl,
        command: PhyDuSlotCommand,
        workflow: object,
        accepted: object,
    ) -> PhyDuResult | None:
        if not isinstance(workflow, (PuschCaseConfig, PuschWorkflowSpec)):
            raise TypeError("PUSCH workflow has an invalid type")
        spec = PuschWorkflowDriver.normalize(workflow)
        users = PuschWorkflowDriver._final_users(spec, accepted)
        if not users:
            return None
        if len(users) != len(command.commands):
            raise ValueError("PUSCH PHY-DU results do not match scheduled requests")
        if tuple(value.request_id for value in command.commands) != tuple(
            value.request_id for value in control.requests
        ):
            raise ValueError("PUSCH command/result control identities do not match")
        return PhyDuResult(
            command.command_id,
            command.cell_id,
            tuple(
                PhyDuChannelResult(
                    request_id=pdu.request_id,
                    channel=pdu.channel,
                    entities=pdu.entities,
                    crc=getattr(receiver, "transport_block_error", None),
                    rx_data=getattr(receiver, "decoded_transport_block", None),
                    uci=getattr(receiver, "uci", None),
                )
                for (_config, receiver, _rv, _ndi), pdu in zip(
                    users, command.commands, strict=True
                )
            ),
        )

    @staticmethod
    def indications_from_control(
        control: SlotControl,
        workflow: object,
        accepted: object,
    ) -> tuple[FapiIndication, ...]:
        if not isinstance(workflow, (PuschCaseConfig, PuschWorkflowSpec)):
            raise TypeError("PUSCH workflow has an invalid type")
        spec = PuschWorkflowDriver.normalize(workflow)
        users = PuschWorkflowDriver._final_users(spec, accepted)
        if not users:
            return ()
        if len(users) != len(control.requests):
            raise ValueError("PUSCH indications do not match scheduled requests")
        indications = []
        for (_config, receiver, _rv, _ndi), request in zip(
            users, control.requests, strict=True
        ):
            indications.append(
                PhyFapiAdapter.build_indication(
                    request,
                    crc=getattr(receiver, "transport_block_error", None),
                    rx_data=getattr(receiver, "decoded_transport_block", None),
                    uci=getattr(receiver, "uci", None),
                )
            )
        return tuple(indications)

    @staticmethod
    def component_bindings(
        prepared: object,
        entity_ids: tuple[EntityIds, ...],
    ) -> tuple[RuntimeComponentBinding, ...]:
        plan = getattr(prepared, "plan", None)
        if isinstance(plan, (PuschCasePlan, PuschPerformancePlan, PuschHarqPlan)):
            graphs = ((plan.config.ue_index, plan.components, ""),)
            phy_du_owners: tuple[tuple[str, object], ...] = ()
        elif isinstance(plan, PuschMultiUePlan):
            graphs = tuple(
                (value.config.ue_index, value.components, str(index))
                for index, value in enumerate(plan.user_plans)
            )
            phy_du_owners = (("slot", plan.phy_du_component),)
        elif isinstance(plan, (PuschMultiUeHarqPlan, PuschMultiUePersistentPlan)):
            children = tuple(getattr(plan, "_plans", ()))
            if not children:
                return ()
            graphs = tuple(
                (
                    value.config.ue_index,
                    value.components,
                    f"{slot_index}:{pdu_index}",
                )
                for slot_index, child in enumerate(children)
                for pdu_index, value in enumerate(child.user_plans)
            )
            phy_du_owners = tuple(
                (f"slot:{slot_index}", child.phy_du_component)
                for slot_index, child in enumerate(children)
            )
        else:
            return ()
        signature = getattr(prepared, "signature", None)
        cache_key = getattr(signature, "cache_key", "")
        if not cache_key:
            raise TypeError("prepared PUSCH execution has no signature")
        return PuschWorkflowDriver._component_graph_bindings(
            cache_key=cache_key,
            graphs=graphs,
            phy_du_owners=phy_du_owners,
            entity_ids=entity_ids,
        )

    @staticmethod
    def configure_dynamic_component_bindings(
        prepared: object,
        entity_ids: tuple[EntityIds, ...],
        binder: Callable[[tuple[RuntimeComponentBinding, ...]], None],
    ) -> None:
        """Bind slot-created persistent/HARQ plans before they execute."""

        plan = getattr(prepared, "plan", None)
        if not isinstance(plan, (PuschMultiUeHarqPlan, PuschMultiUePersistentPlan)):
            return
        signature = getattr(prepared, "signature", None)
        cache_key = getattr(signature, "cache_key", "")
        if not cache_key:
            raise TypeError("prepared PUSCH execution has no signature")

        def bind_child(child: PuschMultiUePlan, slot_index: int) -> None:
            graphs = tuple(
                (
                    value.config.ue_index,
                    value.components,
                    f"{slot_index}:{pdu_index}",
                )
                for pdu_index, value in enumerate(child.user_plans)
            )
            binder(
                PuschWorkflowDriver._component_graph_bindings(
                    cache_key=cache_key,
                    graphs=graphs,
                    phy_du_owners=((f"slot:{slot_index}", child.phy_du_component),),
                    entity_ids=entity_ids,
                )
            )

        plan.set_component_binding_hook(bind_child)

    @staticmethod
    def _component_graph_bindings(
        cache_key: str,
        graphs: tuple[tuple[int, object, str], ...],
        phy_du_owners: tuple[tuple[str, object], ...],
        entity_ids: tuple[EntityIds, ...],
    ) -> tuple[RuntimeComponentBinding, ...]:
        ue_indices = tuple(dict.fromkeys(value[0] for value in graphs))
        if len(ue_indices) != len(entity_ids):
            raise ValueError("PUSCH component graph does not match scheduled UEs")
        by_ue_index = dict(zip(ue_indices, entity_ids, strict=True))
        bindings: list[RuntimeComponentBinding] = []
        for ue_index, graph, suffix in graphs:
            ids = by_ue_index[ue_index]
            key = cache_key if not suffix else f"{cache_key}:{suffix}"
            values = (
                ("ue-high-phy", ids.ue_id, graph.ue_high_phy),
                ("ue-low-phy", ids.ue_id, graph.ue_low_phy),
                ("radio-link", ids.radio_link_id, graph.radio_link),
                ("phy-ru", ids.radio_unit_id, graph.phy_ru),
                (
                    "ru-fronthaul-endpoint",
                    ids.radio_unit_id,
                    graph.ru_fronthaul,
                ),
                (
                    "logical-fronthaul-transport",
                    ids.fronthaul_association_id,
                    graph.transport,
                ),
                (
                    "du-fronthaul-endpoint",
                    ids.du_id,
                    graph.du_fronthaul,
                ),
                ("phy-du", ids.du_id, graph.phy_du),
            )
            bindings.extend(
                RuntimeComponentBinding(
                    RuntimeOwnerRef(role, owner_id),  # type: ignore[arg-type]
                    key,
                    component,
                )
                for role, owner_id, component in values
            )
        if not entity_ids:
            raise ValueError("PUSCH component binding requires scheduled entities")
        du_id = entity_ids[0].du_id
        for suffix, owner in phy_du_owners:
            bindings.append(
                RuntimeComponentBinding(
                    RuntimeOwnerRef("phy-du", du_id),
                    f"{cache_key}:{suffix}",
                    owner,
                )
            )
        return tuple(bindings)

    @staticmethod
    def final_rng_offset(accepted: object) -> torch.Tensor:
        value = getattr(accepted, "rng_final_offset", None)
        if isinstance(value, torch.Tensor):
            return value
        slots = getattr(accepted, "slots", ())
        if slots:
            value = getattr(slots[-1], "rng_final_offset", None)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError("accepted PUSCH result has no final RNG offset")
        return value

    @staticmethod
    def _receiver_buffer(receiver: object) -> torch.Tensor | None:
        trace = getattr(receiver, "trace", None)
        if trace is not None:
            value = trace.get("derate_matched_llrs")
            if isinstance(value, torch.Tensor):
                return value
        value = getattr(receiver, "derate_matched_llrs", None)
        return value if isinstance(value, torch.Tensor) else None

    @staticmethod
    def _final_users(
        spec: PuschWorkflowSpec,
        accepted: object,
    ) -> tuple[tuple[PuschCaseConfig, object, int, int], ...]:
        if isinstance(accepted, PuschCaseResult):
            config = spec.configs[0]
            return ((config, accepted.receiver, config.coding.redundancy_version, 1),)
        if isinstance(accepted, PuschMultiUeResult):
            return tuple(
                (config, user.receiver, config.coding.redundancy_version, 1)
                for config, user in zip(spec.configs, accepted.users, strict=True)
            )
        if isinstance(accepted, PuschHarqResult):
            config = accepted.configs[-1]
            return (
                (
                    config,
                    accepted.slots[-1].receiver,
                    accepted.redundancy_versions[-1],
                    accepted.new_data_indicators[-1],
                ),
            )
        if isinstance(
            accepted,
            (PuschMultiUeHarqResult, PuschMultiUePersistentResult),
        ):
            configs = accepted.configs[-1]
            slot = accepted.slots[-1]
            ndis = accepted.new_data_indicators[-1]
            return tuple(
                (config, user.receiver, config.coding.redundancy_version, ndi)
                for config, user, ndi in zip(configs, slot.users, ndis, strict=True)
            )
        if isinstance(accepted, PuschPerformanceResult):
            config = spec.configs[0]
            slot = accepted.slots[-1]
            return (
                (
                    config,
                    slot.receiver,
                    slot.redundancy_version,
                    slot.new_data_indicator,
                ),
            )
        return ()

    def candidate_state(
        self,
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> PuschSessionState:
        return self._candidate_state(
            committed=committed,
            workflow=workflow,
            accepted=accepted,
            signature=signature,
            plan_state=plan_state,
            entities=(),
        )

    def candidate_state_with_entities(
        self,
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
        entities: tuple[EntityIds, ...],
    ) -> PuschSessionState:
        return self._candidate_state(
            committed=committed,
            workflow=workflow,
            accepted=accepted,
            signature=signature,
            plan_state=plan_state,
            entities=entities,
        )

    def _candidate_state(
        self,
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
        entities: tuple[EntityIds, ...],
    ) -> PuschSessionState:
        if not isinstance(committed, PuschSessionState):
            raise TypeError("PUSCH committed state has an invalid type")
        if not isinstance(workflow, (PuschCaseConfig, PuschWorkflowSpec)):
            raise TypeError("PUSCH workflow has an invalid type")
        spec = self.normalize(workflow)
        harq = {
            (state.ue_index, state.harq_process_id): state
            for state in committed.harq_buffers
        }
        persistent = {state.ue_index: state for state in committed.persistent_receivers}
        final_users = self._final_users(spec, accepted)
        ue_indices = tuple(dict.fromkeys(config.ue_index for config in spec.configs))
        if entities and len(ue_indices) != len(entities):
            raise ValueError("PUSCH state entities do not match configured UEs")
        entity_by_ue_index = dict(zip(ue_indices, entities, strict=True))
        processes = []
        ue_processes: dict[str, list[HarqProcessState]] = {}
        for config, receiver, rv, ndi in final_users:
            process = HarqProcessState(
                ue_id=(
                    entity_by_ue_index[config.ue_index].ue_id
                    if entities
                    else f"ue-{config.ue_index}"
                ),
                process_id=config.harq_process_id,
                redundancy_version=int(rv),
                new_data_indicator=int(ndi),
                attempt=0 if int(ndi) else 1,
            )
            processes.append(process)
            ue_processes.setdefault(process.ue_id, []).append(process)
            if config.harq.enabled or spec.kind in {"harq", "multi_ue_harq"}:
                buffer = self._receiver_buffer(receiver)
                if buffer is not None:
                    harq[(config.ue_index, config.harq_process_id)] = (
                        HarqSoftBufferState(
                            ue_index=config.ue_index,
                            harq_process_id=config.harq_process_id,
                            redundancy_version=int(rv),
                            new_data_indicator=int(ndi),
                            values=buffer.clone(),
                        )
                    )
            if config.receiver.weighted_average_cfo_enabled:
                persistent[config.ue_index] = PersistentReceiverState(
                    config.ue_index,
                    receiver.equalizer.fo_compensation_buffer_output.clone(),
                )
        fading = {state.signature.cache_key: state for state in committed.fading}
        if isinstance(plan_state, PuschPerformanceRuntimeState):
            fading[signature.cache_key] = FadingState(
                spec.configs[0].ue_index, signature, plan_state
            )
        return PuschSessionState(
            version=committed.version + 1,
            du_mac=DuMacState(
                version=committed.du_mac.version + 1,
                harq_processes=tuple(processes),
            ),
            ue_macs=tuple(
                UeMacState(
                    ue_id,
                    next(
                        (
                            state.version + 1
                            for state in committed.ue_macs
                            if state.ue_id == ue_id
                        ),
                        1,
                    ),
                    tuple(ue_processes[ue_id]),
                )
                for ue_id in sorted(ue_processes)
            ),
            phy_du=PuschPhyDuState(
                harq_buffers=tuple(harq[key] for key in sorted(harq)),
                persistent_receivers=tuple(
                    persistent[key] for key in sorted(persistent)
                ),
            ),
            radio_links=PuschRadioLinkState(
                fading=tuple(fading[key] for key in sorted(fading))
            ),
        )

    @staticmethod
    def candidate_entity_state(
        candidate: object,
        registry: object,
        control: SlotControl,
        indications: tuple[FapiIndication, ...],
    ) -> object:
        if not isinstance(candidate, PuschSessionState):
            raise TypeError("PUSCH candidate state has an invalid type")
        dus = getattr(registry, "dus")
        if len(dus) != 1:
            raise ValueError("Phase-1 PUSCH requires exactly one DU")
        du = dus[0]
        du.mac.state = candidate.du_mac
        du.mac.last_control = control
        du.mac.last_indications = indications
        grants = {grant.entities.ue_id: grant for grant in control.grants}
        grants_by_ue_index = {
            getattr(grant.workflow, "ue_index", index): grant
            for index, grant in enumerate(control.grants)
        }
        for state in candidate.ue_macs:
            ue = registry.ue(state.ue_id)
            ue.mac.state = state
            ue.mac.last_grant = grants.get(state.ue_id)
        du.phy_du.commit_state("pusch", candidate.phy_du)
        for fading in candidate.radio_links.fading:
            grant = grants_by_ue_index.get(fading.ue_index)
            if grant is None:
                raise ValueError("PUSCH fading state has no scheduled UE grant")
            registry.radio_link(grant.entities.radio_link_id).pipeline.commit_state(
                "pusch", fading
            )
        return registry.snapshot_committed_state()

    @staticmethod
    def shared_state_update(
        workflow: object,
        accepted: object,
        plan_state: object,
        entities: tuple[object, ...],
    ) -> SharedStateUpdate:
        del workflow, accepted
        if not isinstance(plan_state, PuschPerformanceRuntimeState):
            return SharedStateUpdate()
        if len(entities) != 1:
            return SharedStateUpdate()
        link_id = getattr(entities[0], "radio_link_id", "")
        return SharedStateUpdate(fading_by_link=((link_id, plan_state),))

    @staticmethod
    def project_stages(
        context: ChannelStageContext, execution: object
    ) -> ChannelStageView:
        accepted = getattr(execution, "accepted", None)
        if not isinstance(accepted, PuschCaseResult):
            raise TypeError(
                "PUSCH stage projection currently requires a single-case execution"
            )
        if len(context.ue_ids) != 1:
            raise ValueError("single-case PUSCH projection requires one UE")
        ue_id = context.ue_ids[0]
        link_id = context.radio_link_ids[0]
        tx = ChannelTxOutput(
            allocation_id=context.allocation_id,
            channel=context.channel,
            ue_id=ue_id,
            regular_grid=accepted.transmit.resource_grid,
            time_waveform=accepted.transmit.time_waveform,
        )
        link = RadioLinkOutput(
            link_id=link_id,
            ue_id=ue_id,
            regular_grid=accepted.clean_receive_grid,
            channel_truth=accepted.channel_matrix,
        )
        aggregate = RuAggregate(
            radio_unit_id=context.radio_unit_id,
            link_ids=(link_id,),
            regular_grid=accepted.raw_receive_grid,
            prach_grid=accepted.raw_prach_grid,
            clean_regular_grid=accepted.clean_receive_grid,
            noise=accepted.channel_noise,
            fronthaul_transfers=uplink_fronthaul_transfers(
                regular_grid=accepted.raw_receive_grid,
                prach_grid=accepted.raw_prach_grid,
            ),
        )
        rx = ChannelRxInput(
            allocation_id=context.allocation_id,
            channel=context.channel,
            regular_grid=accepted.raw_receive_grid,
            prach_grid=accepted.raw_prach_grid,
        )
        return ChannelStageView(
            context=context,
            tx_outputs=(tx,),
            link_outputs=(link,),
            ru_aggregate=aggregate,
            rx_inputs=(rx,),
        )


__all__ = [
    "FadingState",
    "HarqSoftBufferState",
    "PersistentReceiverState",
    "PuschSessionState",
    "PuschWorkflowDriver",
]
