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

"""Typed channel-driver contract consumed by :mod:`aerial_lls.sim.session`."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from types import SimpleNamespace
from typing import Callable

import torch

from aerial_lls.runtime import (
    ChannelWorkflowAdapter,
    ChannelWorkflowDriver,
    CompletionToken,
    DerivedOwnerComponents,
    DownlinkOwnerComponents,
    EntityIds,
    EntityResolver,
    ExecutionRequest,
    PlanSignature,
    ResultStorageDescriptor,
    RunSimOwnerComponents,
    UplinkOwnerComponents,
    WorkflowMetadata,
)
from aerial_lls.sim.control.dependency_graph import (
    SlotDependencyGraph,
    derived_bfw_dependency_graph,
    uplink_dependency_graph,
)
from aerial_lls.sim.control.fapi import (
    FapiIndication,
    PhyDuChannelResult,
    PhyDuResult,
    PhyDuSlotCommand,
    SchedulerRuntime,
    SlotControl,
    UeGrant,
)
from aerial_lls.sim.session.components import RuntimeComponentBinding, RuntimeOwnerRef
from aerial_lls.sim.session.state import SharedStateUpdate

ComponentBinder = Callable[[tuple[RuntimeComponentBinding, ...]], None]


class SessionExecutionAdapter:
    """Adapt channel request types to the common Block-2 request boundary.

    Channel packages keep their strongly typed numerical request objects.  The
    session transaction accepts only :class:`ExecutionRequest` and unwraps the
    channel-owned request here, in one place, before invoking the existing
    numerical adapter.
    """

    def __init__(self, delegate: ChannelWorkflowAdapter) -> None:
        self._delegate = delegate
        self.signature = delegate.signature

    def prepare(self, request: ExecutionRequest) -> object:
        if not isinstance(request, ExecutionRequest):
            raise TypeError("session adapters require an ExecutionRequest")
        return self._delegate.prepare(request.numerical_request)

    def apply(self, prepared: object) -> object:
        return self._delegate.apply(prepared)

    def preflight(self, prepared: object) -> bool:
        """Materialize request-dependent resources for a production plan.

        Compatibility adapters used by external callers may still expose a
        plan-like object without the aerial_lls lifecycle.  Returning ``False``
        keeps that path observable while production ``PreparedPlan`` owners
        always execute the strict preflight.
        """

        plan = getattr(prepared, "plan", None)
        preflight = getattr(plan, "preflight", None)
        if not callable(preflight):
            return False
        preflight(lambda: self._delegate.apply(prepared))
        return True

    def assemble(self, prepared: object, accepted: object) -> object:
        return self._delegate.assemble(prepared, accepted)


@dataclass(frozen=True, slots=True)
class SessionAllocationSpec:
    """Driver-owned projection of one composite allocation."""

    allocation_id: str
    channel: str
    ue_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.allocation_id or not self.channel:
            raise ValueError("allocation identity and channel must not be empty")
        if not self.ue_indices or any(index < 0 for index in self.ue_indices):
            raise ValueError("allocation UE indices must be non-empty and non-negative")


class SessionChannelDriver:
    """Optional session behavior with explicit, typed defaults.

    Numerical drivers inherit this class and implement the required
    :class:`~aerial_lls.runtime.ChannelWorkflowDriver` methods.  The session no
    longer probes optional behavior while a slot is executing.
    """

    channel = ""
    direction = "ul"
    audited_rng = True
    publishes_shared_state = True

    def composite_allocations(
        self, workflow: object
    ) -> tuple[SessionAllocationSpec, ...]:
        del workflow
        return ()

    def project_composite_atomically(self, workflow: object) -> bool:
        del workflow
        return False

    def composite_slot_index(self, workflow: object) -> int | None:
        del workflow
        return None

    def allocation_accepted(self, execution: object) -> object:
        return execution

    def attach_completion(
        self,
        execution: object,
        completion: CompletionToken,
        storage: ResultStorageDescriptor,
    ) -> object:
        """Attach common lifetime facts without channel-specific branching."""

        if not is_dataclass(execution) or isinstance(execution, type):
            return execution
        names = {field.name for field in fields(execution)}
        changes: dict[str, object] = {}
        if "completion" in names:
            changes["completion"] = completion
        if "storage" in names:
            changes["storage"] = storage
        return replace(execution, **changes) if changes else execution

    def create_slot_control(
        self,
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
        *,
        scheduler: SchedulerRuntime | None = None,
    ) -> SlotControl | None:
        if self.direction != "ul":
            return None
        metadata = self.metadata(workflow)
        if not metadata.ue_indices:
            return None

        def grant(index: int) -> UeGrant:
            ue_index = metadata.ue_indices[index]
            return UeGrant(
                allocation_id=(f"{metadata.channel}-{metadata.case_ids[0]}-{index}"),
                channel=metadata.channel,
                workflow=workflow,
                entities=entities_for_ue(ue_index),
                payload=payload if index == 0 else None,
                direction=self.direction,
            )

        return (scheduler or SchedulerRuntime()).schedule(
            len(metadata.ue_indices), grant
        )

    def create_execution_request(
        self,
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
        control: SlotControl | None,
        command: PhyDuSlotCommand | None,
    ) -> object | None:
        del control, command
        return self.create_request(workflow, payload, entities_for_ue)

    def component_bindings(
        self,
        prepared: object,
        entities: tuple[EntityIds, ...],
    ) -> tuple[RuntimeComponentBinding, ...]:
        plan = getattr(prepared, "plan", None)
        signature = getattr(prepared, "signature", None)
        cache_key = getattr(signature, "cache_key", "")
        components = getattr(plan, "owner_components", None)
        if components is None:
            return ()
        if not cache_key:
            raise TypeError("prepared owner components require a signature")
        if isinstance(components, RunSimOwnerComponents):
            values: list[RuntimeComponentBinding] = []
            for suffix, selected in (
                ("ul", components.uplink),
                ("dl", components.downlink),
            ):
                nested = SimpleNamespace(
                    plan=SimpleNamespace(owner_components=selected),
                    signature=SimpleNamespace(cache_key=f"{cache_key}:{suffix}"),
                )
                values.extend(self.component_bindings(nested, entities))
            return tuple(values)
        if isinstance(components, DerivedOwnerComponents):
            if not entities:
                raise ValueError("derived owner components require a DU")
            return (
                RuntimeComponentBinding(
                    RuntimeOwnerRef("phy-du", entities[0].du_id),
                    cache_key,
                    components.phy_du,
                ),
            )
        if isinstance(components, DownlinkOwnerComponents):
            if len(components.radio_links) != len(entities) or not entities:
                raise ValueError(
                    "DL owner component count does not match scheduled UEs"
                )
            if not (
                len(components.ue_low_phy)
                == len(components.ue_high_phy)
                == len(entities)
            ):
                raise ValueError(
                    "DL UE owner component count does not match scheduled UEs"
                )
            first = entities[0]
            values = [
                RuntimeComponentBinding(
                    RuntimeOwnerRef("phy-du", first.du_id),
                    cache_key,
                    components.phy_du,
                ),
                RuntimeComponentBinding(
                    RuntimeOwnerRef("du-fronthaul-endpoint", first.du_id),
                    cache_key,
                    components.du_fronthaul,
                ),
                RuntimeComponentBinding(
                    RuntimeOwnerRef(
                        "logical-fronthaul-transport",
                        first.fronthaul_association_id,
                    ),
                    cache_key,
                    components.transport,
                ),
                RuntimeComponentBinding(
                    RuntimeOwnerRef("ru-fronthaul-endpoint", first.radio_unit_id),
                    cache_key,
                    components.ru_fronthaul,
                ),
                RuntimeComponentBinding(
                    RuntimeOwnerRef("phy-ru", first.radio_unit_id),
                    cache_key,
                    components.phy_ru,
                ),
            ]
            for index, (ids, link, low, high) in enumerate(
                zip(
                    entities,
                    components.radio_links,
                    components.ue_low_phy,
                    components.ue_high_phy,
                    strict=True,
                )
            ):
                suffix = f"{cache_key}:ue:{index}"
                values.extend(
                    (
                        RuntimeComponentBinding(
                            RuntimeOwnerRef("radio-link", ids.radio_link_id),
                            suffix,
                            link,
                        ),
                        RuntimeComponentBinding(
                            RuntimeOwnerRef("ue-low-phy", ids.ue_id), suffix, low
                        ),
                        RuntimeComponentBinding(
                            RuntimeOwnerRef("ue-high-phy", ids.ue_id), suffix, high
                        ),
                    )
                )
            return tuple(values)
        if not isinstance(components, UplinkOwnerComponents):
            raise TypeError("prepared owner component set has an invalid type")
        if not (
            len(components.ue_high_phy)
            == len(components.ue_low_phy)
            == len(components.radio_links)
            == len(entities)
        ):
            raise ValueError("UL owner component count does not match scheduled UEs")
        values: list[RuntimeComponentBinding] = []
        for index, (ids, high, low, link) in enumerate(
            zip(
                entities,
                components.ue_high_phy,
                components.ue_low_phy,
                components.radio_links,
                strict=True,
            )
        ):
            suffix = f"{cache_key}:ue:{index}"
            values.extend(
                (
                    RuntimeComponentBinding(
                        RuntimeOwnerRef("ue-high-phy", ids.ue_id), suffix, high
                    ),
                    RuntimeComponentBinding(
                        RuntimeOwnerRef("ue-low-phy", ids.ue_id), suffix, low
                    ),
                    RuntimeComponentBinding(
                        RuntimeOwnerRef("radio-link", ids.radio_link_id), suffix, link
                    ),
                )
            )
        first = entities[0]
        values.extend(
            (
                RuntimeComponentBinding(
                    RuntimeOwnerRef("phy-ru", first.radio_unit_id),
                    cache_key,
                    components.phy_ru,
                ),
                RuntimeComponentBinding(
                    RuntimeOwnerRef("ru-fronthaul-endpoint", first.radio_unit_id),
                    cache_key,
                    components.ru_fronthaul,
                ),
                RuntimeComponentBinding(
                    RuntimeOwnerRef(
                        "logical-fronthaul-transport",
                        first.fronthaul_association_id,
                    ),
                    cache_key,
                    components.transport,
                ),
                RuntimeComponentBinding(
                    RuntimeOwnerRef("du-fronthaul-endpoint", first.du_id),
                    cache_key,
                    components.du_fronthaul,
                ),
                RuntimeComponentBinding(
                    RuntimeOwnerRef("phy-du", first.du_id),
                    cache_key,
                    components.phy_du,
                ),
            )
        )
        return tuple(values)

    def configure_dynamic_component_bindings(
        self,
        prepared: object,
        entities: tuple[EntityIds, ...],
        binder: ComponentBinder,
    ) -> None:
        del prepared, entities, binder

    def dependency_graph(
        self,
        metadata: WorkflowMetadata,
        entities: tuple[EntityIds, ...],
    ) -> SlotDependencyGraph:
        if self.direction == "ul":
            return uplink_dependency_graph(metadata.channel, entities)
        if self.direction == "dl":
            from aerial_lls.sim.control.dependency_graph import (
                downlink_dependency_graph,
            )

            return downlink_dependency_graph(metadata.channel, entities)
        if self.direction == "mixed" and self.channel == "runsim":
            from aerial_lls.sim.control.dependency_graph import runsim_dependency_graph

            return runsim_dependency_graph(entities)
        if self.channel == "bfw":
            return derived_bfw_dependency_graph(entities)
        return SlotDependencyGraph((), ())

    def phy_result_from_control(
        self,
        control: SlotControl,
        command: PhyDuSlotCommand,
        workflow: object,
        accepted: object,
    ) -> PhyDuResult | None:
        del workflow, accepted
        if tuple(value.request_id for value in command.commands) != tuple(
            value.request_id for value in control.requests
        ):
            raise ValueError("PHY-DU result control identities do not match")
        return PhyDuResult(
            command.command_id,
            command.cell_id,
            tuple(
                PhyDuChannelResult(
                    value.request_id,
                    value.channel,
                    value.entities,
                )
                for value in command.commands
            ),
        )

    def indications_from_control(
        self,
        control: SlotControl,
        workflow: object,
        accepted: object,
    ) -> tuple[FapiIndication, ...]:
        del control, workflow, accepted
        return ()

    def candidate_state_with_entities(
        self,
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
        entities: tuple[EntityIds, ...],
    ) -> object:
        del entities
        return self.candidate_state(
            committed, workflow, accepted, signature, plan_state
        )

    def candidate_plan_state(self, prepared: object) -> object:
        """Return the plan state needed to derive a committed session root.

        Most stateful numerical drivers publish a compact plan snapshot into
        the channel/shared-state candidate. Drivers whose accepted result is
        already sufficient may override this hook and avoid cloning unused
        mutable runtime state.
        """

        plan = getattr(prepared, "plan", None)
        snapshot = getattr(plan, "snapshot_runtime_state", None)
        if not callable(snapshot):
            raise TypeError("prepared execution has no snapshot-capable plan")
        return snapshot()

    def shared_state_update(
        self,
        workflow: object,
        accepted: object,
        plan_state: object,
        entities: tuple[EntityIds, ...],
    ) -> SharedStateUpdate:
        del workflow, accepted, plan_state, entities
        return SharedStateUpdate()

    def candidate_entity_state(
        self,
        candidate: object,
        registry: object,
        control: SlotControl,
        indications: tuple[FapiIndication, ...],
    ) -> object:
        """Derive an immutable owner-state candidate on a staging registry.

        ``registry`` is never the live session registry.  The session creates
        it from the committed root, lets the driver validate and update the
        staged owners, and publishes the returned snapshot with the same root
        swap as clock/RNG/results.
        """

        del candidate
        control_du_ids = {grant.entities.du_id for grant in control.grants}
        if len(control_du_ids) != 1:
            raise ValueError("one slot control must belong to one DU")
        registry.du(next(iter(control_du_ids))).mac.commit(control, indications)
        for grant in control.grants:
            registry.ue(grant.entities.ue_id).mac.commit(grant)
        return registry.snapshot_committed_state()

    def project_stages(self, context: object, execution: object) -> object | None:
        del context, execution
        return None


class CompatibilitySessionDriver(SessionChannelDriver):
    """One-time adapter for third-party drivers implementing the old protocol.

    Reflection is deliberately contained at registration.  Slot execution
    always calls the typed methods above and production aerial_lls drivers inherit
    :class:`SessionChannelDriver` directly.
    """

    def __init__(self, driver: ChannelWorkflowDriver) -> None:
        self._driver = driver
        self.channel = str(driver.channel)
        self.direction = str(getattr(driver, "direction", "ul"))
        self.audited_rng = bool(getattr(driver, "audited_rng", True))
        self.publishes_shared_state = bool(
            getattr(driver, "publishes_shared_state", True)
        )

    def __getattr__(self, name: str) -> object:
        return getattr(self._driver, name)

    def _optional(self, name: str) -> Callable[..., object] | None:
        value = getattr(self._driver, name, None)
        return value if callable(value) else None

    def create_slot_control(self, *args: object, **kwargs: object):
        operation = self._optional("create_slot_control")
        return operation(*args, **kwargs) if operation is not None else None

    def create_execution_request(
        self, workflow, payload, entities_for_ue, control, command
    ):
        operation = self._optional("request_from_phy_command")
        if command is not None and operation is not None:
            return operation(workflow, command)
        operation = self._optional("request_from_control")
        if control is not None and operation is not None:
            return operation(workflow, control)
        return self._driver.create_request(workflow, payload, entities_for_ue)

    def component_bindings(self, prepared, entities):
        operation = self._optional("component_bindings")
        return tuple(operation(prepared, entities)) if operation else ()

    def configure_dynamic_component_bindings(self, prepared, entities, binder) -> None:
        operation = self._optional("configure_dynamic_component_bindings")
        if operation:
            operation(prepared, entities, binder)

    def phy_result_from_control(self, control, command, workflow, accepted):
        operation = self._optional("phy_result_from_control")
        return operation(control, command, workflow, accepted) if operation else None

    def indications_from_control(self, control, workflow, accepted):
        operation = self._optional("indications_from_control")
        return tuple(operation(control, workflow, accepted)) if operation else ()

    def candidate_state_with_entities(
        self, committed, workflow, accepted, signature, plan_state, entities
    ):
        operation = self._optional("candidate_state_with_entities")
        if operation:
            return operation(
                committed, workflow, accepted, signature, plan_state, entities
            )
        return self._driver.candidate_state(
            committed, workflow, accepted, signature, plan_state
        )

    def candidate_entity_state(self, candidate, registry, control, indications):
        operation = self._optional("candidate_entity_state")
        if operation is not None:
            return operation(candidate, registry, control, indications)
        # Old third-party drivers may still expose the imperative spelling.
        operation = self._optional("commit_entity_state")
        if operation is not None:
            operation(candidate, registry, control, indications)
            return registry.snapshot_committed_state()
        return super().candidate_entity_state(candidate, registry, control, indications)

    def shared_state_update(self, workflow, accepted, plan_state, entities):
        operation = self._optional("shared_state_update")
        return (
            operation(workflow, accepted, plan_state, entities)
            if operation
            else SharedStateUpdate()
        )

    def project_stages(self, context, execution):
        operation = self._optional("project_stages")
        return operation(context, execution) if operation else None


def normalize_session_driver(
    driver: ChannelWorkflowDriver,
) -> SessionChannelDriver:
    if isinstance(driver, SessionChannelDriver):
        return driver
    return CompatibilitySessionDriver(driver)


__all__ = [
    "CompatibilitySessionDriver",
    "ComponentBinder",
    "SessionExecutionAdapter",
    "SessionAllocationSpec",
    "SessionChannelDriver",
    "normalize_session_driver",
]
