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

"""The sole transaction owner for one accepted logical slot execution."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING

from aerial_lls.runtime import (
    ChannelContributionSpec,
    CompletionToken,
    CompositeSlotSpec,
    ExecutionRequest,
    PlanSignature,
    ResultStorageDescriptor,
    SlotIdentity,
    require_numerical_execution_scope,
)
from aerial_lls.sim.drivers.contracts import SessionExecutionAdapter

from .state import SharedStateUpdate, advance_shared_state

if TYPE_CHECKING:
    from aerial_lls.sim.control.fapi import (
        FapiConfigurationDecision,
        FapiIndication,
        FapiIndicationBundle,
        PhyDuResult,
        PhyDuSlotCommand,
        SchedulerRuntime,
        SlotControl,
    )
    from aerial_lls.sim.drivers.contracts import SessionChannelDriver
    from aerial_lls.sim.topology.runtime_entities import (
        DuEntity,
        EntityRuntimeStateSnapshot,
        _EntityStatePublication,
    )

    from .session import SimulationSession, SlotCommitCandidate, SlotTransaction


class SlotExecutor:
    """Execute channel drivers through one schedule/validate/commit flow.

    ``SimulationSession`` owns durable lifecycle state.  ``SlotExecutor`` owns
    the transaction algorithm that advances that state.  Channel drivers own
    typed numerical preparation and projection only.
    """

    def __init__(self, session: SimulationSession) -> None:
        self._session = session

    def execute(
        self,
        channel: str,
        workflow: object,
        payload: object | None = None,
        *,
        slot_spec: CompositeSlotSpec | None = None,
        rollback_on_failure: bool = True,
    ) -> object:
        """Run and atomically publish one channel or composite slot plan."""

        session = self._session
        require_numerical_execution_scope("slot-executor.execute")
        if not isinstance(rollback_on_failure, bool):
            raise TypeError("rollback_on_failure must be a boolean")
        if session._closed:
            raise RuntimeError("the simulation session is closed")
        retention = (
            session.device_runtime.plan_cache._retain_for_slot(
                tuple(session._fapi_plan_keys.values())
            )
            if rollback_on_failure
            else nullcontext()
        )
        with retention:
            return self._execute(
                channel,
                workflow,
                payload,
                slot_spec=slot_spec,
                rollback_on_failure=rollback_on_failure,
            )

    def _execute(
        self,
        channel: str,
        workflow: object,
        payload: object | None = None,
        *,
        slot_spec: CompositeSlotSpec | None = None,
        rollback_on_failure: bool = True,
    ) -> object:

        from aerial_lls.sim.errors import CapabilityError

        from .session import (
            EntityStateRoot,
            SessionLifecycle,
            SimulationResultRecord,
            SlotCommitCandidate,
            SlotTransaction,
        )

        session = self._session
        require_numerical_execution_scope("slot-executor.execute")
        if not isinstance(rollback_on_failure, bool):
            raise TypeError("rollback_on_failure must be a boolean")
        if session._closed:
            raise RuntimeError("the simulation session is closed")
        committed_root = session._state_root
        name = str(channel).lower()
        try:
            driver = session._drivers[name]
        except KeyError as error:
            raise KeyError(f"channel {name!r} is not registered") from error
        metadata = driver.metadata(workflow)
        if metadata.channel != name:
            raise ValueError("channel driver metadata does not match its registration")
        candidate_clock = session._candidate_clock(metadata)
        direction = driver.direction
        entity_resolver = lambda index: session._entities_for_ue_index(
            index, direction=direction
        )
        entities = tuple(entity_resolver(index) for index in metadata.ue_indices)
        session._require_execution_capability(name, entities)
        dependency_graph = driver.dependency_graph(metadata, entities)
        dependency_graph.topological_order()
        du_ids = {value.du_id for value in entities}
        if len(du_ids) != 1:
            raise CapabilityError(
                "one channel execution currently requires one DU scheduling domain"
            )
        du = session.entities.du(next(iter(du_ids)))
        scheduler = du.mac.scheduler
        candidate_scheduler = scheduler._candidate()
        control = driver.create_slot_control(
            workflow,
            payload,
            entity_resolver,
            scheduler=candidate_scheduler,
        )
        decision = candidate_scheduler.consume_configuration_decision()
        candidate_plan_keys = dict(session._fapi_plan_keys)
        invalidated_keys: tuple[str, ...] = ()
        if decision is not None:
            invalidated_keys = _invalidate_slot_configuration_plans(
                candidate_plan_keys, du.id, decision
            )
        phy_du_command = (
            du.phy_du.fapi.build_slot_command(
                control.fapi,
                absolute_slot=session.clock.absolute_slot,
                logical_slot_count=metadata.logical_slot_count,
            )
            if control is not None
            else None
        )
        transaction = SlotTransaction(
            committed_versions=session.state_versions,
            rng_state=session.rng_state,
            shared_state=session.shared_state,
            snapshot_plan_state=rollback_on_failure,
        )
        completion: CompletionToken | None = None
        pinned_resource_key: str | None = None
        try:
            adapter = SessionExecutionAdapter(
                driver.create_adapter(
                    session.device_runtime, workflow, stage_hook=session._checkpoint
                )
            )
            resolved_slot = slot_spec or _default_slot_spec(
                driver=driver,
                metadata=metadata,
                workflow=workflow,
                payload=payload,
                absolute_slot=session.clock.absolute_slot,
            )
            if resolved_slot.identity.numerology != metadata.numerology:
                raise ValueError(
                    "execution request slot numerology does not match workflow"
                )
            adapter_signature = adapter.signature
            _validate_slot_adapter_signature(
                session, adapter_signature, control, candidate_plan_keys, du.id
            )
            channel_request = driver.create_execution_request(
                workflow,
                payload,
                entity_resolver,
                control,
                phy_du_command,
            )
            request = ExecutionRequest(
                channel=name,
                slot=resolved_slot,
                workflow=workflow,
                payload=payload,
                committed_state=committed_root,
                state_generation=committed_root.generation,
                control=control,
                command=phy_du_command,
                numerical_request=channel_request,
            )
            session.device_runtime.telemetry.increment("execution_request_count")
            session.device_runtime.telemetry.increment(
                "execution_request_contribution_count",
                len(request.slot.contributions),
            )
            with transaction.rng.capture():
                prepared = adapter.prepare(request)
                resource_key = getattr(prepared.plan, "_runtime_resource_key", None)
                if isinstance(resource_key, str):
                    session.device_runtime.resources.acquire(resource_key)
                    pinned_resource_key = resource_key
                _register_prepared_slot_plan(session, adapter_signature, prepared)
                transaction.bind_plan(prepared.plan)
                driver.configure_dynamic_component_bindings(
                    prepared,
                    entities,
                    session.entities.bind_components,
                )
                session.entities.bind_components(
                    driver.component_bindings(prepared, entities)
                )
                session._checkpoint("transaction.after_prepare")
                accepted = adapter.apply(prepared)
                session.entities.bind_components(
                    driver.component_bindings(prepared, entities)
                )
                session._checkpoint("transaction.after_apply")
                requires_host_validation = bool(
                    session._rng_shadow_validation and driver.audited_rng
                )
                if requires_host_validation:
                    session.device_runtime.context.synchronize(
                        session.device_runtime.telemetry
                    )
                completion = session.device_runtime.completion_token(
                    synchronized=requires_host_validation
                )
                if requires_host_validation:
                    transaction.rng.validate_final_offset(
                        driver.final_rng_offset(accepted)
                    )
                else:
                    transaction.rng.validate_without_trace()
                session._checkpoint("transaction.after_rng_validation")
                execution = adapter.assemble(prepared, accepted)
                storage = ResultStorageDescriptor.from_execution(
                    execution,
                    device=session.device_runtime.context.device,
                )
                execution = driver.attach_completion(execution, completion, storage)
                if getattr(execution, "completion", None) is not completion:
                    # Compatibility-only executions without the typed lifetime
                    # fields remain safe, but cannot cross asynchronously.
                    completion.wait()
                    session.device_runtime.telemetry.increment(
                        "completion_token_compatibility_wait_count"
                    )
            session._checkpoint("transaction.after_assemble")
            (phy_du_result, indication_bundle, indications) = (
                _build_slot_indication_products(
                    driver=driver,
                    du=du,
                    workflow=workflow,
                    control=control,
                    phy_du_command=phy_du_command,
                    accepted=accepted,
                )
            )
            signature = _register_slot_execution_signature(
                session=session,
                execution=execution,
                adapter_signature=adapter_signature,
                prepared=prepared,
            )
            plan_state = driver.candidate_plan_state(prepared)
            candidate_channel_state = driver.candidate_state_with_entities(
                session.channel_state(name),
                workflow,
                accepted,
                signature,
                plan_state,
                entities,
            )
            candidate_state_version = driver.state_version(candidate_channel_state)
            candidate_rng_state = transaction.rng.candidate_state
            shared_update = driver.shared_state_update(
                workflow, accepted, plan_state, entities
            )
            if not isinstance(shared_update, SharedStateUpdate):
                raise TypeError("channel shared-state update has an invalid type")
            candidate_shared_state = advance_shared_state(
                session.shared_state,
                entities=entities if driver.publishes_shared_state else (),
                absolute_slot=candidate_clock.absolute_slot,
                rng=candidate_rng_state,
                update=shared_update,
            )
            transaction.stage_shared_state(candidate_shared_state)
            session._checkpoint("transaction.after_shared_state")
            record = SimulationResultRecord(
                sequence=len(session.results.records),
                channel=name,
                workflow=metadata.kind,
                signature=signature,
                start_absolute_slot=session.clock.absolute_slot,
                end_absolute_slot=candidate_clock.absolute_slot,
                case_ids=metadata.case_ids,
                state_version=candidate_state_version,
                rng_version=candidate_rng_state.version,
                direction=driver.direction,
            )
            candidate_results = session.results.candidate(record)
            entity_snapshot = _derive_slot_entity_snapshot(
                session=session,
                driver=driver,
                control=control,
                candidate_channel_state=candidate_channel_state,
                indications=indications,
            )
            entity_publication = session.entities._prepare_state_publication(
                entity_snapshot
            )
            session._checkpoint("transaction.before_commit")
            rng_result = transaction.rng._prepare_commit()
            channel_states = dict(committed_root.channel_states)
            channel_states[name] = candidate_channel_state
            next_root = replace(
                committed_root,
                generation=committed_root.generation + 1,
                clock=candidate_clock,
                result_records=candidate_results,
                result_version=committed_root.result_version + 1,
                rng_state=rng_result.state,
                channel_states=tuple(sorted(channel_states.items())),
                entity_state=EntityStateRoot(
                    version=committed_root.entity_state.version + 1,
                    snapshot=entity_snapshot,
                    shared_state=candidate_shared_state,
                ),
                last_rng_trace=rng_result.events,
                last_slot_control=(
                    control if control is not None else committed_root.last_slot_control
                ),
                last_fapi_indications=(
                    indications
                    if control is not None
                    else committed_root.last_fapi_indications
                ),
                last_fapi_indication_bundle=(
                    indication_bundle
                    if control is not None
                    else committed_root.last_fapi_indication_bundle
                ),
                last_phy_du_command=(
                    phy_du_command
                    if control is not None
                    else committed_root.last_phy_du_command
                ),
                last_phy_du_result=(
                    phy_du_result
                    if control is not None
                    else committed_root.last_phy_du_result
                ),
                last_slot_dependency_graph=dependency_graph,
            )
            candidate = SlotCommitCandidate(
                expected_generation=committed_root.generation,
                root=next_root,
                execution=execution,
            )
            _publish_slot_commit(
                session,
                candidate,
                scheduler,
                candidate_scheduler,
                transaction,
                entity_publication,
                candidate_plan_keys,
                adapter_signature,
                prepared,
            )
            transaction.mark_committed()
            session._lifecycle = SessionLifecycle.RUNNING
            telemetry = session.device_runtime.telemetry
            telemetry.increment("simulation_session_run_count")
            telemetry.increment(f"simulation_session_run_count.{name}")
            telemetry.increment("slot_transaction_commit_count")
            if pinned_resource_key is not None:
                session.device_runtime.resources.release(pinned_resource_key)
                pinned_resource_key = None
            _retire_replaced_slot_plans(session, invalidated_keys, adapter_signature)
            return execution
        except BaseException:
            _abort_failed_slot_transaction(
                session=session,
                transaction=transaction,
                completion=completion,
                pinned_resource_key=pinned_resource_key,
                rollback_on_failure=rollback_on_failure,
            )
            raise


def _invalidate_slot_configuration_plans(
    candidate_plan_keys: dict[tuple[str, str], str],
    du_id: str,
    decision: FapiConfigurationDecision,
) -> tuple[str, ...]:
    """Stage removal of replaced configuration keys without retiring live plans."""
    return tuple(
        candidate_plan_keys.pop((du_id, config_id))
        for config_id in decision.invalidated_config_ids
        if (du_id, config_id) in candidate_plan_keys
    )


def _validate_slot_adapter_signature(
    session: SimulationSession,
    adapter_signature: object,
    control: SlotControl | None,
    candidate_plan_keys: dict[tuple[str, str], str],
    du_id: str,
) -> None:
    """Validate the adapter signature and register its scheduled configurations."""
    if not isinstance(adapter_signature, PlanSignature):
        raise TypeError("channel adapter must expose a PlanSignature")
    if control is not None:
        requested = {
            request.configuration_id for request in control.fapi.scheduling_requests
        }
        for configured in control.fapi.configurations:
            if configured.config_id in requested:
                candidate_plan_keys[(du_id, configured.config_id)] = (
                    adapter_signature.cache_key
                )
    if (
        session._sealed
        and adapter_signature.cache_key not in session._prepared_signature_keys
    ):
        raise RuntimeError(
            "sealed session has no prepared plan for signature "
            f"{adapter_signature.cache_key}"
        )


def _register_prepared_slot_plan(
    session: SimulationSession, adapter_signature: PlanSignature, prepared: object
) -> None:
    """Reject unprepared signatures before committing a sealed-session slot."""
    if (
        session._sealed
        and adapter_signature.cache_key not in session._prepared_signature_keys
    ):
        raise RuntimeError("sealed session rejected an unprepared signature")


def _publish_slot_commit(
    session: SimulationSession,
    candidate: SlotCommitCandidate,
    scheduler: SchedulerRuntime,
    candidate_scheduler: SchedulerRuntime,
    transaction: SlotTransaction,
    entity_publication: _EntityStatePublication,
    candidate_plan_keys: dict[tuple[str, str], str],
    adapter_signature: PlanSignature,
    prepared: object,
) -> None:
    """Publish validated scheduler, RNG, entity and plan ownership atomically."""
    with session._commit_lock:
        if candidate.expected_generation != session._state_root.generation:
            raise RuntimeError("slot commit generation conflict")
        scheduler._validate_candidate(candidate_scheduler)
        transaction.rng._mark_committed()
        scheduler._publish_prepared_candidate(candidate_scheduler)
        session._publish_candidate(candidate)
        session.entities._publish_prepared_state(entity_publication)
        session._fapi_plan_keys = candidate_plan_keys
        if not session._sealed:
            session._remember_prepared_plan(adapter_signature, prepared.plan)


def _retire_replaced_slot_plans(
    session: SimulationSession,
    invalidated_keys: tuple[str, ...],
    adapter_signature: PlanSignature,
) -> None:
    """Retire replaced plans after commit while preserving sealed signatures."""
    retired_keys = tuple(
        key
        for key in invalidated_keys
        if key != adapter_signature.cache_key
        and not (session._sealed and key in session._prepared_signature_keys)
    )
    session.device_runtime.plan_cache.invalidate_cache_keys(retired_keys)
    session._prepared_signature_keys.difference_update(retired_keys)
    for cache_key in retired_keys:
        session._uncached_prepared_plans.pop(cache_key, None)


def _build_slot_indication_products(
    driver: SessionChannelDriver,
    du: DuEntity,
    workflow: object,
    control: SlotControl | None,
    phy_du_command: PhyDuSlotCommand | None,
    accepted: object,
) -> tuple[PhyDuResult | None, FapiIndicationBundle | None, tuple[FapiIndication, ...]]:
    """Build the PHY-DU result, FAPI indication bundle and fallback indications."""
    phy_du_result = (
        driver.phy_result_from_control(control, phy_du_command, workflow, accepted)
        if control is not None and phy_du_command is not None
        else None
    )
    indication_bundle = (
        du.phy_du.fapi.build_indication_bundle(phy_du_result)
        if phy_du_result is not None
        else None
    )
    indications = (
        indication_bundle.indications
        if indication_bundle is not None
        else driver.indications_from_control(control, workflow, accepted)
        if control is not None
        else ()
    )
    return (phy_du_result, indication_bundle, indications)


def _register_slot_execution_signature(
    session: SimulationSession,
    execution: object,
    adapter_signature: PlanSignature,
    prepared: object,
) -> PlanSignature:
    """Validate the assembled signature and register its graph capability."""
    signature = getattr(execution, "signature", None)
    if not isinstance(signature, PlanSignature):
        raise TypeError("channel execution must expose a PlanSignature")
    if signature != adapter_signature:
        raise ValueError("assembled execution signature does not match its plan")
    session._register_signature_capability(
        signature,
        graph_supported=bool(getattr(prepared.plan, "graph_supported", False)),
    )
    return signature


def _abort_failed_slot_transaction(
    session: SimulationSession,
    transaction: SlotTransaction,
    completion: CompletionToken | None,
    pinned_resource_key: str | None,
    rollback_on_failure: bool,
) -> None:
    """Release the pin, discard completion and abort or discard the failed session."""
    if pinned_resource_key is not None:
        session.device_runtime.resources.release(pinned_resource_key)
    if completion is not None:
        completion.discard()
    transaction.abort()
    session.device_runtime.telemetry.increment("slot_transaction_abort_count")
    if not rollback_on_failure:
        session.device_runtime.telemetry.increment(
            "slot_transaction_discard_session_count"
        )
        session.close()


def _derive_slot_entity_snapshot(
    session: SimulationSession,
    driver: SessionChannelDriver,
    control: SlotControl | None,
    candidate_channel_state: object,
    indications: tuple[FapiIndication, ...],
) -> EntityRuntimeStateSnapshot:
    """Derive the committed entity snapshot on an isolated staging registry."""
    from aerial_lls.sim.topology.runtime_entities import SimulationEntities

    if control is not None:
        for grant in control.grants:
            session.entities.ue(grant.entities.ue_id)
    entity_snapshot = session.entities.snapshot_committed_state()
    if control is not None:
        staged_entities = SimulationEntities.from_topology(session.topology)
        staged_entities.publish_committed_state(entity_snapshot)
        entity_snapshot = driver.candidate_entity_state(
            candidate_channel_state, staged_entities, control, indications
        )
    return entity_snapshot


def _default_slot_spec(
    driver: object,
    metadata: object,
    workflow: object,
    payload: object | None,
    *,
    absolute_slot: int,
) -> CompositeSlotSpec:
    """Describe direct channel calls with the same composite-slot contract."""

    allocations = tuple(driver.composite_allocations(workflow))
    if allocations:
        contributions = tuple(
            ChannelContributionSpec(
                allocation_id=value.allocation_id,
                channel=value.channel,
                ue_indices=value.ue_indices,
                workflow=workflow,
                direction=driver.direction,
            )
            for value in allocations
        )
    else:
        case_ids = tuple(metadata.case_ids)
        suffix = "-".join(map(str, case_ids)) if case_ids else "direct"
        contributions = (
            ChannelContributionSpec(
                allocation_id=f"{metadata.channel}-{suffix}",
                channel=metadata.channel,
                ue_indices=tuple(metadata.ue_indices),
                workflow=workflow,
                payload=payload,
                direction=driver.direction,
            ),
        )
    return CompositeSlotSpec(
        identity=SlotIdentity(
            slot_index=absolute_slot,
            numerology=metadata.numerology,
            absolute_slot=absolute_slot,
        ),
        contributions=contributions,
    )


__all__ = ["SlotExecutor"]
