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

"""Channel-neutral transactional simulation session and topology ownership."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from threading import RLock
from typing import TYPE_CHECKING, Callable, Iterable

import torch

from aerial_lls.runtime import (
    ChannelContributionSpec,
    ChannelWorkflowDriver,
    CompositeSlotSpec,
    ContributionDependency,
    DeviceRuntime,
    EntityIds,
    ExecutionPolicy,
    ExecutionRequest,
    ExecutionSignature,
    PlanSignature,
    RngState,
    RngTraceEvent,
    RngTransaction,
    SignatureCapability,
    SlotIdentity,
    WorkflowMetadata,
)
from aerial_lls.runtime import (
    require_numerical_execution_scope as require_numerical_execution_scope,
)
from aerial_lls.runtime.numerical_policy import active_runtime_config
from aerial_lls.sim.control.dependency_graph import SlotDependencyGraph
from aerial_lls.sim.control.fapi import (
    FapiIndication,
    FapiIndicationBundle,
    PhyDuResult,
    PhyDuSlotCommand,
    SlotControl,
)
from aerial_lls.sim.drivers.contracts import (
    SessionChannelDriver,
    SessionExecutionAdapter,
    normalize_session_driver,
)
from aerial_lls.sim.drivers.uplink.pusch import (
    FadingState,
    HarqSoftBufferState,
    PersistentReceiverState,
    PuschSessionState,
    PuschWorkflowDriver,
)

from .state import SharedSlotState
from .state import SharedStateUpdate as SharedStateUpdate
from .state import advance_shared_state as advance_shared_state

if TYPE_CHECKING:
    from aerial_lls.sim.control.scheduling import ResolvedSlot, ScheduledAllocation
    from aerial_lls.sim.drivers.contracts import SessionAllocationSpec
    from aerial_lls.sim.topology import ResolvedScenario
    from aerial_lls.sim.topology.runtime_entities import EntityRuntimeStateSnapshot


@dataclass(frozen=True, slots=True)
class ServingRelation:
    ue_id: str
    cell_id: str = "cell-0"


@dataclass(frozen=True, slots=True)
class RadioLinkBinding:
    link_id: str
    ue_id: str
    cell_id: str = "cell-0"
    radio_unit_id: str = "ru-0"

    def __post_init__(self) -> None:
        if not all((self.link_id, self.ue_id, self.cell_id, self.radio_unit_id)):
            raise ValueError("radio-link binding identities must not be empty")


@dataclass(frozen=True, slots=True)
class SimulationTopology:
    """Common initial topology, intentionally small but channel-independent."""

    gnb_id: str = "gnb-0"
    du_id: str = "du-0"
    cell_id: str = "cell-0"
    radio_unit_id: str = "ru-0"
    ue_ids: tuple[str, ...] = ("ue-0",)
    serving_relations: tuple[ServingRelation, ...] = (ServingRelation("ue-0"),)
    radio_links: tuple[RadioLinkBinding, ...] = (
        RadioLinkBinding("link-ue-0-cell-0-ru-0", "ue-0"),
    )
    schema: str = "lls.simulation-topology.v1"

    def __post_init__(self) -> None:
        if not all((self.gnb_id, self.du_id, self.cell_id, self.radio_unit_id)):
            raise ValueError("simulation topology identifiers must not be empty")
        if not self.ue_ids or len(set(self.ue_ids)) != len(self.ue_ids):
            raise ValueError("simulation topology requires unique UE identities")
        expected = {ServingRelation(ue_id, self.cell_id) for ue_id in self.ue_ids}
        if set(self.serving_relations) != expected:
            raise ValueError(
                "serving relations must attach every UE to the configured cell"
            )
        expected_links = {
            (ue_id, self.cell_id, self.radio_unit_id) for ue_id in self.ue_ids
        }
        actual_links = {
            (link.ue_id, link.cell_id, link.radio_unit_id) for link in self.radio_links
        }
        if actual_links != expected_links:
            raise ValueError(
                "radio links must attach every UE to the configured RU/cell"
            )
        link_ids = [link.link_id for link in self.radio_links]
        if len(link_ids) != len(set(link_ids)):
            raise ValueError("simulation topology requires unique radio-link IDs")

    @classmethod
    def with_ues(cls, count: int) -> SimulationTopology:
        if count < 1:
            raise ValueError("a simulation session requires at least one UE")
        ue_ids = tuple(f"ue-{index}" for index in range(count))
        return cls(
            ue_ids=ue_ids,
            serving_relations=tuple(ServingRelation(ue_id) for ue_id in ue_ids),
            radio_links=tuple(
                RadioLinkBinding(f"link-{ue_id}-cell-0-ru-0", ue_id) for ue_id in ue_ids
            ),
        )

    def entities_for_ue_index(self, ue_index: int) -> EntityIds:
        if ue_index < 0 or ue_index >= len(self.ue_ids):
            raise ValueError(f"UE index {ue_index} is outside the session topology")
        ue_id = self.ue_ids[ue_index]
        link = next(value for value in self.radio_links if value.ue_id == ue_id)
        return EntityIds(
            gnb_id=self.gnb_id,
            du_id=self.du_id,
            cell_id=self.cell_id,
            radio_unit_id=self.radio_unit_id,
            ue_id=ue_id,
            radio_link_id=link.link_id,
            fronthaul_association_id=(f"fh-{self.du_id}-{self.radio_unit_id}"),
        )


# Existing users imported this name. It is now an alias, not a PUSCH-only type.
Phase1Topology = SimulationTopology


@dataclass(frozen=True, slots=True)
class SimulationClock:
    frame: int = 0
    slot: int = 0
    absolute_slot: int = 0
    slots_per_frame: int = 10

    def advance(self, slots: int) -> SimulationClock:
        if slots < 0:
            raise ValueError("simulation clock cannot move backwards")
        absolute = self.absolute_slot + slots
        return SimulationClock(
            frame=absolute // self.slots_per_frame,
            slot=absolute % self.slots_per_frame,
            absolute_slot=absolute,
            slots_per_frame=self.slots_per_frame,
        )


@dataclass(frozen=True, slots=True)
class SimulationResultRecord:
    """Stable session history without retaining workspace-backed results."""

    sequence: int
    channel: str
    workflow: str
    signature: PlanSignature
    start_absolute_slot: int
    end_absolute_slot: int
    case_ids: tuple[int, ...]
    state_version: int = 0
    rng_version: int = 0
    direction: str = "ul"
    schema: str = "lls.simulation-result-record.v2"


@dataclass(frozen=True, slots=True)
class EntityStateRoot:
    """Versioned index of state published by authoritative runtime owners."""

    version: int = 0
    snapshot: EntityRuntimeStateSnapshot | None = None
    shared_state: SharedSlotState = SharedSlotState()
    schema: str = "lls.entity-state-root.v1"


@dataclass(frozen=True, slots=True)
class SessionStateRoot:
    """The complete immutable state published by one accepted slot."""

    generation: int = 0
    clock: SimulationClock = SimulationClock()
    result_records: tuple[SimulationResultRecord, ...] = ()
    result_version: int = 0
    rng_state: RngState = RngState()
    channel_states: tuple[tuple[str, object], ...] = ()
    entity_state: EntityStateRoot = EntityStateRoot()
    last_rng_trace: tuple[RngTraceEvent, ...] = ()
    last_slot_control: SlotControl | None = None
    last_fapi_indications: tuple[FapiIndication, ...] = ()
    last_fapi_indication_bundle: FapiIndicationBundle | None = None
    last_phy_du_command: PhyDuSlotCommand | None = None
    last_phy_du_result: PhyDuResult | None = None
    last_slot_dependency_graph: SlotDependencyGraph | None = None
    schema: str = "lls.session-state-root.v1"

    def channel_state(self, channel: str) -> object:
        try:
            return dict(self.channel_states)[channel]
        except KeyError as error:
            raise KeyError(f"channel {channel!r} is not registered") from error


@dataclass(frozen=True, slots=True)
class SlotCommitCandidate:
    """Validated next state and accepted output awaiting one root swap."""

    expected_generation: int
    root: SessionStateRoot
    execution: object
    schema: str = "lls.slot-commit-candidate.v1"


class ResultAccumulator:
    """Read-only compatibility view over the session state root."""

    def __init__(self, root: Callable[[], SessionStateRoot]) -> None:
        self._root = root

    @property
    def records(self) -> tuple[SimulationResultRecord, ...]:
        return self._root().result_records

    @property
    def version(self) -> int:
        return self._root().result_version

    def candidate(
        self, record: SimulationResultRecord
    ) -> tuple[SimulationResultRecord, ...]:
        return (*self.records, record)

    def commit(self, candidate: tuple[SimulationResultRecord, ...]) -> None:
        del candidate
        raise RuntimeError("results publish only through SessionStateRoot")

    def reset(self) -> None:
        raise RuntimeError("results reset only through SimulationSession.reset")


@dataclass(frozen=True, slots=True)
class SessionStateVersions:
    clock_absolute_slot: int
    result_version: int
    rng_version: int
    channel_versions: tuple[tuple[str, int], ...]
    shared_version: int = 0

    def channel_version(self, channel: str) -> int:
        try:
            return dict(self.channel_versions)[channel]
        except KeyError as error:
            raise KeyError(f"channel {channel!r} is not registered") from error

    @property
    def pusch_version(self) -> int:
        """Compatibility projection for existing PUSCH tests and callers."""

        return self.channel_version("pusch")


class SlotTransaction:
    """Isolate one channel plan and all session state until commit."""

    def __init__(
        self,
        *,
        committed_versions: SessionStateVersions,
        rng_state: RngState,
        shared_state: SharedSlotState = SharedSlotState(),
        snapshot_plan_state: bool = True,
    ) -> None:
        if not isinstance(snapshot_plan_state, bool):
            raise TypeError("snapshot_plan_state must be a boolean")
        self.committed_versions = committed_versions
        self.rng = RngTransaction(rng_state)
        self.committed_shared_state = shared_state
        self.shared_state_candidate: SharedSlotState | None = None
        self.plan: object | None = None
        self.plan_snapshot: object | None = None
        self.snapshot_plan_state = snapshot_plan_state
        self._status = "open"

    @property
    def status(self) -> str:
        return self._status

    def bind_plan(self, plan: object) -> None:
        if self._status != "open" or self.plan is not None:
            raise RuntimeError("slot transaction plan can be bound only once")
        self.plan = plan
        if self.snapshot_plan_state:
            snapshot = getattr(plan, "snapshot_runtime_state", None)
            restore = getattr(plan, "restore_runtime_state", None)
            if not callable(snapshot) or not callable(restore):
                raise TypeError("transactional plans must support snapshot and restore")
            self.plan_snapshot = snapshot()

    def mark_committed(self) -> None:
        if self._status != "open":
            raise RuntimeError("slot transaction is not open")
        self._status = "committed"

    def stage_shared_state(self, candidate: SharedSlotState) -> None:
        if self._status != "open" or self.shared_state_candidate is not None:
            raise RuntimeError("shared slot state can be staged only once")
        if candidate.version != self.committed_shared_state.version + 1:
            raise ValueError("shared slot state candidate has an invalid version")
        self.shared_state_candidate = candidate

    def abort(self) -> None:
        if self._status == "committed":
            raise RuntimeError("a committed slot transaction cannot abort")
        if self.plan is not None and self.snapshot_plan_state:
            restore = getattr(self.plan, "restore_runtime_state")
            restore(self.plan_snapshot)
        self.rng.abort()
        self.shared_state_candidate = None
        self._status = "aborted"


PuschSlotTransaction = SlotTransaction
FailureInjector = Callable[[str], None]


class SessionLifecycle(str, Enum):
    RESOLVED = "resolved"
    PREPARING = "preparing"
    PREPARED = "prepared"
    RUNNING = "running"
    RESET = "reset"
    CLOSED = "closed"


class SimulationSession:
    """Own common topology, runtime, transactions, clock, and channel states."""

    def __init__(
        self,
        policy: ExecutionPolicy,
        *,
        topology: SimulationTopology | ResolvedScenario | None = None,
        ue_count: int = 1,
        max_plan_entries: int = 32,
        device_timing: bool = False,
        workflow_adapter_factory: Callable[..., object] | None = None,
        channel_drivers: Iterable[ChannelWorkflowDriver] = (),
        failure_injector: FailureInjector | None = None,
        rng_shadow_validation: bool = True,
    ) -> None:
        if topology is not None and ue_count != 1:
            raise ValueError("supply either a topology or ue_count, not both")
        self.policy = policy
        self.topology = topology or SimulationTopology.with_ues(ue_count)
        from aerial_lls.sim.topology.runtime_entities import SimulationEntities

        self.entities = SimulationEntities.from_topology(self.topology)
        runtime_config = active_runtime_config()
        self.device_runtime = DeviceRuntime(
            policy,
            max_plan_entries=max_plan_entries,
            max_plan_cache_bytes=(
                runtime_config.plan_cache_mib * 1024 * 1024
                if runtime_config is not None
                else None
            ),
            device_timing=device_timing,
        )
        self._state_root = SessionStateRoot(
            entity_state=EntityStateRoot(
                snapshot=self.entities.snapshot_committed_state()
            )
        )
        self._commit_lock = RLock()
        self.results = ResultAccumulator(lambda: self._state_root)
        self._failure_injector = failure_injector
        self.entities.set_component_operation_hook(self._checkpoint)
        self._rng_shadow_validation = bool(rng_shadow_validation)
        self._drivers: dict[str, SessionChannelDriver] = {}
        self._closed = False
        self._lifecycle = SessionLifecycle.RESOLVED
        self._prepared_signature_keys: set[str] = set()
        self._uncached_prepared_plans: dict[str, object] = {}
        self._fapi_plan_keys: dict[tuple[str, str], str] = {}
        self._sealed = False
        from .executor import SlotExecutor

        self._slot_executor = SlotExecutor(self)
        pusch_driver = (
            PuschWorkflowDriver()
            if workflow_adapter_factory is None
            else PuschWorkflowDriver(workflow_adapter_factory)  # type: ignore[arg-type]
        )
        self.register_channel_driver(pusch_driver)
        for driver in channel_drivers:
            self.register_channel_driver(driver)

    def _entities_for_ue_index(
        self, ue_index: int, *, direction: str = "ul"
    ) -> EntityIds:
        from aerial_lls.sim.topology import ResolvedScenario

        if isinstance(self.topology, ResolvedScenario):
            resolved_direction = "dl" if direction == "dl" else "ul"
            return self.topology.entities_for_ue_index(
                ue_index, direction=resolved_direction
            )
        return self.topology.entities_for_ue_index(ue_index)

    def _require_execution_capability(
        self, channel: str, entities: tuple[EntityIds, ...]
    ) -> None:
        from aerial_lls.sim.topology import ResolvedScenario

        if isinstance(self.topology, ResolvedScenario):
            self.topology.require_route_execution_capability(entities, channel=channel)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def lifecycle(self) -> SessionLifecycle:
        return self._lifecycle

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def state_root(self) -> SessionStateRoot:
        return self._state_root

    @property
    def clock(self) -> SimulationClock:
        return self._state_root.clock

    @property
    def rng_state(self) -> RngState:
        return self._state_root.rng_state

    @property
    def shared_state(self) -> SharedSlotState:
        return self._state_root.entity_state.shared_state

    @property
    def last_rng_trace(self) -> tuple[RngTraceEvent, ...]:
        return self._state_root.last_rng_trace

    @property
    def last_slot_control(self) -> SlotControl | None:
        return self._state_root.last_slot_control

    @property
    def last_fapi_indications(self) -> tuple[FapiIndication, ...]:
        return self._state_root.last_fapi_indications

    @property
    def last_fapi_indication_bundle(self) -> FapiIndicationBundle | None:
        return self._state_root.last_fapi_indication_bundle

    @property
    def last_phy_du_command(self) -> PhyDuSlotCommand | None:
        return self._state_root.last_phy_du_command

    @property
    def last_phy_du_result(self) -> PhyDuResult | None:
        return self._state_root.last_phy_du_result

    @property
    def last_slot_dependency_graph(self) -> SlotDependencyGraph | None:
        return self._state_root.last_slot_dependency_graph

    @property
    def registered_channels(self) -> tuple[str, ...]:
        return tuple(self._drivers)

    @property
    def pusch_state(self) -> PuschSessionState:
        state = self.channel_state("pusch")
        if not isinstance(state, PuschSessionState):
            raise TypeError("registered PUSCH driver returned an invalid state")
        return state

    def channel_state(self, channel: str) -> object:
        return self._state_root.channel_state(channel)

    def register_channel_driver(self, driver: ChannelWorkflowDriver) -> None:
        if self._closed:
            raise RuntimeError("the simulation session is closed")
        if self._lifecycle not in (
            SessionLifecycle.RESOLVED,
            SessionLifecycle.RESET,
        ):
            raise RuntimeError("channel drivers cannot change after preparation")
        normalized = normalize_session_driver(driver)
        name = str(normalized.channel).lower()
        if not name:
            raise ValueError("channel driver name must not be empty")
        if name in self._drivers:
            raise ValueError(f"channel driver {name!r} is already registered")
        state = normalized.initial_state()
        normalized.state_version(state)
        self._drivers[name] = normalized
        states = dict(self._state_root.channel_states)
        states[name] = state
        self._state_root = replace(
            self._state_root,
            channel_states=tuple(sorted(states.items())),
        )

    def prepare_channel(
        self,
        channel: str,
        workflow: object,
        payload: object | None = None,
        *,
        preflight: bool = True,
    ) -> PlanSignature:
        """Resolve and prepare one finite workload without committing a slot.

        ``preflight`` performs a reversible numerical pass to discover every
        request-dependent resource before a later sealed/repeated phase.  A
        one-shot eager caller may defer that work to its sole committed run so
        the numerical workload is not executed twice.
        """

        if self._closed:
            raise RuntimeError("the simulation session is closed")
        if self._sealed:
            raise RuntimeError("the simulation session is sealed")
        name = str(channel).lower()
        try:
            driver = self._drivers[name]
        except KeyError as error:
            raise KeyError(f"channel {name!r} is not registered") from error
        self._lifecycle = SessionLifecycle.PREPARING
        try:
            metadata = driver.metadata(workflow)
            direction = driver.direction
            entity_resolver = lambda index: self._entities_for_ue_index(
                index, direction=direction
            )
            entities = tuple(entity_resolver(index) for index in metadata.ue_indices)
            self._require_execution_capability(name, entities)
            adapter = SessionExecutionAdapter(
                driver.create_adapter(
                    self.device_runtime, workflow, stage_hook=self._checkpoint
                )
            )
            # Preparation is intentionally scheduler-free.  Creating FAPI
            # control here would mutate MAC configuration state before a slot
            # transaction exists.  The channel-owned request contains only
            # immutable configuration/payload inputs needed to reserve a plan.
            numerical_request = driver.create_request(
                workflow, payload, entity_resolver
            )
            request = ExecutionRequest(
                channel=name,
                slot=self._default_slot_spec(
                    driver=driver, metadata=metadata, workflow=workflow, payload=payload
                ),
                workflow=workflow,
                payload=payload,
                committed_state=self._state_root,
                state_generation=self._state_root.generation,
                numerical_request=numerical_request,
            )
            prepared = adapter.prepare(request)
            signature = adapter.signature
            if not isinstance(signature, PlanSignature):
                raise TypeError("channel adapter must expose a PlanSignature")
            driver.configure_dynamic_component_bindings(
                prepared, entities, self.entities.bind_components
            )
            self.entities.bind_components(driver.component_bindings(prepared, entities))
            if preflight:
                if not adapter.preflight(prepared):
                    self.device_runtime.telemetry.increment(
                        "compatibility_plan_without_preflight_count"
                    )
            else:
                self.device_runtime.telemetry.increment(
                    "simulation_session_deferred_preflight_count"
                )
            self._remember_prepared_plan(signature, prepared.plan)
            self._register_signature_capability(
                signature,
                graph_supported=bool(getattr(prepared.plan, "graph_supported", False)),
            )
            self._lifecycle = SessionLifecycle.PREPARED
            self.device_runtime.telemetry.increment("simulation_session_prepare_count")
            return signature
        except BaseException:
            self._lifecycle = SessionLifecycle.RESOLVED
            raise

    def prepare_slot(
        self, slot: object, *, preflight: bool = True
    ) -> tuple[PlanSignature, ...]:
        """Prepare every finite signature required by one resolved slot.

        Mixed ULMIX is one composite numerical plan, so it is prepared once
        rather than as several independently executable channel allocations.
        Other slots delegate to the registered channel preparation boundary.
        One-shot callers set ``preflight=False`` so preparation reserves
        resources without executing the numerical slot speculatively.
        """

        from aerial_lls.sim.control.scheduling import ResolvedSlot

        if not isinstance(slot, ResolvedSlot):
            raise TypeError("prepare_slot requires a ResolvedSlot")
        if self._closed:
            raise RuntimeError("the simulation session is closed")
        if self._sealed:
            raise RuntimeError("the simulation session is sealed")
        if not slot.allocations:
            return ()
        shared = slot.allocations[0].workflow
        shared_channel = getattr(shared, "composite_channel", None)
        if shared_channel is not None and all(
            allocation.workflow is shared for allocation in slot.allocations
        ):
            name = str(shared_channel).lower()
            if name not in self._drivers:
                from aerial_lls.sim.drivers.registry import create_composite_driver

                self.register_channel_driver(create_composite_driver(name))
            return (self.prepare_channel(name, shared, preflight=preflight),)
        return tuple(
            self.prepare_channel(
                allocation.channel,
                allocation.workflow,
                allocation.payload,
                preflight=preflight,
            )
            for allocation in slot.allocations
        )

    def _remember_prepared_plan(self, signature: PlanSignature, plan: object) -> None:
        self._prepared_signature_keys.add(signature.cache_key)
        if self.device_runtime.plan_cache._resident_plan(
            signature.cache_key
        ) is plan or isinstance(getattr(plan, "_runtime_resource_key", None), str):
            self._uncached_prepared_plans.pop(signature.cache_key, None)
        else:
            # Injected compatibility adapters can own plans outside PlanCache.
            self._uncached_prepared_plans[signature.cache_key] = plan

    def seal(self) -> None:
        """Forbid lazy plan signatures after the prepared set is accepted."""

        if self._closed:
            raise RuntimeError("the simulation session is closed")
        with self.device_runtime.resources._preserve_for_seal():
            plans = []
            for key in sorted(self._prepared_signature_keys):
                plan = self.device_runtime.plan_cache._resident_plan(key)
                if plan is None:
                    plan = self._uncached_prepared_plans.get(key)
                plans.append((key, plan))
            missing = tuple(key for key, plan in plans if plan is None)
            if missing:
                raise ValueError(
                    "cannot seal: required prepared signatures were evicted or are missing; "
                    "increase cache capacity or reset and prepare a smaller workload: "
                    + ", ".join(missing)
                )
            for _, plan in plans:
                seal = getattr(plan, "seal", None)
                if not callable(seal):
                    self.device_runtime.telemetry.increment(
                        "compatibility_plan_without_seal_count"
                    )
                    continue
                seal()
            self.device_runtime.resources.seal()
        self._sealed = True
        self._lifecycle = SessionLifecycle.PREPARED
        self.device_runtime.telemetry.increment("simulation_session_seal_count")

    @property
    def state_versions(self) -> SessionStateVersions:
        versions = tuple(
            (name, self._drivers[name].state_version(self.channel_state(name)))
            for name in sorted(self._drivers)
        )
        return SessionStateVersions(
            clock_absolute_slot=self.clock.absolute_slot,
            result_version=self.results.version,
            rng_version=self.rng_state.version,
            channel_versions=versions,
            shared_version=self.shared_state.version,
        )

    def _checkpoint(self, name: str) -> None:
        self.device_runtime.telemetry.increment(f"checkpoint.{name}")
        if self._failure_injector is not None:
            self._failure_injector(name)

    def _register_signature_capability(
        self, signature: PlanSignature, *, graph_supported: bool
    ) -> None:
        execution = ExecutionSignature.create(
            signature,
            device=self.device_runtime.context.device,
        )
        self.device_runtime.capabilities.register(
            SignatureCapability(
                signature=execution,
                executor="graph" if graph_supported else "eager",
                graph_supported=graph_supported,
                stream_policy="plan-owned",
                evidence=(
                    "tests/integration/sim/test_phase3_runtime.py",
                    "tests/integration/runtime/test_runtime_contracts.py",
                ),
                level="graph_slot" if graph_supported else "eager_only",
                graph_rejection_reason=None
                if graph_supported
                else (
                    "No architecture-wide graph equivalence evidence is accepted "
                    "for this workload signature"
                ),
            )
        )

    def _publish_candidate(self, candidate: SlotCommitCandidate) -> None:
        """Perform the sole non-throwing publication mutation for one slot."""

        with self._commit_lock:
            if candidate.expected_generation != self._state_root.generation:
                raise RuntimeError("slot commit generation conflict")
            self._state_root = candidate.root

    def _candidate_clock(self, metadata: WorkflowMetadata) -> SimulationClock:
        slots_per_frame = 10 * 2**metadata.numerology
        base = self.clock
        if base.absolute_slot == 0:
            base = SimulationClock(slots_per_frame=slots_per_frame)
        elif base.slots_per_frame != slots_per_frame:
            raise ValueError("a running session cannot change carrier numerology")
        for ue_index in metadata.ue_indices:
            if ue_index < 0 or ue_index >= len(self.topology.ue_ids):
                raise ValueError(f"UE index {ue_index} is outside the session topology")
        return base.advance(metadata.logical_slot_count)

    def run_channel(
        self,
        channel: str,
        workflow: object,
        payload: object | None = None,
        *,
        slot_spec: CompositeSlotSpec | None = None,
        rollback_on_failure: bool = True,
    ) -> object:
        """Execute one workload through the common :class:`SlotExecutor`.

        A caller may disable rollback only when any failure discards this
        complete session. That mode avoids cloning large mutable plans on a
        one-shot hot path; the executor closes the session before propagating
        an error so partially mutated state can never be reused.
        """

        return self._slot_executor.execute(
            channel,
            workflow,
            payload,
            slot_spec=slot_spec,
            rollback_on_failure=rollback_on_failure,
        )

    def _default_slot_spec(
        self,
        driver: SessionChannelDriver,
        metadata: WorkflowMetadata,
        workflow: object,
        payload: object | None,
    ) -> CompositeSlotSpec:
        from .executor import _default_slot_spec

        return _default_slot_spec(
            driver=driver,
            metadata=metadata,
            workflow=workflow,
            payload=payload,
            absolute_slot=self.clock.absolute_slot,
        )

    def _resolved_slot_spec(self, slot: object) -> CompositeSlotSpec:
        """Project a scheduled slot into the channel-neutral Block-2 shape."""

        from aerial_lls.sim.control.scheduling import ResolvedSlot

        if not isinstance(slot, ResolvedSlot):
            raise TypeError("slot specification requires a ResolvedSlot")
        contributions = []
        for allocation in slot.allocations:
            shared_channel = getattr(allocation.workflow, "composite_channel", None)
            driver_name = (
                str(shared_channel).lower()
                if shared_channel is not None
                else allocation.channel
            )
            driver = self._drivers.get(driver_name)
            direction = driver.direction if driver is not None else "mixed"
            ue_ids = allocation.related_ue_ids or (allocation.ue_id,)
            ue_indices = tuple(self.topology.ue_ids.index(value) for value in ue_ids)
            contributions.append(
                ChannelContributionSpec(
                    allocation_id=str(allocation.allocation_id),
                    channel=allocation.channel,
                    ue_indices=ue_indices,
                    workflow=allocation.workflow,
                    payload=allocation.payload,
                    direction=direction,
                )
            )
        dependencies = tuple(
            ContributionDependency(edge.producer_id, edge.consumer_id, edge.kind)
            for edge in slot.dependencies
            if not edge.external_producer
        )
        return CompositeSlotSpec(
            SlotIdentity(
                slot_index=slot.slot_index,
                numerology=slot.numerology,
                absolute_slot=self.clock.absolute_slot,
            ),
            tuple(contributions),
            dependencies,
        )

    def run_pusch(
        self, workflow: object, payload: torch.Tensor | None = None
    ) -> object:
        """Compatibility wrapper over the common channel execution path."""

        return self.run_channel("pusch", workflow, payload)

    def run_bfw(self, workflow: object, estimates: object | None = None) -> object:
        """Run BFW, preferring committed SRS estimates when available."""

        selected = estimates
        if selected is None and self.shared_state.channel_estimates:
            from aerial_lls.sim.drivers.derived import estimate_input_from_shared_state

            selected = estimate_input_from_shared_state(workflow, self.shared_state)
        return self.run_channel("bfw", workflow, selected)

    def run_slot(self, slot: object) -> object:
        """Execute one resolved UL or DL slot through registered drivers."""

        from aerial_lls.sim.control.scheduling import ResolvedSlot
        from aerial_lls.sim.result import UlAllocationResult, UlSlotResult

        if not isinstance(slot, ResolvedSlot):
            raise TypeError("run_slot requires a ResolvedSlot")
        if slot.allocations:
            shared_workflow = slot.allocations[0].workflow
            composite_channel = getattr(shared_workflow, "composite_channel", None)
            if composite_channel is not None and all(
                allocation.workflow is shared_workflow
                for allocation in slot.allocations[1:]
            ):
                return self._run_composite_slot(slot, str(composite_channel))
        if len(slot.allocations) != 1:
            raise NotImplementedError(
                "mixed UL/DL multi-allocation execution requires one "
                "registered composite workflow"
            )
        allocation = slot.allocations[0]
        if allocation.footprint.slot_offset != 0:
            raise ValueError("single-slot execution requires slot_offset=0")
        try:
            ue_index = self.topology.ue_ids.index(allocation.ue_id)
        except ValueError as error:
            raise ValueError(
                f"allocation refers to unknown UE {allocation.ue_id!r}"
            ) from error
        try:
            driver = self._drivers[allocation.channel]
        except KeyError as error:
            raise KeyError(
                f"channel {allocation.channel!r} is not registered"
            ) from error
        direction = driver.direction
        entities = self._entities_for_ue_index(ue_index, direction=direction)
        resolved_identity = (
            entities.cell_id,
            entities.radio_unit_id,
            entities.radio_link_id,
        )
        allocation_identity = (
            allocation.cell_id,
            allocation.radio_unit_id,
            allocation.radio_link_id,
        )
        if allocation_identity != resolved_identity:
            raise ValueError(
                "resolved allocation cell/RU/link identity does not match "
                "the simulation topology"
            )
        metadata = driver.metadata(allocation.workflow)
        if metadata.numerology != slot.numerology:
            raise ValueError(
                "resolved slot numerology does not match the channel workflow"
            )
        start = self.clock.absolute_slot
        execution = self.run_channel(
            allocation.channel,
            allocation.workflow,
            allocation.payload,
            slot_spec=self._resolved_slot_spec(slot),
        )
        stage_entities = tuple(
            self._entities_for_ue_index(index, direction=direction)
            for index in metadata.ue_indices
        )
        from aerial_lls.sim.slots.stages import ChannelStageContext

        radio_unit_ids = {value.radio_unit_id for value in stage_entities}
        if len(radio_unit_ids) != 1:
            raise ValueError("one allocation stage projection requires one radio unit")
        stage_context = ChannelStageContext(
            allocation_id=str(allocation.allocation_id),
            channel=allocation.channel,
            ue_ids=tuple(value.ue_id for value in stage_entities),
            radio_link_ids=tuple(value.radio_link_id for value in stage_entities),
            radio_unit_id=next(iter(radio_unit_ids)),
            ue_indices=metadata.ue_indices,
        )
        stages = driver.project_stages(stage_context, execution)
        return UlSlotResult(
            slot_index=slot.slot_index,
            start_absolute_slot=start,
            end_absolute_slot=self.clock.absolute_slot,
            allocations=(
                UlAllocationResult(
                    allocation_id=str(allocation.allocation_id),
                    channel=allocation.channel,
                    ue_id=allocation.ue_id,
                    radio_link_id=allocation.radio_link_id,
                    accepted=execution,
                    direction=direction,
                    stages=stages,
                ),
            ),
        )

    def run_ul_slot(self, slot: object) -> object:
        """Execute one resolved uplink slot through :meth:`run_slot`."""

        from aerial_lls.sim.control.scheduling import ResolvedSlot

        if not isinstance(slot, ResolvedSlot):
            raise TypeError("run_ul_slot requires a ResolvedSlot")
        channels = {value.channel for value in slot.allocations}
        if any(
            driver is not None and driver.direction != "ul"
            for channel in channels
            if (driver := self._drivers.get(channel)) is not None
        ):
            raise ValueError("run_ul_slot accepts only UL channel drivers")
        return self.run_slot(slot)

    def run_dl_slot(self, slot: object) -> object:
        """Execute one resolved downlink slot through :meth:`run_slot`."""

        from aerial_lls.sim.control.scheduling import ResolvedSlot

        if not isinstance(slot, ResolvedSlot):
            raise TypeError("run_dl_slot requires a ResolvedSlot")
        workflows = tuple(value.workflow for value in slot.allocations)
        shared_composite = (
            str(getattr(workflows[0], "composite_channel")).lower()
            if workflows
            and getattr(workflows[0], "composite_channel", None) is not None
            and all(value is workflows[0] for value in workflows[1:])
            else None
        )
        channels = (
            {shared_composite}
            if shared_composite is not None
            else {value.channel for value in slot.allocations}
        )
        if any(
            channel in self._drivers and self._drivers[channel].direction != "dl"
            for channel in channels
        ):
            raise ValueError("run_dl_slot accepts only DL channel drivers")
        return self.run_slot(slot)

    @staticmethod
    def _match_composite_slot_allocation_inventory(
        driver: SessionChannelDriver,
        workflow: object,
        resolved_slot: ResolvedSlot,
        channel_name: str,
    ) -> tuple[dict[str, SessionAllocationSpec], dict[str, ScheduledAllocation]]:
        """Match authored composite allocation IDs to the driver inventory."""
        specifications = driver.composite_allocations(workflow)
        expected_allocations = {
            allocation.allocation_id: allocation for allocation in specifications
        }
        resolved_allocations = {
            str(allocation.allocation_id): allocation
            for allocation in resolved_slot.allocations
        }
        if not expected_allocations or set(resolved_allocations) != set(
            expected_allocations
        ):
            raise ValueError(
                f"resolved {channel_name.upper()} allocation inventory does not match"
            )
        return expected_allocations, resolved_allocations

    def _validate_composite_slot_allocations(
        self,
        expected_allocations: dict[str, SessionAllocationSpec],
        resolved_allocations: dict[str, ScheduledAllocation],
        driver: SessionChannelDriver,
        channel_name: str,
    ) -> None:
        """Validate each composite allocation against its driver and topology."""
        for allocation_id, expected_allocation in expected_allocations.items():
            allocation = resolved_allocations[allocation_id]
            if allocation.channel != expected_allocation.channel:
                raise ValueError(
                    f"resolved {channel_name.upper()} allocation channel does not match"
                )
            related_entities = tuple(
                self._entities_for_ue_index(index, direction=driver.direction)
                for index in expected_allocation.ue_indices
            )
            if allocation.related_ue_ids and allocation.related_ue_ids != tuple(
                value.ue_id for value in related_entities
            ):
                raise ValueError(
                    f"resolved {channel_name.upper()} UE inventory does not match topology"
                )
            primary_entity = related_entities[0]
            if (
                allocation.ue_id,
                allocation.cell_id,
                allocation.radio_unit_id,
                allocation.radio_link_id,
            ) != (
                primary_entity.ue_id,
                primary_entity.cell_id,
                primary_entity.radio_unit_id,
                primary_entity.radio_link_id,
            ):
                raise ValueError(
                    f"resolved {channel_name.upper()} allocation identity does not match"
                )
            if allocation.payload is not None:
                raise ValueError(
                    f"typed {channel_name.upper()} owns its resolved payloads"
                )
            if allocation.footprint.slot_offset != 0:
                raise ValueError(
                    f"single-slot {channel_name.upper()} requires slot_offset=0"
                )

    def _run_composite_slot(self, slot: object, channel: str) -> object:
        """Validate/project a composite slot around the common executor."""

        from aerial_lls.sim.control.scheduling import ResolvedSlot
        from aerial_lls.sim.drivers.registry import create_composite_driver
        from aerial_lls.sim.result import UlAllocationResult, UlSlotResult
        from aerial_lls.sim.slots.stages import ChannelStageContext

        if not isinstance(slot, ResolvedSlot):
            raise TypeError("composite execution requires a ResolvedSlot")
        if not slot.allocations:
            raise ValueError("composite execution requires allocations")
        workflow = slot.allocations[0].workflow
        if any(
            allocation.workflow is not workflow for allocation in slot.allocations[1:]
        ):
            raise ValueError("composite allocations must share one workflow object")
        name = str(channel).lower()
        registered_for_slot = name not in self._drivers
        driver = (
            create_composite_driver(name)
            if registered_for_slot
            else self._drivers[name]
        )
        metadata = driver.metadata(workflow)
        if metadata.channel != name:
            raise ValueError(
                "composite workflow does not match its driver registration"
            )
        if slot.numerology != metadata.numerology:
            raise ValueError(
                "resolved slot numerology does not match composite workflow"
            )
        expected_slot = driver.composite_slot_index(workflow)
        if expected_slot is not None and slot.slot_index != expected_slot:
            raise ValueError("resolved slot index does not match composite workflow")
        expected, actual = self._match_composite_slot_allocation_inventory(
            driver=driver, workflow=workflow, resolved_slot=slot, channel_name=name
        )
        self._validate_composite_slot_allocations(
            expected_allocations=expected,
            resolved_allocations=actual,
            driver=driver,
            channel_name=name,
        )

        registration_root = self._state_root
        if registered_for_slot:
            self.register_channel_driver(driver)
        start = self.clock.absolute_slot
        try:
            execution = self.run_channel(
                name, workflow, slot_spec=self._resolved_slot_spec(slot)
            )
        except BaseException:
            if registered_for_slot:
                self._drivers.pop(name)
                self._state_root = registration_root
            raise
        visible_allocations = (
            slot.allocations[:1]
            if driver.project_composite_atomically(workflow)
            else slot.allocations
        )
        accepted = driver.allocation_accepted(execution)
        results = []
        for allocation in visible_allocations:
            allocation_id = str(allocation.allocation_id)
            spec = expected[allocation_id]
            entities = tuple(
                self._entities_for_ue_index(index, direction=driver.direction)
                for index in spec.ue_indices
            )
            context = ChannelStageContext(
                allocation_id=allocation_id,
                channel=allocation.channel,
                ue_ids=tuple(value.ue_id for value in entities),
                radio_link_ids=tuple(value.radio_link_id for value in entities),
                radio_unit_id=entities[0].radio_unit_id,
                ue_indices=spec.ue_indices,
            )
            results.append(
                UlAllocationResult(
                    allocation_id=allocation_id,
                    channel=(
                        name
                        if driver.project_composite_atomically(workflow)
                        else allocation.channel
                    ),
                    ue_id=allocation.ue_id,
                    radio_link_id=allocation.radio_link_id,
                    accepted=accepted,
                    direction=driver.direction,
                    stages=driver.project_stages(context, execution),
                )
            )
        return UlSlotResult(
            slot_index=slot.slot_index,
            start_absolute_slot=start,
            end_absolute_slot=self.clock.absolute_slot,
            allocations=tuple(results),
        )

    def reset(self, *, clear_plans: bool = False) -> None:
        if self._closed:
            raise RuntimeError("the simulation session is closed")
        channel_states = {
            name: driver.reset_state(self.channel_state(name))
            for name, driver in self._drivers.items()
        }
        for du in self.entities.dus:
            du.mac.reset()
        for ue in self.entities.ues:
            ue.mac.reset()
        self.entities.clear_component_state()
        self._state_root = SessionStateRoot(
            generation=self._state_root.generation + 1,
            clock=SimulationClock(slots_per_frame=self.clock.slots_per_frame),
            result_version=self._state_root.result_version + 1,
            rng_state=RngState(version=self.rng_state.version + 1),
            channel_states=tuple(sorted(channel_states.items())),
            entity_state=EntityStateRoot(
                version=self._state_root.entity_state.version + 1,
                snapshot=self.entities.snapshot_committed_state(),
                shared_state=SharedSlotState(version=self.shared_state.version + 1),
            ),
        )
        if clear_plans:
            self.device_runtime.plan_cache.reset()
            self.entities.clear_component_bindings()
            self._prepared_signature_keys.clear()
            self._uncached_prepared_plans.clear()
            self.device_runtime.resources.unseal()
            self._sealed = False
        self._lifecycle = (
            SessionLifecycle.PREPARED if self._sealed else SessionLifecycle.RESET
        )
        self.device_runtime.telemetry.increment("simulation_session_reset_count")

    def close(self) -> None:
        if self._closed:
            return
        self.device_runtime.close()
        self._uncached_prepared_plans.clear()
        self.entities.clear_component_bindings()
        self.entities.set_component_operation_hook(None)
        self._closed = True
        self._lifecycle = SessionLifecycle.CLOSED

    def __enter__(self) -> SimulationSession:
        if self._closed:
            raise RuntimeError("the simulation session is closed")
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = [
    "FadingState",
    "FailureInjector",
    "HarqSoftBufferState",
    "EntityStateRoot",
    "PersistentReceiverState",
    "Phase1Topology",
    "PuschSessionState",
    "PuschSlotTransaction",
    "ResultAccumulator",
    "RadioLinkBinding",
    "ServingRelation",
    "SessionStateVersions",
    "SessionLifecycle",
    "SessionStateRoot",
    "SimulationClock",
    "SimulationResultRecord",
    "SimulationSession",
    "SimulationTopology",
    "SlotTransaction",
    "SlotCommitCandidate",
]
