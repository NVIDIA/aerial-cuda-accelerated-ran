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

"""Channel-neutral execution contracts shared by Blocks 1 and 2.

The objects in this module describe execution intent.  They deliberately do
not import scheduling, FAPI, simulation-session, channel, or observation
implementations.  Concrete adapters may carry richer typed values, while the
common executor can still reason about identity and dependencies without
probing channel configuration objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, Protocol, TypeVar, runtime_checkable

import torch

from .device_runtime import DeviceRuntime
from .plan import PreparedPlan
from .signature import PlanSignature
from .stages import StageHook

WorkflowT = TypeVar("WorkflowT")
PayloadT = TypeVar("PayloadT")
StateT = TypeVar("StateT")
ControlT = TypeVar("ControlT")
CommandT = TypeVar("CommandT")
NumericalRequestT = TypeVar("NumericalRequestT")
PreparedT = TypeVar("PreparedT", bound="PreparedChannelExecution")
AcceptedT = TypeVar("AcceptedT")
ExecutionT = TypeVar("ExecutionT")


@dataclass(frozen=True, slots=True)
class EntityIds:
    """Stable logical identities shared by every physical channel."""

    gnb_id: str = "gnb-0"
    du_id: str = "du-0"
    cell_id: str = "cell-0"
    radio_unit_id: str = "ru-0"
    ue_id: str = "ue-0"
    radio_link_id: str = "link-ue-0-cell-0-ru-0"
    fronthaul_association_id: str = "fh-du-0-ru-0"


@dataclass(frozen=True, slots=True)
class SlotIdentity:
    """Stable logical identity of one transaction-owned slot."""

    slot_index: int
    numerology: int
    absolute_slot: int | None = None

    def __post_init__(self) -> None:
        if self.slot_index < 0:
            raise ValueError("slot index must be non-negative")
        if self.numerology < 0:
            raise ValueError("slot numerology must be non-negative")
        if self.absolute_slot is not None and self.absolute_slot < 0:
            raise ValueError("absolute slot must be non-negative")


@dataclass(frozen=True, slots=True)
class ChannelContributionSpec(Generic[WorkflowT, PayloadT]):
    """One allocation contributed to a composite logical slot."""

    allocation_id: str
    channel: str
    ue_indices: tuple[int, ...]
    workflow: WorkflowT
    payload: PayloadT | None = None
    direction: str = "ul"

    def __post_init__(self) -> None:
        if not self.allocation_id or not self.channel:
            raise ValueError("contribution identity and channel must not be empty")
        if not self.ue_indices or any(index < 0 for index in self.ue_indices):
            raise ValueError(
                "contribution UE indices must be non-empty and non-negative"
            )
        if len(set(self.ue_indices)) != len(self.ue_indices):
            raise ValueError("contribution UE indices must be unique")
        if self.direction not in {"ul", "dl", "control", "mixed"}:
            raise ValueError(f"unsupported contribution direction {self.direction!r}")


@dataclass(frozen=True, slots=True)
class ContributionDependency:
    """A typed ordering/data dependency between two contributions."""

    producer_id: str
    consumer_id: str
    product: str

    def __post_init__(self) -> None:
        if not self.producer_id or not self.consumer_id or not self.product:
            raise ValueError("dependency fields must not be empty")
        if self.producer_id == self.consumer_id:
            raise ValueError("a contribution cannot depend on itself")


@dataclass(frozen=True, slots=True)
class CompositeSlotSpec(Generic[WorkflowT, PayloadT]):
    """Complete immutable Block-2 description of one logical slot."""

    identity: SlotIdentity
    contributions: tuple[ChannelContributionSpec[WorkflowT, PayloadT], ...]
    dependencies: tuple[ContributionDependency, ...] = ()

    def __post_init__(self) -> None:
        identities = tuple(value.allocation_id for value in self.contributions)
        if not identities:
            raise ValueError("a composite slot requires at least one contribution")
        if len(identities) != len(set(identities)):
            raise ValueError("composite contribution identities must be unique")
        known = set(identities)
        for dependency in self.dependencies:
            if dependency.producer_id not in known:
                raise ValueError(
                    f"unknown dependency producer {dependency.producer_id!r}"
                )
            if dependency.consumer_id not in known:
                raise ValueError(
                    f"unknown dependency consumer {dependency.consumer_id!r}"
                )
        self.topological_order()

    def topological_order(self) -> tuple[str, ...]:
        """Return a stable contribution order and reject dependency cycles."""

        identities = tuple(value.allocation_id for value in self.contributions)
        incoming = {identity: 0 for identity in identities}
        outgoing = {identity: [] for identity in identities}
        for dependency in self.dependencies:
            incoming[dependency.consumer_id] += 1
            outgoing[dependency.producer_id].append(dependency.consumer_id)
        ready = [identity for identity in identities if incoming[identity] == 0]
        ordered: list[str] = []
        while ready:
            selected = ready.pop(0)
            ordered.append(selected)
            for consumer in outgoing[selected]:
                incoming[consumer] -= 1
                if incoming[consumer] == 0:
                    ready.append(consumer)
        if len(ordered) != len(identities):
            raise ValueError("composite contribution dependencies contain a cycle")
        return tuple(ordered)


@dataclass(frozen=True, slots=True)
class ExecutionRequest(
    Generic[
        WorkflowT,
        PayloadT,
        StateT,
        ControlT,
        CommandT,
        NumericalRequestT,
    ]
):
    """Internal Block-2 request derived from a resolved run and state root."""

    channel: str
    slot: CompositeSlotSpec[WorkflowT, PayloadT]
    workflow: WorkflowT
    payload: PayloadT | None
    committed_state: StateT
    state_generation: int
    control: ControlT | None = None
    command: CommandT | None = None
    numerical_request: NumericalRequestT | None = None

    def __post_init__(self) -> None:
        if not self.channel:
            raise ValueError("execution request channel must not be empty")
        if self.slot.identity.numerology < 0:
            raise ValueError("execution request slot has an invalid numerology")
        if self.state_generation < 0:
            raise ValueError("execution request generation must be non-negative")


@dataclass(frozen=True, slots=True)
class WorkflowMetadata:
    """Scheduling facts a session needs without inspecting channel config."""

    channel: str
    kind: str
    logical_slot_count: int
    numerology: int
    ue_indices: tuple[int, ...]
    case_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.channel or not self.kind:
            raise ValueError("workflow channel and kind must not be empty")
        if self.logical_slot_count < 1:
            raise ValueError("workflow logical slot count must be positive")
        if self.numerology < 0:
            raise ValueError("workflow numerology must be non-negative")
        if any(index < 0 for index in self.ue_indices):
            raise ValueError("workflow UE indices must be non-negative")


@runtime_checkable
class PreparedChannelExecution(Protocol):
    """Minimum prepared object required by the transactional session."""

    signature: PlanSignature
    plan: PreparedPlan[Any, Any]


@runtime_checkable
class ChannelWorkflowAdapter(Protocol[PreparedT, AcceptedT, ExecutionT]):
    """Prepare/apply/assemble numerical facade used by every channel."""

    signature: PlanSignature

    def prepare(self, request: object | None = None) -> PreparedT: ...

    def apply(self, prepared: PreparedT) -> AcceptedT: ...

    def assemble(self, prepared: PreparedT, accepted: AcceptedT) -> ExecutionT: ...


EntityResolver = Callable[[int], EntityIds]


@runtime_checkable
class ChannelWorkflowDriver(Protocol):
    """Channel plug-in boundary owned by :class:`SimulationSession`.

    A driver contains channel-specific configuration and state projection. The
    session owns topology, device runtime, clock, RNG transaction, commit, and
    result history exactly once for all channels.
    """

    channel: str
    direction: str
    audited_rng: bool
    publishes_shared_state: bool

    def initial_state(self) -> object: ...

    def reset_state(self, committed: object) -> object: ...

    def state_version(self, state: object) -> int: ...

    def metadata(self, workflow: object) -> WorkflowMetadata: ...

    def create_adapter(
        self,
        runtime: DeviceRuntime,
        workflow: object,
        *,
        stage_hook: StageHook | None,
    ) -> ChannelWorkflowAdapter: ...

    def create_request(
        self,
        workflow: object,
        payload: torch.Tensor | None,
        entities_for_ue: EntityResolver,
    ) -> object | None: ...

    def final_rng_offset(self, accepted: object) -> torch.Tensor: ...

    def candidate_state(
        self,
        committed: object,
        workflow: object,
        accepted: object,
        signature: PlanSignature,
        plan_state: object,
    ) -> object: ...


__all__ = [
    "ChannelContributionSpec",
    "ChannelWorkflowAdapter",
    "ChannelWorkflowDriver",
    "CompositeSlotSpec",
    "ContributionDependency",
    "EntityIds",
    "EntityResolver",
    "ExecutionRequest",
    "PreparedChannelExecution",
    "SlotIdentity",
    "StageHook",
    "WorkflowMetadata",
]
