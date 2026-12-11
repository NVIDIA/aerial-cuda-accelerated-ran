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

"""Small typed MAC/FAPI contracts for session-owned slot execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, Literal, TypeVar

import torch

from aerial_lls.runtime import EntityIds

ConfigT = TypeVar("ConfigT")
UciT = TypeVar("UciT")
FapiDirection = Literal["ul", "dl"]


def _configuration_equal(left: object, right: object) -> bool:
    if left is right:
        return True
    try:
        result = left == right
        return bool(result) if not isinstance(result, torch.Tensor) else False
    except (RuntimeError, TypeError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class HarqProcessState:
    ue_id: str
    process_id: int
    redundancy_version: int
    new_data_indicator: int
    attempt: int = 0


@dataclass(frozen=True, slots=True)
class DuMacState:
    version: int = 0
    harq_processes: tuple[HarqProcessState, ...] = ()


@dataclass(frozen=True, slots=True)
class UeMacState:
    ue_id: str
    version: int = 0
    harq_processes: tuple[HarqProcessState, ...] = ()


@dataclass(frozen=True, slots=True)
class UeGrant(Generic[ConfigT]):
    """One scheduler decision delivered to a physical UE."""

    allocation_id: str
    channel: str
    workflow: ConfigT
    entities: EntityIds
    payload: torch.Tensor | None = None
    direction: FapiDirection = "ul"
    harq_process_id: int = 0
    redundancy_version: int = 0
    new_data_indicator: int = 1
    configuration_id: str | None = None
    schema: str = "lls.ue-grant.v1"

    def __post_init__(self) -> None:
        if self.direction not in ("ul", "dl"):
            raise ValueError("UE grant direction must be 'ul' or 'dl'")
        if self.configuration_id == "":
            raise ValueError("UE grant configuration identity must not be empty")


@dataclass(frozen=True, slots=True)
class FapiUlTtiRequest(Generic[ConfigT]):
    """Typed MAC-to-PHY-DU request derived from the same UE grant."""

    request_id: str
    channel: str
    workflow: ConfigT
    entities: EntityIds
    payload: torch.Tensor | None = None
    harq_process_id: int = 0
    redundancy_version: int = 0
    new_data_indicator: int = 1
    configuration_id: str = ""
    schema: str = "lls.fapi.ul-tti-request.v2"

    @property
    def configuration(self) -> ConfigT:
        return self.workflow


@dataclass(frozen=True, slots=True)
class FapiDlTtiRequest(Generic[ConfigT]):
    """Typed DL_TTI scheduling request independent of TX_DATA cardinality."""

    request_id: str
    channel: str
    configuration: ConfigT
    entities: EntityIds
    harq_process_id: int = 0
    redundancy_version: int = 0
    new_data_indicator: int = 1
    configuration_id: str = ""
    schema: str = "lls.fapi.dl-tti-request.v2"


@dataclass(frozen=True, slots=True)
class FapiUlDciRequest(Generic[ConfigT]):
    """Typed UL_DCI request; it may exist without UL_TTI or TX_DATA."""

    request_id: str
    channel: str
    configuration: ConfigT
    entities: EntityIds
    schema: str = "lls.fapi.ul-dci-request.v1"


@dataclass(frozen=True, slots=True)
class FapiConfigRequest(Generic[ConfigT]):
    """Typed configuration item in a MAC-to-PHY FAPI bundle."""

    config_id: str
    channel: str
    configuration: ConfigT
    entities: EntityIds
    schema: str = "lls.fapi.config-request.v1"


@dataclass(frozen=True, slots=True)
class FapiConfigBundle:
    """Persistent cell/PHY configuration independent of slot requests."""

    generation: int
    configurations: tuple[FapiConfigRequest, ...]
    schema: str = "lls.fapi.config-bundle.v1"

    def __post_init__(self) -> None:
        if self.generation < 1:
            raise ValueError("FAPI configuration generation must be positive")
        identities = tuple(value.config_id for value in self.configurations)
        if not identities or len(identities) != len(set(identities)):
            raise ValueError(
                "FAPI configuration identities must be nonempty and unique"
            )


@dataclass(frozen=True, slots=True)
class FapiConfigurationDelta:
    """Explicit change to one persistent configuration generation."""

    prior_generation: int
    next_generation: int
    changed_config_ids: tuple[str, ...]
    invalidates_plan_signature: bool
    reason: str
    schema: str = "lls.fapi.configuration-delta.v1"

    def __post_init__(self) -> None:
        if self.prior_generation < 1 or self.next_generation <= self.prior_generation:
            raise ValueError("FAPI configuration delta generations are invalid")
        if not self.changed_config_ids or not self.reason:
            raise ValueError("FAPI configuration delta requires changes and a reason")
        if len(self.changed_config_ids) != len(set(self.changed_config_ids)):
            raise ValueError("FAPI configuration delta identities must be unique")


@dataclass(frozen=True, slots=True)
class FapiConfigurationDecision:
    """Configuration update consumed by PHY plan-cache ownership."""

    bundle: FapiConfigBundle
    delta: FapiConfigurationDelta
    invalidated_config_ids: tuple[str, ...]
    retained_config_ids: tuple[str, ...]
    schema: str = "lls.fapi.configuration-decision.v1"

    def __post_init__(self) -> None:
        configured = {value.config_id for value in self.bundle.configurations}
        if self.bundle.generation != self.delta.next_generation:
            raise ValueError("FAPI decision generation does not match its delta")
        if set(self.invalidated_config_ids) != (
            set(self.delta.changed_config_ids)
            if self.delta.invalidates_plan_signature
            else set()
        ):
            raise ValueError("FAPI decision has inconsistent plan invalidation")
        if set(self.retained_config_ids) - configured:
            raise ValueError("FAPI decision retains unknown configurations")


class MacFapiConfigurationLifecycle:
    """Long-lived owner of persistent MAC/FAPI configuration generations."""

    def __init__(self, initial: FapiConfigBundle) -> None:
        if not isinstance(initial, FapiConfigBundle):
            raise TypeError("FAPI lifecycle requires a configuration bundle")
        self._bundle = initial

    @property
    def bundle(self) -> FapiConfigBundle:
        return self._bundle

    def schedule(self, grants: tuple[UeGrant, ...]) -> "FapiRequestBundle":
        return MacFapiAdapter.build_bundle(grants, configuration_bundle=self._bundle)

    def apply(
        self,
        replacement: FapiConfigBundle,
        delta: FapiConfigurationDelta,
    ) -> FapiConfigurationDecision:
        if delta.prior_generation != self._bundle.generation:
            raise ValueError("stale FAPI configuration delta")
        if replacement.generation != delta.next_generation:
            raise ValueError("replacement FAPI generation does not match delta")
        prior = {value.config_id for value in self._bundle.configurations}
        current = {value.config_id for value in replacement.configurations}
        changed = set(delta.changed_config_ids)
        if not changed.issubset(prior | current):
            raise ValueError("FAPI delta names unknown configurations")
        retained = tuple(sorted((prior & current) - changed))
        invalidated = (
            tuple(delta.changed_config_ids) if delta.invalidates_plan_signature else ()
        )
        self._bundle = replacement
        return FapiConfigurationDecision(
            bundle=replacement,
            delta=delta,
            invalidated_config_ids=invalidated,
            retained_config_ids=retained,
        )


@dataclass(frozen=True, slots=True)
class FapiTxDataRequest:
    """Payload item kept distinct from UL_TTI scheduling configuration."""

    request_id: str
    entities: EntityIds
    payload: torch.Tensor | None
    schema: str = "lls.fapi.tx-data-request.v1"


@dataclass(frozen=True, slots=True)
class FapiRequestBundle:
    """Normalized configuration/request/data bundle crossing MAC-FAPI."""

    configurations: tuple[FapiConfigRequest, ...]
    ul_tti_requests: tuple[FapiUlTtiRequest, ...]
    tx_data_requests: tuple[FapiTxDataRequest, ...]
    dl_tti_requests: tuple[FapiDlTtiRequest, ...] = ()
    ul_dci_requests: tuple[FapiUlDciRequest, ...] = ()
    scheduling_order: tuple[str, ...] = ()
    configuration_generation: int = 1
    schema: str = "lls.fapi.request-bundle.v2"

    def __post_init__(self) -> None:
        request_ids = tuple(
            value.request_id for value in (*self.ul_tti_requests, *self.dl_tti_requests)
        )
        data_ids = tuple(value.request_id for value in self.tx_data_requests)
        config_ids = tuple(value.config_id for value in self.configurations)
        referenced_config_ids = tuple(
            value.configuration_id
            for value in (*self.ul_tti_requests, *self.dl_tti_requests)
        )
        if not request_ids:
            raise ValueError(
                "FAPI bundle requires at least one UL_TTI or DL_TTI request"
            )
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("FAPI scheduling request identities must be unique")
        if self.configuration_generation < 1:
            raise ValueError("FAPI configuration generation must be positive")
        if len(config_ids) != len(set(config_ids)):
            raise ValueError("FAPI configuration identities must be unique")
        if not all(referenced_config_ids) or not set(referenced_config_ids).issubset(
            config_ids
        ):
            raise ValueError("FAPI scheduling request references unknown configuration")
        configurations_by_id = {value.config_id: value for value in self.configurations}
        for request in (*self.ul_tti_requests, *self.dl_tti_requests):
            configured = configurations_by_id[request.configuration_id]
            if (
                configured.channel != request.channel
                or configured.entities != request.entities
                or not _configuration_equal(
                    configured.configuration, request.configuration
                )
            ):
                raise ValueError(
                    "FAPI scheduling request configuration owner does not match"
                )
        if not set(data_ids).issubset(request_ids):
            raise ValueError("FAPI TX_DATA has no matching scheduling request")
        if self.scheduling_order and (
            len(self.scheduling_order) != len(request_ids)
            or set(self.scheduling_order) != set(request_ids)
        ):
            raise ValueError("FAPI scheduling order does not match its requests")

    @property
    def scheduling_requests(
        self,
    ) -> tuple[FapiUlTtiRequest | FapiDlTtiRequest, ...]:
        requests = (*self.ul_tti_requests, *self.dl_tti_requests)
        if not self.scheduling_order:
            return requests
        by_id = {value.request_id: value for value in requests}
        return tuple(by_id[identity] for identity in self.scheduling_order)

    @property
    def config_bundle(self) -> FapiConfigBundle:
        return FapiConfigBundle(self.configuration_generation, self.configurations)


@dataclass(frozen=True, slots=True)
class PhyDuChannelCommand(Generic[ConfigT]):
    """Channel-neutral normalized command consumed by PHY-DU execution."""

    request_id: str
    channel: str
    configuration: ConfigT
    entities: EntityIds
    payload: torch.Tensor | None = None
    harq_process_id: int = 0
    redundancy_version: int = 0
    new_data_indicator: int = 1
    schema: str = "lls.phy-du.channel-command.v1"


@dataclass(frozen=True, slots=True)
class PhyDuSlotCommand:
    """The normalized DU command for one atomic slot execution window."""

    command_id: str
    cell_id: str
    absolute_slot: int
    commands: tuple[PhyDuChannelCommand, ...]
    logical_slot_count: int = 1
    configuration_generation: int = 1
    schema: str = "lls.phy-du.slot-command.v2"

    def __post_init__(self) -> None:
        if not self.commands:
            raise ValueError("PHY-DU slot command requires at least one channel PDU")
        if self.logical_slot_count < 1:
            raise ValueError("PHY-DU slot command requires a positive slot count")
        if self.configuration_generation < 1:
            raise ValueError("PHY-DU configuration generation must be positive")
        if any(value.entities.cell_id != self.cell_id for value in self.commands):
            raise ValueError("PHY-DU slot command spans multiple cells")


@dataclass(frozen=True, slots=True)
class PhyDuChannelResult(Generic[UciT]):
    request_id: str
    channel: str
    entities: EntityIds
    crc: torch.Tensor | None = None
    rx_data: torch.Tensor | None = None
    uci: UciT | None = None
    schema: str = "lls.phy-du.channel-result.v1"


@dataclass(frozen=True, slots=True)
class PhyDuResult:
    command_id: str
    cell_id: str
    results: tuple[PhyDuChannelResult, ...]
    schema: str = "lls.phy-du.result.v1"


@dataclass(frozen=True, slots=True)
class FapiIndication(Generic[UciT]):
    """Normalized PHY-DU-to-MAC indication container."""

    request_id: str
    channel: str
    entities: EntityIds
    crc: torch.Tensor | None = None
    rx_data: torch.Tensor | None = None
    uci: UciT | None = None
    schema: str = "lls.fapi.indication.v1"


@dataclass(frozen=True, slots=True)
class FapiCrcIndication:
    request_id: str
    channel: str
    entities: EntityIds
    crc: torch.Tensor
    schema: str = "lls.fapi.crc-indication.v1"


@dataclass(frozen=True, slots=True)
class FapiRxDataIndication:
    request_id: str
    channel: str
    entities: EntityIds
    payload: torch.Tensor
    schema: str = "lls.fapi.rx-data-indication.v1"


@dataclass(frozen=True, slots=True)
class FapiUciIndication(Generic[UciT]):
    request_id: str
    channel: str
    entities: EntityIds
    payload: UciT
    schema: str = "lls.fapi.uci-indication.v1"


@dataclass(frozen=True, slots=True)
class FapiRachIndication:
    request_id: str
    entities: EntityIds
    preamble_indices: torch.Tensor
    timing_advances: torch.Tensor
    schema: str = "lls.fapi.rach-indication.v1"


@dataclass(frozen=True, slots=True)
class FapiSrsIndication(Generic[ConfigT]):
    request_id: str
    entities: EntityIds
    estimate: ConfigT
    schema: str = "lls.fapi.srs-indication.v1"


@dataclass(frozen=True, slots=True)
class FapiErrorIndication:
    request_id: str
    channel: str
    entities: EntityIds
    code: str
    detail: str
    schema: str = "lls.fapi.error-indication.v1"


@dataclass(frozen=True, slots=True)
class FapiIndicationBundle:
    """Correlated PHY-DU-to-MAC indications for one accepted command."""

    command_id: str
    indications: tuple[FapiIndication, ...]
    schema: str = "lls.fapi.indication-bundle.v1"


@dataclass(frozen=True, slots=True)
class SlotControl:
    grants: tuple[UeGrant, ...]
    fapi: FapiRequestBundle

    @property
    def requests(
        self,
    ) -> tuple[FapiUlTtiRequest | FapiDlTtiRequest, ...]:
        return self.fapi.scheduling_requests

    def __post_init__(self) -> None:
        if not self.grants or len(self.grants) != len(self.requests):
            raise ValueError("slot control requires matching grants and requests")
        for grant, request in zip(self.grants, self.requests, strict=True):
            if grant.allocation_id != request.request_id:
                raise ValueError("grant and FAPI request identities do not match")
            if grant.entities != request.entities:
                raise ValueError("grant and FAPI request entities do not match")


class MacFapiAdapter:
    """DU-MAC-owned projection from grants to directional FAPI requests."""

    @staticmethod
    def build_request(
        grant: UeGrant, *, configuration_id: str
    ) -> FapiUlTtiRequest | FapiDlTtiRequest:
        if grant.direction == "dl":
            return FapiDlTtiRequest(
                request_id=grant.allocation_id,
                channel=grant.channel,
                configuration=grant.workflow,
                entities=grant.entities,
                harq_process_id=grant.harq_process_id,
                redundancy_version=grant.redundancy_version,
                new_data_indicator=grant.new_data_indicator,
                configuration_id=configuration_id,
            )
        return FapiUlTtiRequest(
            request_id=grant.allocation_id,
            channel=grant.channel,
            workflow=grant.workflow,
            entities=grant.entities,
            payload=grant.payload,
            harq_process_id=grant.harq_process_id,
            redundancy_version=grant.redundancy_version,
            new_data_indicator=grant.new_data_indicator,
            configuration_id=configuration_id,
        )

    @staticmethod
    def build_configuration_bundle(
        grants: tuple[UeGrant, ...], *, generation: int = 1
    ) -> FapiConfigBundle:
        configurations: list[FapiConfigRequest] = []
        for grant in grants:
            requested_id = grant.configuration_id
            existing = next(
                (
                    value
                    for value in configurations
                    if (
                        value.config_id == requested_id
                        if requested_id is not None
                        else value.channel == grant.channel
                        and value.entities == grant.entities
                        and _configuration_equal(value.configuration, grant.workflow)
                    )
                ),
                None,
            )
            if existing is None:
                configurations.append(
                    FapiConfigRequest(
                        config_id=requested_id
                        or (
                            f"cfg-{grant.channel}-{grant.entities.cell_id}-"
                            f"{grant.entities.ue_id}"
                        ),
                        channel=grant.channel,
                        configuration=grant.workflow,
                        entities=grant.entities,
                    )
                )
        return FapiConfigBundle(generation, tuple(configurations))

    @staticmethod
    def build_bundle(
        grants: tuple[UeGrant, ...],
        *,
        configuration_bundle: FapiConfigBundle | None = None,
    ) -> FapiRequestBundle:
        configured = configuration_bundle or MacFapiAdapter.build_configuration_bundle(
            grants
        )

        def config_id(grant: UeGrant) -> str:
            matches = tuple(
                value.config_id
                for value in configured.configurations
                if (
                    value.config_id == grant.configuration_id
                    if grant.configuration_id is not None
                    else value.channel == grant.channel
                    and value.entities == grant.entities
                    and _configuration_equal(value.configuration, grant.workflow)
                )
            )
            if len(matches) != 1:
                raise ValueError("grant has no unique persistent FAPI configuration")
            return matches[0]

        requests = tuple(
            MacFapiAdapter.build_request(grant, configuration_id=config_id(grant))
            for grant in grants
        )
        return FapiRequestBundle(
            configurations=configured.configurations,
            ul_tti_requests=tuple(
                value for value in requests if isinstance(value, FapiUlTtiRequest)
            ),
            tx_data_requests=tuple(
                FapiTxDataRequest(
                    grant.allocation_id,
                    grant.entities,
                    grant.payload,
                )
                for grant in grants
                if grant.payload is not None
            ),
            dl_tti_requests=tuple(
                value for value in requests if isinstance(value, FapiDlTtiRequest)
            ),
            scheduling_order=tuple(grant.allocation_id for grant in grants),
            configuration_generation=configured.generation,
        )


class PhyFapiAdapter:
    """PHY-DU-owned normalization of FAPI requests and indications."""

    @staticmethod
    def request_payload(request: FapiUlTtiRequest) -> torch.Tensor | None:
        return request.payload

    @staticmethod
    def build_slot_command(
        bundle: FapiRequestBundle,
        *,
        absolute_slot: int,
        logical_slot_count: int = 1,
    ) -> PhyDuSlotCommand:
        commands = tuple(
            PhyDuChannelCommand(
                request_id=request.request_id,
                channel=request.channel,
                configuration=request.configuration,
                entities=request.entities,
                payload=request.payload,
                harq_process_id=request.harq_process_id,
                redundancy_version=request.redundancy_version,
                new_data_indicator=request.new_data_indicator,
            )
            for request in bundle.scheduling_requests
        )
        cell_ids = {value.entities.cell_id for value in commands}
        if len(cell_ids) != 1:
            raise ValueError("one PHY-DU command must target exactly one cell")
        return PhyDuSlotCommand(
            command_id=f"slot-{absolute_slot}",
            cell_id=next(iter(cell_ids)),
            absolute_slot=absolute_slot,
            commands=commands,
            logical_slot_count=logical_slot_count,
            configuration_generation=bundle.configuration_generation,
        )

    @staticmethod
    def build_indications(
        result: PhyDuResult,
    ) -> tuple[FapiIndication, ...]:
        return tuple(
            FapiIndication(
                request_id=value.request_id,
                channel=value.channel,
                entities=value.entities,
                crc=value.crc,
                rx_data=value.rx_data,
                uci=value.uci,
            )
            for value in result.results
        )

    @staticmethod
    def build_indication_bundle(
        result: PhyDuResult,
    ) -> FapiIndicationBundle:
        return FapiIndicationBundle(
            result.command_id,
            PhyFapiAdapter.build_indications(result),
        )

    @staticmethod
    def build_indication[UciPayloadT](
        request: FapiUlTtiRequest,
        *,
        crc: torch.Tensor | None,
        rx_data: torch.Tensor | None,
        uci: UciPayloadT | None = None,
    ) -> FapiIndication[UciPayloadT]:
        return FapiIndication(
            request_id=request.request_id,
            channel=request.channel,
            entities=request.entities,
            crc=crc,
            rx_data=rx_data,
            uci=uci,
        )


GrantFactory = Callable[[int], UeGrant]


class SchedulerRuntime:
    """Thin DU-local scheduler that creates one authoritative slot decision."""

    def __init__(self, adapter: MacFapiAdapter | None = None) -> None:
        self.adapter = adapter or MacFapiAdapter()
        self.configuration_lifecycle: MacFapiConfigurationLifecycle | None = None
        self.last_configuration_decision: FapiConfigurationDecision | None = None
        self._revision = 0

    def _candidate(self) -> "SchedulerRuntime":
        candidate = SchedulerRuntime(self.adapter)
        if self.configuration_lifecycle is not None:
            candidate.configuration_lifecycle = MacFapiConfigurationLifecycle(
                self.configuration_lifecycle.bundle
            )
        candidate.last_configuration_decision = self.last_configuration_decision
        candidate._owner = self
        candidate._prior_revision = self._revision
        return candidate

    def _validate_candidate(self, candidate: "SchedulerRuntime") -> None:
        if (
            getattr(candidate, "_owner", None) is not self
            or getattr(candidate, "_prior_revision", None) != self._revision
        ):
            raise ValueError("stale scheduler configuration candidate")

    def _publish_candidate(self, candidate: "SchedulerRuntime") -> None:
        self._validate_candidate(candidate)
        self._publish_prepared_candidate(candidate)

    def _publish_prepared_candidate(self, candidate: "SchedulerRuntime") -> None:
        if self.configuration_lifecycle is None:
            self.configuration_lifecycle = candidate.configuration_lifecycle
        elif candidate.configuration_lifecycle is not None:
            self.configuration_lifecycle._bundle = (
                candidate.configuration_lifecycle.bundle
            )
        self.last_configuration_decision = candidate.last_configuration_decision
        self._revision += 1

    def schedule(self, count: int, factory: GrantFactory) -> SlotControl:
        if count < 1:
            raise ValueError("a scheduled slot requires at least one grant")
        grants = tuple(factory(index) for index in range(count))
        if self.configuration_lifecycle is None:
            configured = self.adapter.build_configuration_bundle(grants)
            self.configuration_lifecycle = MacFapiConfigurationLifecycle(configured)
        else:
            lifecycle = self.configuration_lifecycle
            prior = {
                value.config_id: value for value in lifecycle.bundle.configurations
            }
            proposed = self.adapter.build_configuration_bundle(
                grants, generation=lifecycle.bundle.generation + 1
            )
            current = {value.config_id: value for value in proposed.configurations}
            changed = tuple(
                sorted(
                    identity
                    for identity, value in current.items()
                    if identity not in prior
                    or not _configuration_equal(
                        prior[identity].configuration, value.configuration
                    )
                )
            )
            if changed:
                merged = dict(prior)
                merged.update(current)
                replacement = FapiConfigBundle(
                    proposed.generation,
                    tuple(merged[name] for name in sorted(merged)),
                )
                self.last_configuration_decision = lifecycle.apply(
                    replacement,
                    FapiConfigurationDelta(
                        prior_generation=lifecycle.bundle.generation,
                        next_generation=replacement.generation,
                        changed_config_ids=changed,
                        invalidates_plan_signature=True,
                        reason="channel configuration changed",
                    ),
                )
        control = SlotControl(
            grants,
            self.configuration_lifecycle.schedule(grants),
        )
        self._revision += 1
        return control

    def consume_configuration_decision(
        self,
    ) -> FapiConfigurationDecision | None:
        """Return one pending generation decision exactly once."""

        decision = self.last_configuration_decision
        self.last_configuration_decision = None
        self._revision += 1
        return decision


class DuMacRuntime:
    """DU-owned scheduler plus immutable candidate MAC state."""

    def __init__(self) -> None:
        self.state = DuMacState()
        self.fapi = MacFapiAdapter()
        self.scheduler = SchedulerRuntime(self.fapi)
        self.last_control: SlotControl | None = None
        self.last_indications: tuple[FapiIndication, ...] = ()

    def commit(
        self,
        control: SlotControl,
        indications: tuple[FapiIndication, ...],
    ) -> None:
        processes = tuple(
            HarqProcessState(
                ue_id=grant.entities.ue_id,
                process_id=grant.harq_process_id,
                redundancy_version=grant.redundancy_version,
                new_data_indicator=grant.new_data_indicator,
                attempt=0 if grant.new_data_indicator else 1,
            )
            for grant in control.grants
        )
        self.state = DuMacState(self.state.version + 1, processes)
        self.last_control = control
        self.last_indications = indications

    def reset(self) -> None:
        self.state = DuMacState(self.state.version + 1)
        self.last_control = None
        self.last_indications = ()


class UeMacRuntime:
    """UE-owned MAC state and the most recent staged grant."""

    def __init__(self, ue_id: str) -> None:
        self.state = UeMacState(ue_id)
        self.last_grant: UeGrant | None = None

    def commit(self, grant: UeGrant) -> None:
        if grant.entities.ue_id != self.state.ue_id:
            raise ValueError("UE grant identity does not match its MAC owner")
        process = HarqProcessState(
            ue_id=self.state.ue_id,
            process_id=grant.harq_process_id,
            redundancy_version=grant.redundancy_version,
            new_data_indicator=grant.new_data_indicator,
            attempt=0 if grant.new_data_indicator else 1,
        )
        self.state = UeMacState(self.state.ue_id, self.state.version + 1, (process,))
        self.last_grant = grant

    def reset(self) -> None:
        self.state = UeMacState(self.state.ue_id, self.state.version + 1)
        self.last_grant = None


__all__ = [
    "DuMacRuntime",
    "DuMacState",
    "FapiConfigBundle",
    "FapiConfigurationDecision",
    "FapiConfigurationDelta",
    "FapiConfigRequest",
    "FapiCrcIndication",
    "FapiDlTtiRequest",
    "FapiErrorIndication",
    "FapiIndication",
    "FapiIndicationBundle",
    "FapiRachIndication",
    "FapiRequestBundle",
    "FapiRxDataIndication",
    "FapiSrsIndication",
    "FapiTxDataRequest",
    "FapiUlDciRequest",
    "FapiUlTtiRequest",
    "FapiUciIndication",
    "HarqProcessState",
    "MacFapiAdapter",
    "MacFapiConfigurationLifecycle",
    "PhyFapiAdapter",
    "PhyDuChannelCommand",
    "PhyDuChannelResult",
    "PhyDuResult",
    "PhyDuSlotCommand",
    "SchedulerRuntime",
    "SlotControl",
    "UeGrant",
    "UeMacRuntime",
    "UeMacState",
]
