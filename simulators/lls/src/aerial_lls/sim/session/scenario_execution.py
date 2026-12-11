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

"""Public Scenario execution over the accepted transactional session."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Mapping

import torch
import yaml

from aerial_lls.runtime import (
    Block1Resolver,
    ConfigurationOverride,
    ExecutionPolicy,
    ObservationKind,
    ObservationSpec,
    PredefinedResolveRequest,
    ResolvedRunSpec,
    ResolvedWorkload,
    ResolveResult,
    TestCaseSelectionCommand,
    TestConfiguration,
    TypedResolveRequest,
    WorkflowPolicy,
    YamlResolveRequest,
    canonical_configuration_signature,
)
from aerial_lls.sim.control.scheduling import ResolvedSlot, SlotSpec, resolve_ul_slot
from aerial_lls.sim.topology.entities import AwgnRadioLink, Cell, Du, Gnb, RadioUnit, Ue

from ..errors import UnsupportedConfigurationError, UnsupportedExecutionModeError
from ..result import (
    AllocationResult,
    RunResult,
    SlotExecutionResult,
)
from ..scenario import Scenario
from ..topology.channels import (
    Bfw,
    Csirs,
    DlAllocation,
    Pdcch,
    Pdsch,
    PhysicalAllocation,
    Pusch,
    Ssb,
    UlAllocation,
)
from .session import (
    RadioLinkBinding,
    ServingRelation,
    SimulationSession,
    SimulationTopology,
)

_AUTHORING_IDENTITY_FIELDS = frozenset(
    {
        "allocation_id",
        "cell_id",
        "radio_unit_id",
        "slot_offset",
        "ue_id",
    }
)


@dataclass(frozen=True, slots=True)
class ResolvedScenarioInput:
    """Device-free Scenario payload carried by ``ResolvedWorkload``."""

    scenario: Scenario
    workflow_bindings: tuple[tuple[object, object], ...] = ()


@dataclass(frozen=True, slots=True)
class SysParStyleScenarioConfiguration:
    """Compatibility product emitted only by predefined-case ingestion."""

    selection: TestCaseSelectionCommand
    scenario: Scenario


_TEST_CONFIGURATION_SCHEMA = "lls.test-configuration.v1"


def _strict_block1_mapping(
    value: object, *, name: str, allowed: set[str]
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"unknown {name} fields: {', '.join(unknown)}")
    return value


def _relative_path(source: Path, value: object | None) -> Path | None:
    if value is None:
        return None
    path = Path(str(value))
    return path if path.is_absolute() else source.parent / path


def _deserialize_scenario_request(
    path: Path,
) -> tuple[TestConfiguration, WorkflowPolicy]:
    """Load one strict YAML request carrying configuration and both policies."""

    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _strict_block1_mapping(
        document,
        name="test-configuration request",
        allowed={"schema", "test_configuration", "workflow_policy"},
    )
    if root.get("schema") != _TEST_CONFIGURATION_SCHEMA:
        raise ValueError(
            f"schema must be {_TEST_CONFIGURATION_SCHEMA!r}, got {root.get('schema')!r}"
        )
    authored = _strict_block1_mapping(
        root.get("test_configuration"),
        name="test_configuration",
        allowed={"scenario_path", "application"},
    )
    scenario_path = _relative_path(path, authored.get("scenario_path"))
    if scenario_path is None:
        raise ValueError("test_configuration requires scenario_path")
    application = authored.get("application", "simulation")
    if application != "simulation":
        raise ValueError("Scenario Block 1 supports application='simulation'")
    policy_document = _strict_block1_mapping(
        root.get("workflow_policy"),
        name="workflow_policy",
        allowed={"execution", "observation"},
    )
    execution_data = _strict_block1_mapping(
        policy_document.get("execution"),
        name="execution policy",
        allowed={field.name for field in fields(ExecutionPolicy)},
    )
    observation_data = _strict_block1_mapping(
        policy_document.get("observation", {}),
        name="observation policy",
        allowed={field.name for field in fields(ObservationSpec)},
    )
    kinds = observation_data.get("kinds", ())
    tensor_names = observation_data.get("tensor_names", ())
    if not isinstance(kinds, (list, tuple)):
        raise TypeError("observation kinds must be a sequence")
    if not isinstance(tensor_names, (list, tuple)):
        raise TypeError("observation tensor_names must be a sequence")
    observation = ObservationSpec(
        kinds=tuple(ObservationKind(str(value)) for value in kinds),
        tensor_names=tuple(str(value) for value in tensor_names),
        output_root=_relative_path(path, observation_data.get("output_root")),
        log_path=_relative_path(path, observation_data.get("log_path")),
        host_materialize=bool(observation_data.get("host_materialize", True)),
        queue_capacity=int(observation_data.get("queue_capacity", 4)),
        destinations_managed_by_consumers=bool(
            observation_data.get("destinations_managed_by_consumers", False)
        ),
    )
    return (
        TestConfiguration(
            scenario=Scenario.from_yaml(scenario_path),
            application="simulation",
        ),
        WorkflowPolicy(ExecutionPolicy(**execution_data), observation),
    )


def _replace_immutable_path(
    value: object, path: tuple[str, ...], replacement: object
) -> object:
    if not path:
        return replacement
    head, *tail = path
    if isinstance(value, tuple):
        try:
            index = int(head)
        except ValueError as error:
            raise ValueError("tuple override components must be indexes") from error
        if index < 0 or index >= len(value):
            raise ValueError("configuration override index is outside the tuple")
        items = list(value)
        items[index] = _replace_immutable_path(items[index], tuple(tail), replacement)
        return tuple(items)
    if not is_dataclass(value) or isinstance(value, type):
        raise ValueError(
            "configuration override traversed a non-dataclass value at " + head
        )
    names = {field.name for field in fields(value)}
    if head not in names:
        raise ValueError(f"unknown configuration override field {head!r}")
    selected = getattr(value, head)
    return replace(
        value,
        **{head: _replace_immutable_path(selected, tuple(tail), replacement)},
    )


def _produce_predefined_scenario(
    selection: TestCaseSelectionCommand,
    _policy: WorkflowPolicy,
) -> SysParStyleScenarioConfiguration:
    if len(selection.case_ids) != 1:
        raise UnsupportedConfigurationError(
            "one Scenario resolve request selects exactly one predefined case"
        )
    return SysParStyleScenarioConfiguration(
        selection,
        Scenario.from_case(selection.family, selection.case_ids[0]),
    )


def _deserialize_predefined_scenario(
    compatibility: object,
    policy: WorkflowPolicy,
) -> tuple[TestConfiguration, WorkflowPolicy]:
    if not isinstance(compatibility, SysParStyleScenarioConfiguration):
        raise TypeError("predefined producer returned an invalid SysPar-style value")
    test: object = TestConfiguration(compatibility.scenario, application="simulation")
    for override in compatibility.selection.overrides:
        if not isinstance(override, ConfigurationOverride):
            raise TypeError("predefined overrides must be ConfigurationOverride")
        components = tuple(value for value in override.path.split(".") if value)
        if not components or components[0] not in {"scenario", "application"}:
            raise ValueError(
                "predefined override paths start with scenario or application"
            )
        test = _replace_immutable_path(test, components, override.value)
    if not isinstance(test, TestConfiguration):
        raise TypeError("predefined overrides produced an invalid configuration")
    return test, policy


def _scenario_channel_slot_offsets(scenario, workflows):
    """Group channel allocations, validate contiguous slots, and check explicit workflow coverage."""
    groups: dict[int, list[tuple[int, PhysicalAllocation, str]]] = {}
    for index, allocation in enumerate(scenario.channels):
        groups.setdefault(allocation.slot_offset, []).append(
            (index, allocation, _allocation_id(index, allocation))
        )
    offsets = tuple(sorted(groups))
    if len(offsets) > 1 and offsets != tuple(range(offsets[0], offsets[-1] + 1)):
        raise UnsupportedConfigurationError(
            "multi-slot Scenario offsets must be contiguous"
        )
    if workflows:
        missing = tuple(
            (
                identity
                for offset in offsets
                for (_, _, identity) in groups[offset]
                if _lookup_workflow(
                    workflows, slot_offset=offset, allocation_id=identity
                )
                is None
            )
        )
        if missing:
            raise UnsupportedConfigurationError(
                "explicit workflow mapping is missing: " + ", ".join(missing)
            )
    return offsets


def _resolve_scenario_pusch_catalog_workflows(authored, ids, scenario):
    """Resolve authored or catalog PUSCH workflows and validate their allocation projection."""
    case_ids = {value.case_id for value in authored if isinstance(value, Pusch)}
    if case_ids == {None} or not case_ids:
        from ..topology.mapping import resolve_pusch_config

        return {
            identity: resolve_pusch_config(
                value,
                scenario.carrier,
                scenario.grid,
                radio_link=_radio_link(scenario, value),
                gnb_antennas=scenario.gnb.antennas
                if scenario.gnb is not None
                else None,
            )
            for (value, identity) in zip(authored, ids, strict=True)
            if isinstance(value, Pusch)
        }
    if len(case_ids) != 1 or None in case_ids:
        raise UnsupportedConfigurationError(
            "one PUSCH slot requires one catalog case or fully authored PDUs"
        )
    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

    case = pusch_gentv_case(next(iter(case_ids)))
    projected = tuple(case.scenario.channels)
    _validate_projection(authored, projected, label=f"PUSCH TC{case.case_id}")
    return {identity: case.workflow for identity in ids}


def _scenario_radio_link_bindings(scenario, ue_ids, cell_id, radio_unit_id):
    """Resolve each serving UE radio link while preserving candidate validation order."""
    bindings = []
    for ue_id in ue_ids:
        candidates = tuple(
            (
                link
                for link in scenario.radio_links
                if link.ue_id == ue_id and link.cell_id == cell_id
            )
        )
        if len(candidates) > 1:
            raise UnsupportedConfigurationError(
                f"UE {ue_id!r} has multiple direct radio-link candidates"
            )
        if candidates:
            link = candidates[0]
            bindings.append(
                RadioLinkBinding(
                    link_id=link.id,
                    ue_id=ue_id,
                    cell_id=cell_id,
                    radio_unit_id=link.radio_unit_id,
                )
            )
        else:
            bindings.append(
                RadioLinkBinding(
                    link_id=f"link-{ue_id}-{cell_id}-{radio_unit_id}",
                    ue_id=ue_id,
                    cell_id=cell_id,
                    radio_unit_id=radio_unit_id,
                )
            )
    return bindings


def _run_catalog_dlmix_scenario(scenario, policy, resolve_downlink_slot):
    """Validate and execute the single authored DLMIX catalog slot."""
    from aerial_lls.catalogs.mixed_downlink.config import resolve_dlmix_case
    from aerial_lls.sim.drivers.downlink import (
        DownlinkCaseWorkflow,
        downlink_allocation_specs,
        downlink_slot_index,
        downlink_ue_count,
    )
    from aerial_lls.sim.slots.downlink import DlMixSlotDriver

    resolved = resolve_dlmix_case(scenario.dlmix_case_id)
    configuration = resolved.system
    workflow = DownlinkCaseWorkflow(
        channel="dlmix",
        case_id=scenario.dlmix_case_id,
        numerology=int(configuration.carrier.mu),
        ue_count=downlink_ue_count(configuration),
        slot_index=downlink_slot_index(configuration),
        allocation_specs=downlink_allocation_specs(configuration),
        resolved_case=resolved,
    )
    expected = tuple((spec.allocation_id for spec in workflow.allocation_specs))
    actual = tuple(
        (
            value.allocation_id or f"{value.channel}-{index}"
            for (index, value) in enumerate(scenario.channels)
        )
    )
    if actual != expected:
        raise UnsupportedConfigurationError(
            "DLMIX authored allocation inventory does not match its catalog case"
        )
    topology = _simulation_topology(scenario, required_ue_count=workflow.ue_count)
    with SimulationSession(
        policy,
        topology=topology,
        channel_drivers=(DlMixSlotDriver(resolved_case=resolved),),
    ) as session:
        slot = resolve_downlink_slot(workflow, topology=session.topology)
        session.prepare_slot(slot, preflight=False)
        result = session.run_dl_slot(slot)
    if not isinstance(result, SlotExecutionResult):
        raise TypeError("session returned an invalid DLMIX result")
    return RunResult((result,))


def _resolve_scenario_uplink_slot_workflows(
    indexed, supplied, offset, catalog_workflows, scenario
):
    """Resolve supplied or catalog workflows for all allocations in one uplink slot."""
    slot_workflows = {}
    unresolved = []
    for index, allocation, identity in indexed:
        selected = (
            _lookup_workflow(supplied, slot_offset=offset, allocation_id=identity)
            if supplied
            else catalog_workflows.get(identity)
        )
        if selected is None:
            unresolved.append((index, allocation, identity))
        else:
            slot_workflows[identity] = selected
    if unresolved:
        if supplied:
            missing = ", ".join((value[2] for value in unresolved))
            raise UnsupportedConfigurationError(
                f"explicit workflow mapping is missing: {missing}"
            )
        slot_workflows.update(_catalog_workflows(scenario, indexed))
    return slot_workflows


def _resolve_scenario_authored_uplink_slots(
    groups,
    supplied,
    catalog_workflows,
    scenario,
    workflow_by_id,
    resolution_scenario,
    authored_slots,
) -> None:
    """Resolve authored uplink allocations into ordered slots before session preparation."""
    for offset in sorted(groups):
        indexed = tuple(groups[offset])
        slot_workflows = _resolve_scenario_uplink_slot_workflows(
            indexed=indexed,
            supplied=supplied,
            offset=offset,
            catalog_workflows=catalog_workflows,
            scenario=scenario,
        )
        workflow_by_id.update(slot_workflows)
        normalized = tuple(
            (
                replace(allocation, allocation_id=identity, slot_offset=0)
                for (_, allocation, identity) in indexed
            )
        )
        authored_slot = replace(
            resolution_scenario, channels=normalized, ulmix_case_id=None
        )
        resolved_slot_index = offset
        unique_workflows = {id(value): value for value in slot_workflows.values()}
        if len(unique_workflows) == 1:
            from aerial_lls.sim.slots.ulmix_config import UlMixCaseConfig

            shared = next(iter(unique_workflows.values()))
            if isinstance(shared, UlMixCaseConfig):
                resolved_slot_index = shared.slot_index
        resolved = resolve_ul_slot(
            authored_slot,
            workflows=slot_workflows,
            slot=SlotSpec(normalized, slot_index=resolved_slot_index),
        )
        authored_slots.append(resolved)


def _scenario_workload_resolver(
    workflows: Mapping[object, object] | None,
):
    bindings = tuple((workflows or {}).items())

    def resolve(configuration: TestConfiguration) -> ResolvedWorkload:
        if configuration.application != "simulation":
            raise UnsupportedConfigurationError(
                "Scenario Block 1 requires the simulation application"
            )
        scenario = configuration.scenario
        if not isinstance(scenario, Scenario):
            raise TypeError("Scenario Block 1 requires a Scenario object")
        offsets = _scenario_channel_slot_offsets(scenario, workflows)
        return ResolvedWorkload(
            configuration=configuration,
            runs=tuple(ResolvedRunSpec(f"slot-{offset}", offset) for offset in offsets),
            resolved=ResolvedScenarioInput(scenario, bindings),
            fingerprint=canonical_configuration_signature(scenario),
        )

    return resolve


class ScenarioBlock1Resolver:
    """Production Block-1 resolver with typed, YAML, and predefined adapters."""

    def __init__(self, *, workflows: Mapping[object, object] | None = None) -> None:
        self._resolver = Block1Resolver(
            workload_resolver=_scenario_workload_resolver(workflows),
            yaml_deserializer=_deserialize_scenario_request,
            predefined_producer=_produce_predefined_scenario,
            predefined_deserializer=_deserialize_predefined_scenario,
        )

    def resolve(
        self,
        request: TypedResolveRequest | YamlResolveRequest | PredefinedResolveRequest,
    ) -> ResolveResult:
        return self._resolver.resolve(request)


def resolve_scenario_request(
    request: TypedResolveRequest | YamlResolveRequest | PredefinedResolveRequest,
    *,
    workflows: Mapping[object, object] | None = None,
) -> ResolveResult:
    """Resolve any supported Scenario input through one production resolver."""

    return ScenarioBlock1Resolver(workflows=workflows).resolve(request)


def resolve_scenario_configuration(
    scenario: Scenario,
    *,
    execution_policy: ExecutionPolicy,
    observation: ObservationSpec | None = None,
    workflows: Mapping[object, object] | None = None,
) -> ResolveResult:
    """Resolve the public typed-input path through the common Block-1 API."""

    test = TestConfiguration(scenario=scenario, application="simulation")
    return resolve_scenario_request(
        TypedResolveRequest(
            test,
            WorkflowPolicy(execution_policy, observation or ObservationSpec()),
        ),
        workflows=workflows,
    )


def resolve_scenario_yaml(
    path: Path | str,
    *,
    workflows: Mapping[object, object] | None = None,
) -> ResolveResult:
    """Resolve a YAML-authored TestConfiguration and WorkflowPolicy."""

    return resolve_scenario_request(YamlResolveRequest(Path(path)), workflows=workflows)


def resolve_predefined_scenario(
    selection: TestCaseSelectionCommand,
    policy: WorkflowPolicy,
    *,
    workflows: Mapping[object, object] | None = None,
) -> ResolveResult:
    """Produce, deserialize, and resolve one predefined Scenario case."""

    return resolve_scenario_request(
        PredefinedResolveRequest(selection, policy), workflows=workflows
    )


def _allocation_id(index: int, allocation: PhysicalAllocation) -> str:
    return allocation.allocation_id or f"{allocation.channel}-{index}"


def _lookup_workflow(
    supplied: Mapping[object, object],
    *,
    slot_offset: int,
    allocation_id: str,
) -> object | None:
    return supplied.get((slot_offset, allocation_id), supplied.get(allocation_id))


def _validate_projection(
    actual: tuple[UlAllocation, ...],
    expected: tuple[UlAllocation, ...],
    *,
    label: str,
) -> None:
    if len(actual) != len(expected):
        raise UnsupportedConfigurationError(
            f"{label} requires {len(expected)} authored allocations, got {len(actual)}"
        )
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        if type(left) is not type(right):
            raise UnsupportedConfigurationError(
                f"{label} allocation {index} has channel {left.channel!r}; "
                f"expected {right.channel!r}"
            )
        for item in fields(type(left)):
            if item.name in _AUTHORING_IDENTITY_FIELDS:
                continue
            if getattr(left, item.name) != getattr(right, item.name):
                raise UnsupportedConfigurationError(
                    f"{label} allocation {index} field {item.name!r} does "
                    "not match its resolved catalog workflow"
                )


def _radio_link(scenario: Scenario, allocation: UlAllocation):
    values = tuple(
        link
        for link in scenario.radio_links
        if link.ue_id == allocation.ue_id
        and link.cell_id == allocation.cell_id
        and (
            allocation.radio_unit_id is None
            or link.radio_unit_id == allocation.radio_unit_id
        )
    )
    if len(values) > 1:
        raise UnsupportedConfigurationError(
            "an allocation requires one unambiguous radio link"
        )
    return values[0] if values else None


def _catalog_workflows(
    scenario: Scenario,
    indexed: tuple[tuple[int, UlAllocation, str], ...],
) -> dict[str, object]:
    channels = {value.channel for _, value, _ in indexed}
    if len(channels) != 1:
        raise UnsupportedConfigurationError(
            "a custom mixed slot requires one shared accepted workflow mapping"
        )
    channel = next(iter(channels))
    authored = tuple(value for _, value, _ in indexed)
    ids = tuple(identity for _, _, identity in indexed)

    if channel == "pusch":
        return _resolve_scenario_pusch_catalog_workflows(authored, ids, scenario)

    case_ids = {getattr(value, "case_id") for value in authored}
    if len(case_ids) != 1:
        raise UnsupportedConfigurationError(
            f"one {channel.upper()} slot requires one catalog case"
        )
    case_id = next(iter(case_ids))
    if channel == "prach":
        from aerial_lls.prach import resolve_gentv_case

        from ..topology.mapping import scenario_from_prach_config

        workflow = resolve_gentv_case(case_id)
        projected = tuple(scenario_from_prach_config(workflow).channels)
    elif channel == "pucch":
        from aerial_lls.pucch import resolve_gentv_case

        from ..topology.mapping import scenario_from_pucch_config

        workflow = resolve_gentv_case(case_id)
        projected = tuple(scenario_from_pucch_config(workflow).channels)
    elif channel == "srs":
        from aerial_lls.srs import resolve_gentv_case

        from ..topology.mapping import scenario_from_srs_config

        workflow = resolve_gentv_case(case_id)
        projected = tuple(scenario_from_srs_config(workflow).channels)
    else:
        raise UnsupportedConfigurationError(
            f"channel {channel!r} has no direct Scenario workflow resolver"
        )
    _validate_projection(authored, projected, label=f"{channel.upper()} TC{case_id}")
    return {identity: workflow for identity in ids}


def _simulation_topology(
    scenario: Scenario, *, required_ue_count: int | None = None
) -> SimulationTopology:
    ue_ids = tuple(dict.fromkeys(value.ue_id for value in scenario.channels))
    if required_ue_count is not None and len(ue_ids) < required_ue_count:
        if scenario.gnb is not None:
            raise UnsupportedConfigurationError(
                "explicit scenario topology has fewer UEs than the resolved workflow"
            )
        ue_ids = tuple(f"ue-{index}" for index in range(required_ue_count))
    cell_ids = tuple(dict.fromkeys(value.cell_id for value in scenario.channels))
    if len(cell_ids) != 1:
        raise UnsupportedConfigurationError(
            "direct Scenario execution currently requires one cell"
        )
    cell_id = cell_ids[0]
    if scenario.gnb is None:
        gnb_id, du_id, radio_unit_id = "gnb-0", "du-0", "ru-0"
    else:
        if scenario.du is None or len(scenario.radio_units) != 1:
            raise UnsupportedConfigurationError(
                "direct Scenario execution requires one DU and one radio unit"
            )
        gnb_id = scenario.gnb.id
        du_id = scenario.du.id
        radio_unit_id = scenario.radio_units[0].id
    bindings = _scenario_radio_link_bindings(
        scenario=scenario, ue_ids=ue_ids, cell_id=cell_id, radio_unit_id=radio_unit_id
    )
    return SimulationTopology(
        gnb_id=gnb_id,
        du_id=du_id,
        cell_id=cell_id,
        radio_unit_id=radio_unit_id,
        ue_ids=ue_ids,
        serving_relations=tuple(ServingRelation(value, cell_id) for value in ue_ids),
        radio_links=tuple(bindings),
    )


def _downlink_workflow(allocation: DlAllocation):
    """Resolve one typed DL allocation through its compact parity catalog."""

    from aerial_lls.sim.drivers.downlink import (
        DownlinkCaseWorkflow,
        downlink_slot_index,
        downlink_ue_count,
    )

    if isinstance(allocation, Ssb):
        from aerial_lls.ssb import config_manifest
    elif isinstance(allocation, Pdcch):
        from aerial_lls.pdcch import config_manifest
    elif isinstance(allocation, Pdsch):
        from aerial_lls.pdsch import config_manifest
    elif isinstance(allocation, Csirs):
        from aerial_lls.csirs import config_manifest
    else:
        raise TypeError("unsupported downlink authoring allocation")
    manifest = config_manifest(allocation.case_id)
    configuration = manifest["configuration"]
    return DownlinkCaseWorkflow(
        channel=allocation.channel,
        case_id=allocation.case_id,
        numerology=int(configuration["carrier"]["mu"]),
        ue_count=downlink_ue_count(configuration),
        slot_index=downlink_slot_index(configuration),
    )


def _run_downlink_scenario(
    scenario: Scenario,
    policy: ExecutionPolicy,
) -> RunResult:
    """Execute standalone DL allocations or one accepted DLMIX workflow."""

    from aerial_lls.sim.drivers.downlink import (
        CsirsWorkflowDriver,
        PdcchWorkflowDriver,
        PdschWorkflowDriver,
        SsbWorkflowDriver,
        resolve_downlink_slot,
    )

    if scenario.dlmix_case_id is not None:
        return _run_catalog_dlmix_scenario(scenario, policy, resolve_downlink_slot)

    if any(
        not isinstance(value, (Ssb, Pdcch, Pdsch, Csirs)) for value in scenario.channels
    ):
        raise UnsupportedConfigurationError(
            "direct Scenario execution does not mix UL, DL, and control allocations"
        )
    scheduled_allocations = tuple(
        sorted(
            enumerate(scenario.channels),
            key=lambda value: (value[1].slot_offset, value[0]),
        )
    )
    workflows = tuple(_downlink_workflow(value) for _, value in scheduled_allocations)
    required_ues = max(value.ue_count for value in workflows)
    topology = _simulation_topology(scenario, required_ue_count=required_ues)
    drivers = {
        "ssb": SsbWorkflowDriver,
        "pdcch": PdcchWorkflowDriver,
        "pdsch": PdschWorkflowDriver,
        "csirs": CsirsWorkflowDriver,
    }
    selected_drivers = tuple(
        drivers[name]() for name in dict.fromkeys(value.channel for value in workflows)
    )
    with SimulationSession(
        policy, topology=topology, channel_drivers=selected_drivers
    ) as session:
        resolved_slots = []
        for (index, allocation), workflow in zip(
            scheduled_allocations, workflows, strict=True
        ):
            slot = resolve_downlink_slot(workflow, topology=session.topology)
            identity = _allocation_id(index, allocation)
            scheduled = replace(slot.allocations[0], allocation_id=identity)
            slot = replace(
                slot,
                slot_index=allocation.slot_offset,
                allocations=(scheduled,),
            )
            resolved_slots.append(slot)
        for slot in resolved_slots:
            session.prepare_slot(slot, preflight=False)
        results = []
        for slot in resolved_slots:
            result = session.run_dl_slot(slot)
            if not isinstance(result, SlotExecutionResult):
                raise TypeError("session returned an invalid downlink result")
            results.append(result)
    return RunResult(tuple(results))


def _run_bfw_scenario(
    scenario: Scenario,
    policy: ExecutionPolicy,
) -> RunResult:
    """Execute one authored BFW operation at its explicit state boundary."""

    if len(scenario.channels) != 1 or not isinstance(scenario.channels[0], Bfw):
        raise UnsupportedConfigurationError(
            "BFW Scenario execution requires one standalone BFW operation; "
            "DLMIX owns its embedded SRS/BFW dependency graph"
        )
    from aerial_lls.bfw import (
        load_dependency_estimates,
        requires_dependency_estimates,
        resolve_gentv_case,
    )
    from aerial_lls.sim.drivers.derived import BfwWorkflowDriver

    allocation = scenario.channels[0]
    config = resolve_gentv_case(allocation.case_id)
    if allocation.dependency_tv_dir is None and requires_dependency_estimates(config):
        raise ValueError(
            f"BFW case {allocation.case_id} requires captured SRS estimates; "
            "set dependency_tv_dir"
        )
    estimates = (
        load_dependency_estimates(config, allocation.dependency_tv_dir, policy)
        if allocation.dependency_tv_dir is not None
        else None
    )
    topology = SimulationTopology.with_ues(len(config.estimate_buffers))
    with SimulationSession(
        policy,
        topology=topology,
        channel_drivers=(BfwWorkflowDriver(),),
    ) as session:
        session.prepare_channel("bfw", config, estimates, preflight=False)
        execution = session.run_bfw(config, estimates)
        accepted = execution.accepted
        start_absolute_slot = session.results.records[-1].start_absolute_slot
        end_absolute_slot = session.clock.absolute_slot
    identity = allocation.allocation_id or f"bfw-{allocation.case_id}"
    return RunResult(
        (
            SlotExecutionResult(
                slot_index=allocation.slot_offset,
                start_absolute_slot=start_absolute_slot,
                end_absolute_slot=end_absolute_slot,
                allocations=(
                    AllocationResult(
                        allocation_id=identity,
                        channel="bfw",
                        ue_id=allocation.ue_id,
                        radio_link_id=(
                            f"link-{allocation.ue_id}-{allocation.cell_id}-"
                            f"{allocation.radio_unit_id or 'ru-0'}"
                        ),
                        accepted=accepted,
                        direction="control",
                    ),
                ),
            ),
        )
    )


def _scenario_with_resolution_entities(
    scenario: Scenario,
    topology: SimulationTopology,
) -> Scenario:
    """Materialize the documented implicit single-cell topology for scheduling."""

    if scenario.radio_links:
        return scenario
    links = tuple(
        AwgnRadioLink(
            ue_id=value.ue_id,
            cell_id=value.cell_id,
            radio_unit_id=value.radio_unit_id,
            snr_db=0.0,
            seed=0,
            id=value.link_id,
        )
        for value in topology.radio_links
    )
    if scenario.gnb is not None:
        return replace(scenario, radio_links=links)
    cell = Cell(
        id=topology.cell_id,
        numerology=scenario.carrier.mu,
        physical_cell_id=scenario.carrier.n_id_cell,
        grid_size_rb=max(1, scenario.grid.n_re // 12),
    )
    gnb = Gnb(topology.gnb_id, max(1, scenario.grid.n_ant), (cell,))
    radio_unit = RadioUnit(
        topology.radio_unit_id,
        gnb.antennas,
        (cell.id,),
    )
    ues = tuple(Ue(ue_id, max(1, scenario.grid.n_ant)) for ue_id in topology.ue_ids)
    return replace(
        scenario,
        gnb=gnb,
        du=Du(
            id=topology.du_id,
            gnb_id=gnb.id,
            cell_ids=(cell.id,),
            radio_unit_ids=(radio_unit.id,),
        ),
        ues=ues,
        radio_units=(radio_unit,),
        radio_links=links,
    )


def _shared_channel_slot(
    session: SimulationSession,
    slot: ResolvedSlot,
) -> SlotExecutionResult:
    channels = {value.channel for value in slot.allocations}
    workflows = {id(value.workflow): value.workflow for value in slot.allocations}
    if len(channels) != 1 or len(workflows) != 1:
        raise UnsupportedConfigurationError(
            "shared slot execution requires one channel workflow"
        )
    channel = next(iter(channels))
    workflow = next(iter(workflows.values()))
    start = session.clock.absolute_slot
    execution = session.run_channel(channel, workflow)
    return SlotExecutionResult(
        slot_index=slot.slot_index,
        start_absolute_slot=start,
        end_absolute_slot=session.clock.absolute_slot,
        allocations=tuple(
            AllocationResult(
                allocation_id=str(value.allocation_id),
                channel=value.channel,
                ue_id=value.ue_id,
                radio_link_id=value.radio_link_id,
                accepted=execution,
                direction="ul",
            )
            for value in slot.allocations
        ),
    )


def _execute_slot(
    session: SimulationSession,
    slot: ResolvedSlot,
) -> SlotExecutionResult:
    if len(slot.allocations) > 1:
        channels = {value.channel for value in slot.allocations}
        workflows = {id(value.workflow) for value in slot.allocations}
        if len(channels) == 1 and len(workflows) == 1:
            return _shared_channel_slot(session, slot)
    result = session.run_ul_slot(slot)
    if not isinstance(result, SlotExecutionResult):
        raise TypeError("session returned an invalid slot result")
    return result


def _execute_spanning_channel(
    session: SimulationSession,
    slots: tuple[ResolvedSlot, ...],
    workflow: object,
) -> tuple[SlotExecutionResult, ...]:
    """Execute one accepted workflow whose transaction spans authored slots."""

    channels = {allocation.channel for slot in slots for allocation in slot.allocations}
    if len(channels) != 1:
        raise UnsupportedConfigurationError(
            "one spanning workflow must own one channel"
        )
    channel = next(iter(channels))
    start = session.clock.absolute_slot
    execution = session.run_channel(channel, workflow)
    if session.clock.absolute_slot != start + len(slots):
        raise RuntimeError(
            "spanning workflow clock advance does not match authored slots"
        )
    return tuple(
        SlotExecutionResult(
            slot_index=slot.slot_index,
            start_absolute_slot=start + index,
            end_absolute_slot=start + index + 1,
            allocations=tuple(
                AllocationResult(
                    allocation_id=str(allocation.allocation_id),
                    channel=allocation.channel,
                    ue_id=allocation.ue_id,
                    radio_link_id=allocation.radio_link_id,
                    accepted=execution,
                    direction="ul",
                )
                for allocation in slot.allocations
            ),
        )
        for index, slot in enumerate(slots)
    )


def _scenario_contribution_request(
    workload: ResolvedWorkload,
):
    from aerial_lls.sim.drivers.registry import ScenarioContributionRequest

    resolved = workload.resolved
    if not isinstance(resolved, ResolvedScenarioInput):
        raise TypeError("scenario execution requires a ResolvedScenarioInput")
    scenario = resolved.scenario
    supplied = dict(resolved.workflow_bindings)
    groups: dict[int, list[tuple[int, PhysicalAllocation, str]]] = {}
    for index, allocation in enumerate(scenario.channels):
        groups.setdefault(allocation.slot_offset, []).append(
            (index, allocation, _allocation_id(index, allocation))
        )
    offsets = tuple(sorted(groups))
    if len(offsets) > 1 and offsets != tuple(range(offsets[0], offsets[-1] + 1)):
        raise UnsupportedConfigurationError(
            "multi-slot Scenario offsets must be contiguous"
        )
    run_offsets = tuple(run.value for run in workload.runs)
    if any(type(offset) is not int for offset in run_offsets):
        raise UnsupportedConfigurationError(
            "resolved Scenario runs must contain integer slot offsets"
        )
    if run_offsets != offsets:
        raise UnsupportedConfigurationError(
            "resolved Scenario run schedule does not match its typed workload"
        )
    if supplied:
        missing = tuple(
            identity
            for offset in offsets
            for _, _, identity in groups[offset]
            if _lookup_workflow(supplied, slot_offset=offset, allocation_id=identity)
            is None
        )
        if missing:
            raise UnsupportedConfigurationError(
                "explicit workflow mapping is missing: " + ", ".join(missing)
            )
    return ScenarioContributionRequest(
        workload=workload,
        scenario=scenario,
        workflow_bindings=resolved.workflow_bindings,
        slot_groups=tuple((offset, tuple(groups[offset])) for offset in offsets),
    )


def _contribution_values(request):
    scenario = request.scenario
    if not isinstance(scenario, Scenario):
        raise TypeError("Scenario contribution request has an invalid scenario")
    groups = {int(offset): tuple(values) for offset, values in request.slot_groups}
    supplied = dict(request.workflow_bindings)
    return scenario, groups, supplied


def _execute_bfw_contribution(request, policy: object) -> RunResult:
    scenario, _groups, supplied = _contribution_values(request)
    if supplied:
        raise UnsupportedConfigurationError(
            "BFW authoring uses dependency_tv_dir rather than a workflow mapping"
        )
    if not isinstance(policy, ExecutionPolicy):
        raise TypeError("Scenario execution requires ExecutionPolicy")
    return _run_bfw_scenario(scenario, policy)


def _execute_downlink_contribution(request, policy: object) -> RunResult:
    scenario, _groups, supplied = _contribution_values(request)
    if supplied:
        raise UnsupportedConfigurationError(
            "typed downlink scenarios resolve their accepted workflows automatically"
        )
    if not isinstance(policy, ExecutionPolicy):
        raise TypeError("Scenario execution requires ExecutionPolicy")
    return _run_downlink_scenario(scenario, policy)


def _execute_ulmix_contribution(request, policy: object) -> RunResult:
    scenario, groups, supplied = _contribution_values(request)
    if not isinstance(policy, ExecutionPolicy):
        raise TypeError("Scenario execution requires ExecutionPolicy")
    if supplied:
        raise ValueError("ulmix_case_id and explicit workflows are mutually exclusive")
    if len(groups) != 1:
        raise UnsupportedConfigurationError(
            "one catalog ULMIX scenario occupies one authored slot"
        )
    from aerial_lls.catalogs.mixed_uplink import build_ulmix_case_config
    from aerial_lls.sim.slots.uplink import resolve_ulmix_slot

    from ..topology.mapping import scenario_from_ulmix_config

    assert scenario.ulmix_case_id is not None
    config = build_ulmix_case_config(scenario.ulmix_case_id)
    expected = scenario_from_ulmix_config(config)
    _validate_projection(
        tuple(scenario.channels),
        tuple(expected.channels),
        label=f"ULMIX TC{config.case_id}",
    )
    topology = _simulation_topology(scenario)
    with SimulationSession(policy, topology=topology) as session:
        slot = resolve_ulmix_slot(config, topology=session.topology)
        session.prepare_slot(slot, preflight=False)
        result = session.run_ul_slot(slot)
    if not isinstance(result, SlotExecutionResult):
        raise TypeError("session returned an invalid ULMIX result")
    return RunResult((result,))


def _execute_uplink_contribution(request, policy: object) -> RunResult:
    scenario, groups, supplied = _contribution_values(request)
    if not isinstance(policy, ExecutionPolicy):
        raise TypeError("Scenario execution requires ExecutionPolicy")

    catalog_workflows: dict[str, object] = {}
    if not supplied:
        indexed = tuple(value for offset in sorted(groups) for value in groups[offset])
        catalog_workflows = _catalog_workflows(scenario, indexed)  # type: ignore[arg-type]

    topology = _simulation_topology(scenario)
    resolution_scenario = _scenario_with_resolution_entities(scenario, topology)

    from aerial_lls.sim.drivers.uplink.prach import PrachWorkflowDriver
    from aerial_lls.sim.drivers.uplink.pucch import PucchWorkflowDriver
    from aerial_lls.sim.drivers.uplink.srs import SrsWorkflowDriver

    with SimulationSession(
        policy,
        topology=topology,
        channel_drivers=(
            PrachWorkflowDriver(),
            PucchWorkflowDriver(),
            SrsWorkflowDriver(),
        ),
    ) as session:
        authored_slots: list[ResolvedSlot] = []
        workflow_by_id: dict[str, object] = {}
        _resolve_scenario_authored_uplink_slots(
            groups=groups,
            supplied=supplied,
            catalog_workflows=catalog_workflows,
            scenario=scenario,
            workflow_by_id=workflow_by_id,
            resolution_scenario=resolution_scenario,
            authored_slots=authored_slots,
        )

        for slot in authored_slots:
            session.prepare_slot(slot, preflight=False)

        all_workflows = {
            id(allocation.workflow): allocation.workflow
            for slot in authored_slots
            for allocation in slot.allocations
        }
        if len(authored_slots) > 1 and len(all_workflows) == 1:
            shared = next(iter(all_workflows.values()))
            if getattr(shared, "logical_slot_count", 1) == len(authored_slots):
                resolved_slots = list(
                    _execute_spanning_channel(session, tuple(authored_slots), shared)
                )
            else:
                resolved_slots = [
                    _execute_slot(session, slot) for slot in authored_slots
                ]
        else:
            resolved_slots = [_execute_slot(session, slot) for slot in authored_slots]

    return RunResult(tuple(resolved_slots))


def _create_scenario_contribution_registry():
    from aerial_lls.sim.drivers.registry import (
        CallableScenarioContributionResolver,
        ScenarioContributionRegistry,
    )

    registry = ScenarioContributionRegistry()
    registry.register(
        CallableScenarioContributionResolver(
            "bfw",
            lambda request: (
                request.scenario.dlmix_case_id is None
                and any(isinstance(value, Bfw) for value in request.scenario.channels)
            ),
            _execute_bfw_contribution,
            priority=300,
        )
    )
    registry.register(
        CallableScenarioContributionResolver(
            "downlink",
            lambda request: (
                request.scenario.dlmix_case_id is not None
                or any(
                    isinstance(value, (Ssb, Pdcch, Pdsch, Csirs))
                    for value in request.scenario.channels
                )
            ),
            _execute_downlink_contribution,
            priority=200,
        )
    )
    registry.register(
        CallableScenarioContributionResolver(
            "ulmix",
            lambda request: request.scenario.ulmix_case_id is not None,
            _execute_ulmix_contribution,
            priority=100,
        )
    )
    registry.register(
        CallableScenarioContributionResolver(
            "uplink",
            lambda _request: True,
            _execute_uplink_contribution,
            priority=-100,
        )
    )
    return registry


_SCENARIO_CONTRIBUTION_REGISTRY = _create_scenario_contribution_registry()


def register_scenario_contribution_resolver(
    resolver: object, *, replace: bool = False
) -> None:
    """Extend Scenario resolution without editing central orchestration."""

    _SCENARIO_CONTRIBUTION_REGISTRY.register(resolver, replace=replace)


def unregister_scenario_contribution_resolver(name: str) -> None:
    """Remove a dynamically installed Scenario contribution resolver."""

    _SCENARIO_CONTRIBUTION_REGISTRY.unregister(name)


def execute_resolved_scenario(
    workload: ResolvedWorkload,
    execution_policy: ExecutionPolicy,
) -> RunResult:
    """Execute a Block-1 workload through registered contribution resolution."""

    request = _scenario_contribution_request(workload)
    resolver = _SCENARIO_CONTRIBUTION_REGISTRY.resolve(request)
    result = resolver.execute(request, execution_policy)
    if not isinstance(result, RunResult):
        raise TypeError(
            f"Scenario resolver {resolver.name!r} returned an invalid result"
        )
    return result


def run_scenario(
    scenario: Scenario,
    *,
    device: torch.device | str = "cuda:0",
    fidelity: str = "exact",
    precision: str = "fp64",
    noise_backend: str = "threefry",
    workflows: Mapping[object, object] | None = None,
) -> RunResult:
    """Resolve Block 1, then execute only its Block-2 branch."""

    selected_device = torch.device(device)
    policy = ExecutionPolicy(
        device=str(selected_device),
        fidelity=fidelity,
        precision=precision,
        noise_backend=noise_backend,
    )
    resolution = resolve_scenario_configuration(
        scenario,
        execution_policy=policy,
        workflows=workflows,
    )
    if fidelity != "exact" or precision != "fp64" or noise_backend != "threefry":
        raise UnsupportedExecutionModeError(
            "direct Scenario execution requires fidelity='exact', "
            "precision='fp64', and noise_backend='threefry'"
        )
    return execute_resolved_scenario(resolution.workload, resolution.execution_policy)


__all__ = [
    "ResolvedScenarioInput",
    "ScenarioBlock1Resolver",
    "SysParStyleScenarioConfiguration",
    "execute_resolved_scenario",
    "resolve_predefined_scenario",
    "resolve_scenario_configuration",
    "resolve_scenario_request",
    "resolve_scenario_yaml",
    "register_scenario_contribution_resolver",
    "run_scenario",
    "unregister_scenario_contribution_resolver",
]
