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

"""Typed immutable RUNSIM resolution and explicit runtime-state projection."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np

from aerial_lls.catalogs.mixed_uplink.model import (
    UlMixCaseConfig,
    build_ulmix_case_from_syspar,
)
from aerial_lls.interop.matlab.declarative_snapshot import (
    decode_declarative_snapshot,
    encode_declarative_snapshot,
)
from aerial_lls.prach import PrachRequest
from aerial_lls.pucch import PucchRequest
from aerial_lls.pusch import PuschRequest
from aerial_lls.runtime import (
    AuthoredSourceKind,
    AuthoredTestCase,
    Block1Provenance,
    Block1SourceKind,
    EntityIds,
    ExecutionPolicy,
    NamedResolutionRule,
    ObservationKind,
    ObservationSpec,
    ResolvedRunSpec,
    ResolvedTestCase,
    ResolvedWorkload,
    ResolveResult,
    TestCaseIdentity,
    TestConfiguration,
)
from aerial_lls.sim.configuration.convert_csi2 import (
    convert_CSI2_prms_from_FAPI_02_to_04,
)
from aerial_lls.sim.configuration.resetAlloc import resetAlloc
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view
from aerial_lls.sim.configuration.updateAlloc import updateAlloc
from aerial_lls.sim.configuration.updateCarrier import updateCarrier
from aerial_lls.sim.configuration.updategNB import updategNB
from aerial_lls.sim.configuration.updateUE import updateUE
from aerial_lls.sim.topology.config import Carrier, Grid
from aerial_lls.sim.topology.model import (
    CellSpec,
    ChannelAllocationSpec,
    DirectionalRadioLinkSpec,
    DuSpec,
    FronthaulAssociationSpec,
    GnbSpec,
    RadioUnitSpec,
    ResolvedScenario,
    ScenarioSpec,
    ServingRelationSpec,
    UeSpec,
    resolve_scenario,
)
from aerial_lls.sim.topology.provenance import ResolutionEvent, ResolutionTrace
from aerial_lls.srs import SrsRequest


@dataclass(frozen=True, slots=True)
class TypedUplinkSlot:
    """Frozen native requests projected from one resolved RUNSIM slot."""

    mixed: UlMixCaseConfig
    prach: PrachRequest | None
    pucch: PucchRequest | None
    pusch: tuple[PuschRequest, ...]
    srs: SrsRequest | None


@dataclass(frozen=True, slots=True)
class ConfigurationDelta:
    """Reference-required dynamic configuration changes for one absolute slot."""

    absolute_slot: int
    frame: int
    subframe: int
    slot_in_subframe: int
    direction: Literal["ul", "dl"]

    def __post_init__(self) -> None:
        if (
            min(self.absolute_slot, self.frame, self.subframe, self.slot_in_subframe)
            < 0
        ):
            raise ValueError("RUNSIM configuration-delta time must be nonnegative")
        if self.direction not in ("ul", "dl"):
            raise ValueError("RUNSIM configuration-delta direction must be ul or dl")


@dataclass(frozen=True, slots=True)
class RunSimAuthoredInput:
    """Authored RUNSIM source before reference defaults are applied."""

    source: str
    mode: str
    field_paths: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class RunSimDefaultedIntent:
    """Reference-defaulted input identified without embedding runtime state."""

    authored: RunSimAuthoredInput
    configuration_sha256: str


@dataclass(frozen=True, slots=True)
class RunSimNormalizedIntent:
    """Normalized runtime state plus explicit execution cardinalities."""

    defaulted: RunSimDefaultedIntent
    ue_count: int
    numerology: int
    logical_slot_count: int


@dataclass(frozen=True, slots=True)
class RunSimResolvedTopology:
    """Topology phase output consumed by the simulation session."""

    normalized: RunSimNormalizedIntent
    topology: ResolvedScenario


@dataclass(frozen=True, slots=True)
class RunSimSystemConfiguration:
    """Resolved timing and execution cardinalities."""

    frame_count: int
    subframes_per_frame: int
    slots_per_subframe: int
    slots_to_run: int
    ue_count: int
    interfering_ue_count: int
    time_domain: bool
    uplink_downlink_cosim: bool


@dataclass(frozen=True, slots=True)
class RunSimMacConfiguration:
    """Resolved MAC-visible channel allocation for one authored system."""

    enabled_channels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RunSimPhyDuConfiguration:
    """Resolved high-PHY DU dimensions and channel ownership."""

    receive_antennas: int
    transmit_antennas: int
    enabled_channels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RunSimPhyRuConfiguration:
    """Resolved low-PHY RU carrier/grid dimensions."""

    fft_size: int
    resource_elements: int
    symbols_per_slot: int
    receive_ports: int
    transmit_ports: int


@dataclass(frozen=True, slots=True)
class RunSimUePhyConfiguration:
    """Resolved UE-PHY identities and antenna dimensions."""

    ue_ids: tuple[str, ...]
    antennas: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RunSimRadioLinkConfiguration:
    """Resolved numerical parameters for one directional radio link."""

    ue_id: str
    direction: Literal["ul", "dl"]
    model: str
    snr_db: float
    cfo_hz: float
    delay_seconds: float
    gain: float


@dataclass(frozen=True, slots=True)
class RunSimRfConfiguration:
    """Immutable RF parameter inventory retained at the resolver boundary."""

    parameters: tuple[tuple[str, object], ...]


@dataclass(frozen=True, slots=True)
class RunSimArtifactPolicyConfiguration:
    """Resolved GenTV and capture policy, separate from PHY configuration."""

    gentv_enabled: bool
    ue_artifacts_enabled: bool
    cuphy_enabled: bool
    fapi_enabled: bool
    tv_name: str
    slot_indices: tuple[int, ...]
    capture_enabled: bool
    capture_name: str
    capture_compressed: bool


@dataclass(frozen=True, slots=True)
class ResolvedRunSimObservation:
    """Block-3 policy resolved separately from numerical configuration."""

    spec: ObservationSpec
    artifact_policies: tuple[RunSimArtifactPolicyConfiguration, ...]


@dataclass(frozen=True, slots=True)
class RunSimApplicationConfiguration:
    """Source metadata retained beside the immutable RUNSIM workload."""

    source: str
    authored_paths: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("RUNSIM Block-1 source must not be empty")


@dataclass(frozen=True, slots=True)
class RunSimSlotSpec:
    """One resolved logical RUNSIM slot consumed by ``SlotExecutor``."""

    ordinal: int
    frame: int
    subframe: int
    slot_in_subframe: int

    def __post_init__(self) -> None:
        if min(self.ordinal, self.frame, self.subframe, self.slot_in_subframe) < 0:
            raise ValueError("RUNSIM slot coordinates must be non-negative")


@dataclass(frozen=True, slots=True)
class RunSimComponentConfiguration:
    """Immutable MAC/FAPI/PHY-facing inventory derived before execution."""

    system: RunSimSystemConfiguration
    mac: tuple[RunSimMacConfiguration, ...]
    phy_du: RunSimPhyDuConfiguration
    phy_ru: RunSimPhyRuConfiguration
    ue_phy: RunSimUePhyConfiguration
    radio_links: tuple[RunSimRadioLinkConfiguration, ...]
    rf: RunSimRfConfiguration
    channels: tuple[str, ...]
    uplink_slots: tuple[TypedUplinkSlot | None, ...]


@dataclass(frozen=True, slots=True)
class RunSimRuntimeBlueprint:
    """Safe immutable data blueprint for a private RUNSIM transaction.

    The blueprint contains JSON data only.  Materialization cannot import or
    execute code, unlike the former pickle-backed state snapshot.
    """

    payload: bytes
    schema: str = "lls.runsim-runtime-blueprint.v1"

    def materialize(self) -> "RunSimRuntimeState":
        document = json.loads(self.payload)
        if document.get("schema") != self.schema:
            raise ValueError("RUNSIM runtime blueprint schema mismatch")
        return RunSimRuntimeState(
            system=decode_declarative_snapshot(document["system"]),
            schedule=decode_declarative_snapshot(document["schedule"]),
        )


@dataclass(frozen=True, slots=True)
class ResolvedRunSimConfiguration:
    """Complete immutable input contract for one RUNSIM workflow."""

    topology_phase: RunSimResolvedTopology
    components: RunSimComponentConfiguration
    runtime_blueprint: RunSimRuntimeBlueprint
    signature_sha256: str
    provenance: ResolutionTrace
    schema: str = "lls.resolved-runsim.v1"

    @property
    def topology(self) -> ResolvedScenario:
        return self.topology_phase.topology

    @property
    def ue_count(self) -> int:
        return self.topology_phase.normalized.ue_count

    @property
    def numerology(self) -> int:
        return self.topology_phase.normalized.numerology

    @property
    def logical_slot_count(self) -> int:
        return self.topology_phase.normalized.logical_slot_count

    @property
    def slots(self) -> tuple[RunSimSlotSpec, ...]:
        """Compile the resolved campaign into common logical-slot inputs."""

        system = self.components.system
        per_frame = system.subframes_per_frame * system.slots_per_subframe
        return tuple(
            RunSimSlotSpec(
                ordinal=ordinal,
                frame=ordinal // per_frame,
                subframe=(ordinal % per_frame) // system.slots_per_subframe,
                slot_in_subframe=ordinal % system.slots_per_subframe,
            )
            for ordinal in range(self.logical_slot_count)
        )

    def materialize_runtime(self) -> "RunSimRuntimeState":
        return self.runtime_blueprint.materialize()

    @property
    def resolved_test_case(self) -> ResolvedTestCase[RunSimComponentConfiguration]:
        """Expose document-driven RUNSIM through the common semantic identity."""

        authored = self.topology_phase.normalized.defaulted.authored
        identity = TestCaseIdentity(
            family="runsim",
            authored_key=self.signature_sha256,
            legacy_case_id=None,
            authored_source=authored.source,
            authored_digest=(
                self.topology_phase.normalized.defaulted.configuration_sha256
            ),
        )
        envelope = AuthoredTestCase(
            identity,
            {
                "source": authored.source,
                "mode": authored.mode,
                "field_paths": authored.field_paths,
            },
            source_kind=AuthoredSourceKind.DOCUMENT,
        )
        rules = tuple(
            NamedResolutionRule(name, kind, "aerial_lls.sim.runsim.configuration")
            for name, kind in (
                ("reference-defaults", "defaults"),
                ("authored-document-fields", "row"),
                ("runtime-normalization", "override"),
                ("topology-and-component-derivation", "derivation"),
                ("resolved-blueprint-validation", "validation"),
            )
        )
        return envelope.resolve(
            self.components,
            resolver="lls.runsim.resolve-semantic-document",
            rules=rules,
        )


@dataclass(slots=True)
class RunSimRuntimeState:
    """Mutable state instantiated once from an immutable resolved configuration."""

    system: Any
    schedule: list[Any] | None = None

    def apply_ue_delta(self, system: Any, user: Any, index: int) -> Any:
        return updateUE(system, user, index)

    def apply_gnb_delta(self, system: Any, gnb: Any) -> Any:
        return updategNB(system, gnb)

    def resolve_slot_system(
        self,
        item: Any,
        field: str,
        control: Any,
        tv_name: str,
        suffix: str,
    ) -> Any:
        """Materialize one scheduled slot through the configuration owner."""

        if field not in item:
            return resetAlloc(None, control.N_UE)
        system = deepcopy(item[field])
        slot_indices = deepcopy(system.SimCtrl.genTV.slotIdx)
        control.genTV.slotIdx = slot_indices
        control.genTV.TVname = f"{tv_name}_{suffix}"
        system.SimCtrl = deepcopy(control)
        system = updateAlloc(system)
        control.results = deepcopy(system.SimCtrl.results)
        return system

    def resolve_uplink(
        self,
        system: Any,
        delta: ConfigurationDelta,
        *,
        legacy_csi2_metadata_conversion: bool,
    ) -> TypedUplinkSlot:
        _apply_delta_time(system, delta)
        return typed_uplink_slot(
            system,
            legacy_csi2_metadata_conversion=legacy_csi2_metadata_conversion,
        )


def typed_uplink_slot(
    system: Any,
    *,
    legacy_csi2_metadata_conversion: bool = True,
) -> TypedUplinkSlot:
    """Consume resolved state once and expose channel-owned request contracts."""

    mixed = build_ulmix_case_from_syspar(
        system,
        legacy_csi2_metadata_conversion=legacy_csi2_metadata_conversion,
    )

    def entities(index: int) -> EntityIds:
        return EntityIds(ue_id=f"ue-{index}")

    return TypedUplinkSlot(
        mixed=mixed,
        prach=(
            PrachRequest(
                mixed.prach,
                tuple(entities(index) for index in range(mixed.prach.ue_count)),
            )
            if mixed.prach is not None
            else None
        ),
        pucch=(
            PucchRequest(
                mixed.pucch,
                tuple(entities(pdu.ue_index) for pdu in mixed.pucch.pdus),
            )
            if mixed.pucch is not None
            else None
        ),
        pusch=tuple(
            PuschRequest(config, entities=entities(config.ue_index))
            for config in mixed.pusch
        ),
        srs=(
            SrsRequest(
                mixed.srs,
                tuple(
                    entities(pdu.ue_index)
                    for pdu in mixed.srs.pdus[: mixed.srs.ue_count]
                ),
            )
            if mixed.srs is not None
            else None
        ),
    )


def uses_legacy_csi2_metadata(system: Any, *, multi_slot: bool) -> bool:
    """Resolve the reference CSI2 conversion boundary during ingestion."""

    if not multi_slot:
        return True

    def has_parameter(value: Any) -> bool:
        if isinstance(value, (list, tuple)):
            return any(has_parameter(item) for item in value)
        return bool(int(value))

    return any(
        has_parameter(getattr(pdu, "calcCsi2Size_nPart1Prms", ()))
        for pdu in getattr(system, "pusch", ())
    )


def resolve_runsim_configuration(
    configuration: Any,
    *,
    source: str,
    authored_paths: tuple[tuple[str, ...], ...] = (),
) -> ResolvedRunSimConfiguration:
    """Resolve authored/defaulted RUNSIM state into one immutable contract."""

    authored = RunSimAuthoredInput(
        source=source,
        mode="multi-slot" if isinstance(configuration, list) else "single-slot",
        field_paths=authored_paths,
    )
    # Output destinations are a Block-3 concern. Preserve any path that is
    # genuinely used as a numerical dependency, then replace the TV sink root
    # before deriving the numerical signature and immutable runtime blueprint.
    candidate = _numerical_configuration(configuration)
    schedule = candidate if isinstance(candidate, list) else None
    system = _first_scheduled_system(schedule) if schedule is not None else candidate
    # These are configuration-resolution operations. Perform them once before
    # the numerical executor receives its typed mutable runtime state.
    system = deepcopy(system) if schedule is not None else system
    system.carrier = updateCarrier(system.carrier, system.SimCtrl)
    system = updateAlloc(system)
    system = convert_CSI2_prms_from_FAPI_02_to_04(system)
    signature = _configuration_signature(candidate)
    blueprint_payload = json.dumps(
        {
            "schema": "lls.runsim-runtime-blueprint.v1",
            "system": encode_declarative_snapshot(system),
            "schedule": encode_declarative_snapshot(schedule),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    defaulted = RunSimDefaultedIntent(
        authored=authored,
        configuration_sha256=signature,
    )
    ue_count = _ue_count(configuration)
    numerology = int(system.carrier.mu)
    logical_slot_count = _logical_slot_count(system, schedule)
    normalized = RunSimNormalizedIntent(
        defaulted=defaulted,
        ue_count=ue_count,
        numerology=numerology,
        logical_slot_count=logical_slot_count,
    )
    topology = _resolve_runsim_topology(system, ue_count)
    topology_phase = RunSimResolvedTopology(normalized, topology)
    uplink_slots = _resolve_initial_uplink_slots(configuration)
    channels = tuple(
        name
        for name in (
            "ssb",
            "pdcch",
            "pdsch",
            "csirs",
            "prach",
            "pucch",
            "pusch",
            "srs",
            "bfw",
        )
        if any(
            _allocation_enabled(value, name) for value in _source_systems(configuration)
        )
    )
    components = _resolve_component_configuration(
        system,
        configuration,
        ue_count=ue_count,
        channels=channels,
        uplink_slots=uplink_slots,
    )
    trace_events: list[ResolutionEvent] = [
        ResolutionEvent("runsim.source", "authored", "runsim-entry", source=source),
        ResolutionEvent(
            path="runsim.normalized",
            origin="normalized",
            rule="carrier-allocation-csi2-resolution",
            inputs=("runsim.source",),
        ),
        ResolutionEvent(
            path="runsim.topology",
            origin="derived",
            rule="resolve-runsim-topology",
            inputs=("runsim.normalized",),
        ),
        ResolutionEvent(
            path="runsim.signature_sha256",
            origin="derived",
            rule="canonical-configuration-sha256",
            inputs=("runsim.normalized",),
        ),
    ]
    trace_events.extend(
        _configuration_provenance(configuration, authored_paths, source=source)
    )
    trace_events.extend(_component_provenance(components))
    trace = ResolutionTrace(tuple(trace_events))
    return ResolvedRunSimConfiguration(
        topology_phase=topology_phase,
        components=components,
        runtime_blueprint=RunSimRuntimeBlueprint(blueprint_payload),
        signature_sha256=signature,
        provenance=trace,
    )


def resolve_runsim_observation(configuration: Any) -> ResolvedRunSimObservation:
    """Resolve RUNSIM artifact selection and destinations for Block 3."""

    systems = _source_systems(configuration)
    policies = tuple(_artifact_policy(value.SimCtrl) for value in systems)
    roots = tuple(
        dict.fromkeys(
            str(getattr(value.SimCtrl.genTV, "tvDirName", ".")) for value in systems
        )
    )
    if len(roots) != 1:
        raise ValueError("one RUNSIM campaign requires one Block-3 output root")
    enabled = any(value.gentv_enabled for value in policies)
    spec = ObservationSpec(
        kinds=((ObservationKind.TEST_VECTOR,) if enabled else ()),
        output_root=Path(roots[0]),
        host_materialize=True,
    )
    return ResolvedRunSimObservation(spec, policies)


def resolve_runsim_workload(
    configuration: Any,
    *,
    execution_policy: ExecutionPolicy,
    source: str,
    source_kind: Block1SourceKind,
    authored_paths: tuple[tuple[str, ...], ...] = (),
) -> ResolveResult:
    """Finalize compatibility input into the common Block-1 boundary values."""

    if not isinstance(execution_policy, ExecutionPolicy):
        raise TypeError("RUNSIM Block 1 requires ExecutionPolicy")
    observation = resolve_runsim_observation(configuration)
    resolved = resolve_runsim_configuration(
        configuration, source=source, authored_paths=authored_paths
    )
    application = RunSimApplicationConfiguration(source, authored_paths)
    test = TestConfiguration(resolved.components, application)
    workload = ResolvedWorkload(
        configuration=test,
        runs=tuple(
            ResolvedRunSpec(f"slot-{slot.ordinal}", slot) for slot in resolved.slots
        ),
        resolved=resolved,
        fingerprint=resolved.signature_sha256,
        provenance=Block1Provenance(source_kind, source),
    )
    return ResolveResult(workload, execution_policy, observation.spec)


def _numerical_configuration(configuration: Any) -> Any:
    candidate = deepcopy(configuration)
    for system in _source_systems(candidate):
        gen_tv = system.SimCtrl.genTV
        output_root = str(getattr(gen_tv, "tvDirName", "."))
        bfw = getattr(system, "bfw", ())
        if (
            bfw
            and "srsTv" in bfw[0]
            and getattr(gen_tv, "bfwDependencyTvDir", None) is None
        ):
            # Combined BFW reads already materialized SRS estimates. Once that
            # fallback path is made explicit it is an input dependency, not an
            # output destination, and correctly remains in plan identity.
            gen_tv.bfwDependencyTvDir = output_root
        gen_tv.tvDirName = "."
    return candidate


def _logical_slot_count(system: Any, schedule: list[Any] | None) -> int:
    """Preserve the legacy RUNSIM campaign-loop cardinality.

    A multi-slot document owns one explicitly resolved system per logical slot.
    A single-system document instead uses ``N_slot_run`` as an optional early
    stop within the first frame.  Zero means run the complete configured frame
    range.  This mirrors the former nested frame/subframe/slot loop exactly,
    so moving loop ownership to ``SlotExecutor`` cannot change RNG progression
    before a selected TV slot is observed.
    """

    if schedule is not None:
        if not schedule:
            raise ValueError("RUNSIM multi-slot schedule must not be empty")
        return len(schedule)

    control = system.SimCtrl
    carrier = system.carrier
    frame_count = int(control.N_frame)
    slots_per_frame = int(carrier.N_subframe) * int(carrier.N_slot_subframe_mu)
    full_campaign = frame_count * slots_per_frame
    slots_to_run = int(control.N_slot_run)
    if frame_count < 1 or slots_per_frame < 1:
        raise ValueError("RUNSIM frame and slot cardinalities must be positive")
    if slots_to_run < 0:
        raise ValueError("RUNSIM N_slot_run must be non-negative")
    if 0 < slots_to_run <= slots_per_frame:
        return slots_to_run
    return full_campaign


def _first_scheduled_system(schedule: list[Any]) -> Any:
    for slot in schedule:
        for field in ("SysParDl", "SysParUl"):
            if field in slot:
                return slot[field]
    raise ValueError("RUNSIM schedule contains no resolved configuration")


def _source_systems(configuration: Any) -> tuple[Any, ...]:
    if not isinstance(configuration, list):
        return (configuration,)
    return tuple(
        slot[field]
        for slot in configuration
        for field in ("SysParDl", "SysParUl")
        if field in slot
    )


def _ue_count(configuration: Any) -> int:
    return max(int(value.SimCtrl.N_UE) for value in _source_systems(configuration))


def _allocation_enabled(system: Any, name: str) -> bool:
    return bool(int(getattr(system.testAlloc, name, 0)))


def _resolve_initial_uplink_slots(
    configuration: Any,
) -> tuple[TypedUplinkSlot | None, ...]:
    multi_slot = isinstance(configuration, list)
    values: list[TypedUplinkSlot | None] = []
    for system in _source_systems(configuration):
        values.append(
            typed_uplink_slot(
                system,
                legacy_csi2_metadata_conversion=uses_legacy_csi2_metadata(
                    system, multi_slot=multi_slot
                ),
            )
            if bool(int(getattr(system.testAlloc, "ul", 0)))
            else None
        )
    return tuple(values)


def _resolve_runsim_topology(system: Any, ue_count: int) -> ResolvedScenario:
    carrier = Carrier(
        mu=int(system.carrier.mu),
        n_id_cell=int(getattr(system.carrier, "N_ID_CELL", 0)),
        n_slot_frame=int(
            getattr(
                system.carrier,
                "N_slot_frame_mu",
                10 * 2 ** int(system.carrier.mu),
            )
        ),
        sfn=int(getattr(system.carrier, "SFN_start", 0)),
    )
    grid = Grid(
        n_re=int(system.carrier.N_sc),
        n_sym=int(system.carrier.N_symb_slot),
        n_ant=max(
            int(getattr(system.carrier, "numRxPort", 1)),
            int(getattr(system.carrier, "numTxPort", 1)),
        ),
        fft_size=int(system.carrier.Nfft),
        cyclic_prefix=(
            "extended"
            if getattr(system.carrier, "CpType", 0) in (1, "extended", "Extended")
            else "normal"
        ),
    )
    ue_ids = tuple(f"ue-{index}" for index in range(ue_count))
    links = tuple(
        DirectionalRadioLinkSpec(
            id=f"runsim-link-{ue_id}-{direction}",
            direction=direction,
            radio_unit_id="ru-0",
            ue_id=ue_id,
            cell_id="cell-0",
        )
        for ue_id in ue_ids
        for direction in ("ul", "dl")
    )
    directions = {
        "ssb": "dl",
        "pdcch": "dl",
        "pdsch": "dl",
        "csirs": "dl",
        "prach": "ul",
        "pucch": "ul",
        "pusch": "ul",
        "srs": "ul",
        "bfw": "control",
    }
    allocations = tuple(
        ChannelAllocationSpec(
            id=f"runsim-{name}",
            channel=name,
            direction=direction,
            cell_id="cell-0",
            ue_ids=ue_ids,
            radio_unit_id="ru-0",
        )
        for name, direction in directions.items()
        if _allocation_enabled(system, name)
    )
    spec = ScenarioSpec(
        gnbs=(GnbSpec("gnb-0", ("du-0",)),),
        dus=(DuSpec("du-0", "gnb-0", ("cell-0",)),),
        cells=(CellSpec(id="cell-0", du_id="du-0", carrier=carrier, grid=grid),),
        radio_units=(RadioUnitSpec("ru-0", grid.n_ant, ("cell-0",)),),
        ues=tuple(UeSpec(value, 1) for value in ue_ids),
        serving_relations=tuple(
            ServingRelationSpec(value, "cell-0") for value in ue_ids
        ),
        radio_links=links,
        fronthaul_associations=(
            FronthaulAssociationSpec(
                id="fh-du-0-ru-0-cell-0",
                du_id="du-0",
                radio_unit_id="ru-0",
                cell_id="cell-0",
            ),
        ),
        allocations=allocations,
    )
    return resolve_scenario(spec)


def _configuration_signature(configuration: Any) -> str:
    views = tuple(syspar_yaml_view(value) for value in _source_systems(configuration))
    canonical = _canonical(views)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _runsim_child_field_path(parent_path: str, key: Any) -> str:
    """Append a field key without adding a leading dot at a relative document root."""
    return f"{parent_path}.{key}" if parent_path else str(key)


def _document_children(value: Any, path: str):
    """Enumerate canonical child paths without owning leaf collection or recursion."""
    if isinstance(value, Mapping):
        return (
            (item, _runsim_child_field_path(path, key))
            for key, item in sorted(value.items())
        )
    return ((item, f"{path}[{index}]") for index, item in enumerate(value))


def document_leaf_paths(document: Any) -> tuple[str, ...]:
    """Return canonical leaf paths explicitly present in one authored YAML."""

    paths: list[str] = []

    def visit(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            empty = not value
        elif isinstance(value, (tuple, list, np.ndarray)):
            empty = len(value) == 0
        else:
            paths.append(path)
            return
        if empty:
            paths.append(path)
        for item, child_path in _document_children(value, path):
            visit(item, child_path)

    visit(document, "")
    return tuple(path for path in paths if path)


def _runsim_field_resolution_event(
    path: str, relative: str, authored: frozenset[str], source: str
) -> ResolutionEvent:
    """Build the existing authored/defaulted event for one YAML-visible RUNSIM field."""
    return ResolutionEvent(
        path=path,
        origin="authored" if relative in authored else "defaulted",
        rule="yaml-overlay" if relative in authored else "lls-reference-default",
        inputs=("runsim.source",),
        source=source if relative in authored else None,
    )


def _configuration_provenance(
    configuration: Any, authored_paths: tuple[tuple[str, ...], ...], *, source: str
) -> tuple[ResolutionEvent, ...]:
    events: list[ResolutionEvent] = []
    systems = _source_systems(configuration)
    paths_by_system = tuple((frozenset(value) for value in authored_paths))

    def visit(value: Any, path: str, relative: str, authored: frozenset[str]) -> None:
        if isinstance(value, Mapping):
            if not value:
                events.append(
                    _runsim_field_resolution_event(
                        path=path, relative=relative, authored=authored, source=source
                    )
                )
            for key, item in sorted(value.items()):
                child_relative = _runsim_child_field_path(relative, key)
                visit(
                    value=item,
                    path=f"{path}.{key}",
                    relative=child_relative,
                    authored=authored,
                )
            return
        if isinstance(value, (tuple, list)):
            if not value:
                events.append(
                    _runsim_field_resolution_event(
                        path=path, relative=relative, authored=authored, source=source
                    )
                )
            for index, item in enumerate(value):
                visit(
                    value=item,
                    path=f"{path}[{index}]",
                    relative=f"{relative}[{index}]",
                    authored=authored,
                )
            return
        events.append(
            _runsim_field_resolution_event(
                path=path, relative=relative, authored=authored, source=source
            )
        )

    for index, system in enumerate(systems):
        authored = (
            paths_by_system[index] if index < len(paths_by_system) else frozenset()
        )
        visit(
            value=syspar_yaml_view(system),
            path=f"runsim.configuration[{index}]",
            relative="",
            authored=authored,
        )
    return tuple(events)


def _component_provenance(
    components: RunSimComponentConfiguration,
) -> tuple[ResolutionEvent, ...]:
    events: list[ResolutionEvent] = []

    def visit(value: Any, path: str) -> None:
        if is_dataclass(value) and not isinstance(value, type):
            for field in fields(value):
                visit(getattr(value, field.name), f"{path}.{field.name}")
            return
        if isinstance(value, tuple):
            if not value:
                events.append(
                    ResolutionEvent(
                        path=path,
                        origin="normalized",
                        rule="resolve-empty-component",
                        inputs=("runsim.normalized",),
                    )
                )
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
            return
        events.append(
            ResolutionEvent(
                path=path,
                origin="normalized",
                rule="resolve-component-configuration",
                inputs=("runsim.normalized",),
            )
        )

    visit(components, "runsim.components")
    return tuple(events)


def _resolve_component_configuration(
    system: Any,
    configuration: Any,
    *,
    ue_count: int,
    channels: tuple[str, ...],
    uplink_slots: tuple[TypedUplinkSlot | None, ...],
) -> RunSimComponentConfiguration:
    control = system.SimCtrl
    carrier = system.carrier
    system_configuration = RunSimSystemConfiguration(
        frame_count=int(control.N_frame),
        subframes_per_frame=int(carrier.N_subframe),
        slots_per_subframe=int(carrier.N_slot_subframe_mu),
        slots_to_run=int(control.N_slot_run),
        ue_count=ue_count,
        interfering_ue_count=int(control.N_Interfering_UE_UL),
        time_domain=bool(control.timeDomainSim),
        uplink_downlink_cosim=bool(control.enableUlDlCoSim),
    )
    mac = tuple(
        RunSimMacConfiguration(
            tuple(
                name
                for name in (
                    "ssb",
                    "pdcch",
                    "pdsch",
                    "csirs",
                    "prach",
                    "pucch",
                    "pusch",
                    "srs",
                    "bfw",
                )
                if _allocation_enabled(value, name)
            )
        )
        for value in _source_systems(configuration)
    )
    phy_du = RunSimPhyDuConfiguration(
        receive_antennas=int(carrier.Nant_gNB),
        transmit_antennas=int(carrier.Nant_gNB),
        enabled_channels=channels,
    )
    phy_ru = RunSimPhyRuConfiguration(
        fft_size=int(carrier.Nfft),
        resource_elements=int(carrier.N_sc),
        symbols_per_slot=int(carrier.N_symb_slot),
        receive_ports=int(carrier.numRxPort),
        transmit_ports=int(carrier.numTxPort),
    )
    raw_antennas = getattr(carrier, "Nant_UE", 1)
    if isinstance(raw_antennas, (tuple, list, np.ndarray)):
        antenna_values = tuple(
            int(value) for value in np.asarray(raw_antennas).reshape(-1)
        )
    else:
        antenna_values = (int(raw_antennas),) * ue_count
    if len(antenna_values) == 1 and ue_count > 1:
        antenna_values *= ue_count
    ue_phy = RunSimUePhyConfiguration(
        tuple(f"ue-{index}" for index in range(ue_count)), antenna_values[:ue_count]
    )
    radio_links: list[RunSimRadioLinkConfiguration] = []
    channel_values = tuple(getattr(system, "Chan", ()))
    for index in range(ue_count):
        value = channel_values[min(index, len(channel_values) - 1)]
        for direction in ("ul", "dl"):
            radio_links.append(
                RunSimRadioLinkConfiguration(
                    ue_id=f"ue-{index}",
                    direction=direction,
                    model=str(getattr(value, "type", "AWGN")),
                    snr_db=float(getattr(value, "SNR", 0.0)),
                    cfo_hz=float(getattr(value, "CFO", 0.0)),
                    delay_seconds=float(getattr(value, "delay", 0.0)),
                    gain=float(getattr(value, "gain", 1.0)),
                )
            )
    rf = RunSimRfConfiguration(
        tuple(
            (str(key), _freeze_value(value))
            for key, value in sorted(getattr(system, "RF", {}).items())
        )
    )
    return RunSimComponentConfiguration(
        system=system_configuration,
        mac=mac,
        phy_du=phy_du,
        phy_ru=phy_ru,
        ue_phy=ue_phy,
        radio_links=tuple(radio_links),
        rf=rf,
        channels=channels,
        uplink_slots=uplink_slots,
    )


def _artifact_policy(control: Any) -> RunSimArtifactPolicyConfiguration:
    gentv = control.genTV
    capture = control.capSamp
    tv_name_value = getattr(gentv, "TVname", "")
    capture_name_value = getattr(capture, "fileName", "")
    return RunSimArtifactPolicyConfiguration(
        gentv_enabled=bool(gentv.enable),
        ue_artifacts_enabled=bool(getattr(gentv, "enableUE", 0)),
        cuphy_enabled=bool(getattr(gentv, "cuPHY", 0)),
        fapi_enabled=bool(getattr(gentv, "FAPI", 0)),
        tv_name=(
            "" if isinstance(tv_name_value, (tuple, list)) else str(tv_name_value)
        ),
        slot_indices=tuple(
            int(value) for value in np.asarray(gentv.slotIdx).reshape(-1)
        ),
        capture_enabled=bool(capture.enable),
        capture_name=(
            ""
            if isinstance(capture_name_value, (tuple, list))
            else str(capture_name_value)
        ),
        capture_compressed=bool(capture.isComp),
    )


def _freeze_value(value: Any) -> object:
    if value is None or isinstance(value, (bool, int, float, complex, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return tuple(_freeze_value(item) for item in value.tolist())
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _freeze_value(item)) for key, item in sorted(value.items())
        )
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_value(item) for item in value)
    raise TypeError(f"unsupported frozen RUNSIM value: {type(value).__name__}")


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        return {"float": float(value).hex()}
    if isinstance(value, (complex, np.complexfloating)):
        return {"complex": (float(value.real).hex(), float(value.imag).hex())}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return {
            "dtype": str(value.dtype),
            "shape": tuple(int(item) for item in value.shape),
            "values": _canonical(value.tolist()),
        }
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    raise TypeError(f"unsupported RUNSIM signature value: {type(value).__name__}")


def _apply_delta_time(system: Any, delta: ConfigurationDelta) -> None:
    carrier = system.carrier
    carrier.idxFrame = delta.frame
    carrier.idxSubframe = delta.subframe
    carrier.idxSlot = delta.slot_in_subframe
    carrier.idxSlotInFrame = delta.absolute_slot % int(carrier.N_slot_frame_mu)


__all__ = [
    "ConfigurationDelta",
    "ResolvedRunSimConfiguration",
    "ResolvedRunSimObservation",
    "RunSimApplicationConfiguration",
    "RunSimAuthoredInput",
    "RunSimArtifactPolicyConfiguration",
    "RunSimComponentConfiguration",
    "RunSimDefaultedIntent",
    "RunSimMacConfiguration",
    "RunSimNormalizedIntent",
    "RunSimPhyDuConfiguration",
    "RunSimPhyRuConfiguration",
    "RunSimRadioLinkConfiguration",
    "RunSimResolvedTopology",
    "RunSimRfConfiguration",
    "RunSimRuntimeState",
    "RunSimRuntimeBlueprint",
    "RunSimSlotSpec",
    "RunSimSystemConfiguration",
    "RunSimUePhyConfiguration",
    "TypedUplinkSlot",
    "document_leaf_paths",
    "resolve_runsim_configuration",
    "resolve_runsim_observation",
    "resolve_runsim_workload",
    "typed_uplink_slot",
    "uses_legacy_csi2_metadata",
]
