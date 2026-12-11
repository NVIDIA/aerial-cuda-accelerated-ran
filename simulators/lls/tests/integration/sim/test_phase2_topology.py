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

"""Phase-2 static topology schema, resolution, and registry tests."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from aerial_lls.runtime import ExecutionPolicy, WorkflowMetadata
from aerial_lls.sim import (
    SCENARIO_SCHEMA,
    CapabilityError,
    Carrier,
    CellSpec,
    ChannelAllocationSpec,
    DirectionalRadioLinkSpec,
    DuSpec,
    FronthaulAssociationSpec,
    GnbSpec,
    Grid,
    RadioUnitSpec,
    Scenario,
    ScenarioSpec,
    ServingRelationSpec,
    SimulationEntities,
    SimulationSession,
    UeSpec,
    UnsupportedChannelError,
    resolve_scenario,
    resolve_scenario_sequence,
)


def _two_site_spec() -> ScenarioSpec:
    carrier = Carrier(mu=1)
    grid = Grid()
    return ScenarioSpec(
        gnbs=(GnbSpec("gnb-a", ("du-a",)), GnbSpec("gnb-b", ("du-b",))),
        dus=(
            DuSpec(
                id="du-a", gnb_id="gnb-a", cell_ids=("cell-a",), timing_domain_id="td-a"
            ),
            DuSpec(
                id="du-b", gnb_id="gnb-b", cell_ids=("cell-b",), timing_domain_id="td-b"
            ),
        ),
        cells=(
            CellSpec(id="cell-a", du_id="du-a", carrier=carrier, grid=grid),
            CellSpec(id="cell-b", du_id="du-b", carrier=carrier, grid=grid),
        ),
        radio_units=(
            RadioUnitSpec("ru-a", 4, ("cell-a",)),
            RadioUnitSpec("ru-b", 4, ("cell-b",)),
        ),
        ues=(UeSpec("ue-a", 1), UeSpec("ue-b", 1)),
        serving_relations=(
            ServingRelationSpec("ue-a", "cell-a"),
            ServingRelationSpec("ue-b", "cell-b"),
        ),
        radio_links=tuple(
            DirectionalRadioLinkSpec(
                id=f"link-{ue_id}-{direction}",
                direction=direction,
                radio_unit_id=ru_id,
                ue_id=ue_id,
                cell_id=cell_id,
            )
            for ue_id, cell_id, ru_id in (
                ("ue-a", "cell-a", "ru-a"),
                ("ue-b", "cell-b", "ru-b"),
            )
            for direction in ("ul", "dl")
        ),
        fronthaul_associations=(
            FronthaulAssociationSpec(
                id="fh-a", du_id="du-a", radio_unit_id="ru-a", cell_id="cell-a"
            ),
            FronthaulAssociationSpec(
                id="fh-b", du_id="du-b", radio_unit_id="ru-b", cell_id="cell-b"
            ),
        ),
        allocations=(
            ChannelAllocationSpec(
                id="pusch-a",
                channel="pusch",
                direction="ul",
                cell_id="cell-a",
                ue_ids=("ue-a",),
            ),
            ChannelAllocationSpec(
                id="pdsch-b",
                channel="pdsch",
                direction="dl",
                cell_id="cell-b",
                ue_ids=("ue-b",),
            ),
        ),
    )


def test_legacy_scenario_projects_without_changing_legacy_schema() -> None:
    assert SCENARIO_SCHEMA == "lls.scenario.v2"
    with pytest.raises(UnsupportedChannelError, match="at least one"):
        Scenario(carrier=Carrier(), channels=())


def test_accepted_legacy_scenario_projects_to_target_topology() -> None:
    from aerial_lls.sim import Pusch

    legacy = Scenario(carrier=Carrier(), channels=(Pusch(),))
    spec = legacy.to_spec()
    assert spec.schema == "lls.scenario-spec.v1"
    assert spec.gnbs[0].id == "gnb-0"
    assert {value.direction for value in spec.radio_links} == {"ul", "dl"}
    assert spec.allocations[0].channel == "pusch"
    resolved = resolve_scenario(spec)
    assert resolved.entities_for_ue_index(0).du_id == "du-0"


def test_target_schema_yaml_round_trip_is_exact(tmp_path: Path) -> None:
    spec = _two_site_spec()
    path = spec.to_yaml(tmp_path / "phase2.yaml")
    assert ScenarioSpec.from_yaml(path) == spec


def test_multi_entity_topology_resolves_without_flattening() -> None:
    resolved = resolve_scenario(_two_site_spec())
    assert tuple(value.id for value in resolved.gnbs) == ("gnb-a", "gnb-b")
    assert resolved.allocations[0].du_id == "du-a"
    assert resolved.allocations[1].du_id == "du-b"
    assert resolved.allocations[1].radio_link_ids == ("link-ue-b-dl",)
    assert resolved.route("ue-b", "cell-b", "dl").du_id == "du-b"
    assert len(resolved.routes) == 4
    assert len(resolved.slot_signatures) == 2
    assert len(resolved.topology_sha256) == 64


def test_topology_resolution_sequence_and_field_provenance_are_immutable() -> None:
    spec = _two_site_spec()
    sequence = resolve_scenario_sequence(spec)
    assert sequence.authored is spec
    assert sequence.defaulted.spec is spec
    assert sequence.validated.defaulted is sequence.defaulted
    assert sequence.resolved.provenance.event("spec.gnbs[0].id").origin == "authored"
    assert sequence.resolved.provenance.event("resolved.gnbs[0].id").origin == "derived"
    with pytest.raises(FrozenInstanceError):
        sequence.resolved.topology_sha256 = "mutable"  # type: ignore[misc]


def test_topology_provenance_preserves_empty_collection_rules_and_event_order() -> None:
    spec = replace(_two_site_spec(), allocations=())
    trace = resolve_scenario(spec).provenance
    authored = trace.event("spec.allocations")
    assert (authored.origin, authored.rule, authored.inputs, authored.source) == (
        "authored",
        "scenario-spec",
        (),
        None,
    )
    derived = trace.event("resolved.allocations")
    assert (derived.origin, derived.rule, derived.inputs, derived.source) == (
        "derived",
        "resolve-empty-collection",
        ("spec",),
        None,
    )
    assert trace.event("spec.schema").source == spec.schema
    paths = tuple(event.path for event in trace.events)
    assert paths[0] == "spec.gnbs[0].id"
    assert paths[paths.index("spec.schema") + 1] == "resolved.gnbs[0].id"
    assert "resolved.schema" not in paths
    assert not any(path.startswith("resolved.provenance") for path in paths)


def test_serving_relation_validity_interval_survives_resolution() -> None:
    spec = _two_site_spec()
    first = replace(spec.serving_relations[0], valid_from_slot=4, valid_until_slot=12)
    resolved = resolve_scenario(
        replace(spec, serving_relations=(first, spec.serving_relations[1]))
    )
    relation = resolved.serving_relations[0]
    assert (relation.valid_from_slot, relation.valid_until_slot) == (4, 12)
    with pytest.raises(ValueError, match="end slot"):
        replace(first, valid_until_slot=4)


def test_phase1_execution_profile_fails_closed_on_valid_wide_topology() -> None:
    resolved = resolve_scenario(_two_site_spec())
    with pytest.raises(CapabilityError, match="gNBs=2.*DUs=2"):
        resolved.require_execution_capability()
    assert len(resolved.gnbs) == 2
    assert len(resolved.dus) == 2


def test_runtime_registry_materializes_every_resolved_owner() -> None:
    entities = SimulationEntities.from_topology(resolve_scenario(_two_site_spec()))
    assert entities.gnb("gnb-b").du_ids == ("du-b",)
    assert entities.du("du-a").radio_unit_ids == ("ru-a",)
    assert entities.cell("cell-b").fronthaul_association_ids == ("fh-b",)
    assert entities.radio_link("link-ue-b-dl").direction == "dl"
    assert entities.fronthaul_association("fh-a").cell_id == "cell-a"


def test_session_owns_wide_registry_and_route_capability_is_scoped() -> None:
    class ProbeDriver:
        channel = "prach"
        direction = "ul"

        @staticmethod
        def initial_state():
            return 0

        @staticmethod
        def reset_state(committed):
            return committed + 1

        @staticmethod
        def state_version(state):
            return state

        @staticmethod
        def metadata(_workflow):
            return WorkflowMetadata(
                channel="prach",
                kind="probe",
                logical_slot_count=1,
                numerology=1,
                ue_indices=(0,),
                case_ids=(),
            )

    resolved = resolve_scenario(_two_site_spec())
    with SimulationSession(
        ExecutionPolicy(device="cpu"),
        topology=resolved,
        channel_drivers=(ProbeDriver(),),
    ) as session:
        assert len(session.entities.gnbs) == 2
        assert len(session.entities.dus) == 2
        first = (resolved.entities_for_ue_index(0),)
        resolved.require_route_execution_capability(first, channel="prach")
        with pytest.raises(CapabilityError, match="DUs=2"):
            resolved.require_route_execution_capability(
                (
                    resolved.entities_for_ue_index(0),
                    resolved.entities_for_ue_index(1),
                ),
                channel="prach",
            )
        assert session.clock.absolute_slot == 0
        assert session.results.records == ()


@pytest.mark.gpu
def test_pdsch_routes_to_second_site_without_touching_first_site() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.sim import DownlinkCaseWorkflow, PdschWorkflowDriver

    resolved = resolve_scenario(_two_site_spec())
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    workflow = DownlinkCaseWorkflow(
        "pdsch", 3201, 1, ue_count=1, topology_ue_indices=(1,)
    )
    with SimulationSession(
        policy,
        topology=resolved,
        channel_drivers=(PdschWorkflowDriver(),),
    ) as session:
        accepted = session.run_channel("pdsch", workflow)
        assert accepted.accepted.passed
        assert session.entities.du("du-a").phy_du.invocation_count("transmit") == 0
        assert session.entities.du("du-b").phy_du.invocation_count("transmit") == 1
        assert (
            session.entities.radio_unit("ru-a").phy_ru.invocation_count("transmit") == 0
        )
        assert (
            session.entities.radio_unit("ru-b").phy_ru.invocation_count("transmit") == 1
        )
        assert session.entities.ue("ue-a").high_phy.invocation_count("receive") == 0
        assert session.entities.ue("ue-b").high_phy.invocation_count("receive") == 1


def test_allocation_requires_explicit_ru_when_shared_cell_is_ambiguous() -> None:
    base = _two_site_spec()
    unit = RadioUnitSpec("ru-a2", 4, ("cell-a",))
    extra_links = tuple(
        DirectionalRadioLinkSpec(
            id=f"link-ue-a-ru-a2-{direction}",
            direction=direction,
            radio_unit_id="ru-a2",
            ue_id="ue-a",
            cell_id="cell-a",
        )
        for direction in ("ul", "dl")
    )
    widened = replace(
        base,
        radio_units=(*base.radio_units, unit),
        radio_links=(*base.radio_links, *extra_links),
        fronthaul_associations=(
            *base.fronthaul_associations,
            FronthaulAssociationSpec(
                id="fh-a2", du_id="du-a", radio_unit_id="ru-a2", cell_id="cell-a"
            ),
        ),
    )
    with pytest.raises(ValueError, match="explicit unambiguous radio unit"):
        resolve_scenario(widened)
    selected = replace(
        widened,
        allocations=(
            replace(widened.allocations[0], radio_unit_id="ru-a2"),
            widened.allocations[1],
        ),
    )
    assert resolve_scenario(selected).allocations[0].radio_unit_id == "ru-a2"


def test_broadcast_allocation_routes_without_inventing_a_ue_link() -> None:
    base = _two_site_spec()
    broadcast = replace(
        base,
        allocations=(
            ChannelAllocationSpec(
                id="ssb-a", channel="ssb", direction="dl", cell_id="cell-a"
            ),
        ),
    )
    resolved = resolve_scenario(broadcast)
    assert resolved.allocations[0].ue_ids == ()
    assert resolved.allocations[0].radio_link_ids == ()
    assert resolved.allocations[0].radio_unit_id == "ru-a"


def test_resolver_rejects_inconsistent_ownership_reference() -> None:
    spec = _two_site_spec()
    invalid = replace(
        spec,
        cells=(replace(spec.cells[0], du_id="du-b"), spec.cells[1]),
    )
    with pytest.raises(ValueError, match="inconsistent DU ownership"):
        resolve_scenario(invalid)


def test_resolver_rejects_duplicate_cross_owner_membership() -> None:
    spec = _two_site_spec()
    invalid = replace(
        spec,
        gnbs=(spec.gnbs[0], replace(spec.gnbs[1], du_ids=("du-a", "du-b"))),
    )
    with pytest.raises(ValueError, match="exactly one gNB"):
        resolve_scenario(invalid)


def test_topology_signature_is_stable_and_complete() -> None:
    spec = _two_site_spec()
    first = resolve_scenario(spec)
    second = resolve_scenario(spec)
    changed = resolve_scenario(
        replace(
            spec,
            ues=(replace(spec.ues[0], antennas=2), spec.ues[1]),
        )
    )
    assert first.topology_sha256 == second.topology_sha256
    assert first.topology_sha256 != changed.topology_sha256
