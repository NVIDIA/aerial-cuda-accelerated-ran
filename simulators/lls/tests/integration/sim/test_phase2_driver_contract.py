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

"""Typed driver, owner-binding, and eager dependency-graph contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from aerial_lls.runtime import (
    DownlinkOwnerComponents,
    EntityIds,
    ExecutionPolicy,
    UplinkOwnerComponents,
    WorkflowMetadata,
)
from aerial_lls.sim import (
    EagerSlotExecutor,
    SessionChannelDriver,
    SimulationEntities,
    SimulationSession,
    SimulationTopology,
    SlotDependencyEdge,
    SlotDependencyGraph,
    SlotDependencyNode,
    derived_bfw_dependency_graph,
    downlink_dependency_graph,
    uplink_dependency_graph,
)


class _ContractProbeDriver(SessionChannelDriver):
    channel = "probe"
    direction = "ul"

    @staticmethod
    def metadata(workflow: object) -> WorkflowMetadata:
        del workflow
        return WorkflowMetadata(
            channel="probe",
            kind="single",
            logical_slot_count=1,
            numerology=1,
            ue_indices=(0, 1),
            case_ids=(42,),
        )

    @staticmethod
    def create_request(workflow, payload, entities_for_ue):
        del workflow, payload
        return tuple(entities_for_ue(index) for index in (0, 1))


def _entities() -> tuple[EntityIds, ...]:
    topology = SimulationTopology.with_ues(2)
    return tuple(topology.entities_for_ue_index(index) for index in range(2))


def test_production_driver_contract_builds_normalized_command_and_result() -> None:
    driver = _ContractProbeDriver()
    values = _entities()
    control = driver.create_slot_control(object(), None, values.__getitem__)
    assert control is not None
    assert tuple(value.channel for value in control.requests) == ("probe", "probe")
    registry = SimulationEntities.from_topology(SimulationTopology.with_ues(2))
    command = registry.du("du-0").phy_du.fapi.build_slot_command(
        control.fapi, absolute_slot=3
    )
    result = driver.phy_result_from_control(control, command, object(), object())
    assert result is not None
    assert tuple(value.request_id for value in result.results) == tuple(
        value.request_id for value in control.requests
    )


def test_ul_owner_components_bind_and_execute_through_concrete_entities() -> None:
    driver = _ContractProbeDriver()
    components = UplinkOwnerComponents.create(2)
    prepared = SimpleNamespace(
        plan=SimpleNamespace(owner_components=components),
        signature=SimpleNamespace(cache_key="probe-signature"),
    )
    values = _entities()
    bindings = driver.component_bindings(prepared, values)
    assert len(bindings) == 11
    registry = SimulationEntities.from_topology(SimulationTopology.with_ues(2))
    registry.bind_components(bindings)
    marker = object()
    assert components.project(marker) is marker
    assert registry.ue("ue-0").high_phy.invocation_count("transmit") == 1
    assert registry.ue("ue-1").low_phy.invocation_count("transmit") == 1
    assert (
        registry.radio_link("link-ue-1-cell-0-ru-0").pipeline.invocation_count(
            "propagate"
        )
        == 1
    )
    assert registry.radio_unit("ru-0").phy_ru.invocation_count("receive") == 1
    assert registry.du("du-0").phy_du.invocation_count("receive") == 1


def test_eager_ul_graph_orders_all_links_before_shared_ru_and_du() -> None:
    graph = uplink_dependency_graph("pucch", _entities())
    order = tuple(node.node_id for node in graph.topological_order())
    ru = order.index("slot:phy-ru")
    du = order.index("slot:phy-du")
    assert all(
        order.index(f"allocation:pucch-{index}:radio-link") < ru for index in range(2)
    )
    assert ru < order.index("slot:ru-fronthaul") < du
    operations = {node.node_id: lambda: None for node in graph.nodes}
    assert (
        tuple(identity for identity, _ in EagerSlotExecutor(graph).execute(operations))
        == order
    )


def test_dl_owner_components_bind_in_network_to_ue_direction() -> None:
    driver = _ContractProbeDriver()
    driver.direction = "dl"
    components = DownlinkOwnerComponents.create(2)
    prepared = SimpleNamespace(
        plan=SimpleNamespace(owner_components=components),
        signature=SimpleNamespace(cache_key="dl-probe-signature"),
    )
    values = _entities()
    bindings = driver.component_bindings(prepared, values)
    assert len(bindings) == 11
    registry = SimulationEntities.from_topology(SimulationTopology.with_ues(2))
    registry.bind_components(bindings)
    marker = object()
    assert components.phy_du.run("transmit", lambda: marker) is marker
    assert components.project_network_grid(marker) is marker
    assert components.project_ue_receive(1, marker) is marker
    assert registry.du("du-0").phy_du.invocation_count("transmit") == 1
    assert registry.radio_unit("ru-0").phy_ru.invocation_count("transmit") == 1
    assert (
        registry.radio_link("link-ue-1-cell-0-ru-0").pipeline.invocation_count(
            "propagate"
        )
        == 1
    )
    assert registry.ue("ue-1").high_phy.invocation_count("receive") == 1


def test_eager_dl_graph_orders_network_before_all_ue_receivers() -> None:
    graph = downlink_dependency_graph("pdsch", _entities())
    order = tuple(node.node_id for node in graph.topological_order())
    phy_du = order.index("slot:phy-du")
    phy_ru = order.index("slot:phy-ru")
    assert phy_du < order.index("slot:du-fronthaul") < phy_ru
    assert all(
        phy_ru
        < order.index(f"ue:{index}:radio-link")
        < order.index(f"ue:{index}:ue-low-phy")
        < order.index(f"ue:{index}:ue-high-phy")
        for index in range(2)
    )


def test_bfw_graph_requires_srs_estimates_before_du_solve() -> None:
    graph = derived_bfw_dependency_graph(_entities())
    assert tuple(node.node_id for node in graph.topological_order()) == (
        "state:srs-estimates",
        "slot:phy-du-bfw",
    )


def test_dependency_graph_rejects_cycles() -> None:
    nodes = (
        SlotDependencyNode("a", "probe", "a"),
        SlotDependencyNode("b", "probe", "b"),
    )
    with pytest.raises(ValueError, match="acyclic"):
        SlotDependencyGraph(
            nodes,
            (
                SlotDependencyEdge("a", "b", "forward"),
                SlotDependencyEdge("b", "a", "backward"),
            ),
        )


@pytest.mark.gpu
def test_single_ul_channels_and_bfw_enter_concrete_runtime_owners() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.bfw import resolve_gentv_case as resolve_bfw
    from aerial_lls.prach import resolve_gentv_case as resolve_prach
    from aerial_lls.pucch import resolve_gentv_case as resolve_pucch
    from aerial_lls.sim import (
        BfwWorkflowDriver,
        PrachWorkflowDriver,
        PucchWorkflowDriver,
        SrsWorkflowDriver,
    )
    from aerial_lls.srs import resolve_gentv_case as resolve_srs

    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    rows = (
        ("prach", resolve_prach(5001), PrachWorkflowDriver()),
        ("pucch", resolve_pucch(6001), PucchWorkflowDriver()),
        ("srs", resolve_srs(8001), SrsWorkflowDriver()),
        ("bfw", resolve_bfw(9000), BfwWorkflowDriver()),
    )
    for channel, config, driver in rows:
        ue_count = len(config.estimate_buffers) if channel == "bfw" else config.ue_count
        with SimulationSession(
            policy,
            ue_count=ue_count,
            channel_drivers=(driver,),
        ) as session:
            session.run_channel(channel, config)
            assert session.last_slot_dependency_graph is not None
            assert session.entities.du("du-0").phy_du.invocation_count("receive") == 1
            if channel != "bfw":
                assert (
                    session.entities.radio_unit("ru-0").phy_ru.invocation_count(
                        "receive"
                    )
                    == 1
                )
