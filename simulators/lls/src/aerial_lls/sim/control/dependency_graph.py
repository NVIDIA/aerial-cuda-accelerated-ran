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

"""Typed eager slot dependencies shared by single and mixed workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from aerial_lls.runtime import EntityIds
from aerial_lls.sim.session.components import RuntimeOwnerRef


@dataclass(frozen=True, slots=True)
class SlotDependencyNode:
    """One owner operation in the authoritative eager slot order."""

    node_id: str
    channel: str
    operation: str
    owner: RuntimeOwnerRef | None = None
    allocation_id: str = ""

    def __post_init__(self) -> None:
        if not self.node_id or not self.channel or not self.operation:
            raise ValueError("slot dependency nodes require typed identities")


@dataclass(frozen=True, slots=True)
class SlotDependencyEdge:
    source: str
    target: str
    reason: str

    def __post_init__(self) -> None:
        if not self.source or not self.target or not self.reason:
            raise ValueError("slot dependency edges require source/target/reason")
        if self.source == self.target:
            raise ValueError("slot dependency edges must not be self-referential")


@dataclass(frozen=True, slots=True)
class SlotDependencyGraph:
    """Immutable acyclic graph for one accepted slot schedule."""

    nodes: tuple[SlotDependencyNode, ...]
    edges: tuple[SlotDependencyEdge, ...]
    schema: str = "lls.slot-dependency-graph.v1"

    def __post_init__(self) -> None:
        identities = tuple(node.node_id for node in self.nodes)
        if len(identities) != len(set(identities)):
            raise ValueError("slot dependency node identities must be unique")
        known = set(identities)
        for edge in self.edges:
            if edge.source not in known or edge.target not in known:
                raise ValueError("slot dependency edge refers to an unknown node")
        self.topological_order()

    def topological_order(self) -> tuple[SlotDependencyNode, ...]:
        """Return a stable, declaration-ordered topological schedule."""

        by_id = {node.node_id: node for node in self.nodes}
        declared = {node.node_id: index for index, node in enumerate(self.nodes)}
        incoming = {node.node_id: 0 for node in self.nodes}
        outgoing: dict[str, list[str]] = {node.node_id: [] for node in self.nodes}
        for edge in self.edges:
            incoming[edge.target] += 1
            outgoing[edge.source].append(edge.target)
        ready = sorted(
            (identity for identity, count in incoming.items() if count == 0),
            key=declared.__getitem__,
        )
        ordered: list[SlotDependencyNode] = []
        while ready:
            identity = ready.pop(0)
            ordered.append(by_id[identity])
            for target in outgoing[identity]:
                incoming[target] -= 1
                if incoming[target] == 0:
                    ready.append(target)
                    ready.sort(key=declared.__getitem__)
        if len(ordered) != len(self.nodes):
            raise ValueError("slot dependency graph must be acyclic")
        return tuple(ordered)

    def dependency_levels(self) -> tuple[tuple[SlotDependencyNode, ...], ...]:
        """Return deterministic antichains suitable for Phase-3 streams."""

        by_id = {node.node_id: node for node in self.nodes}
        declared = {node.node_id: index for index, node in enumerate(self.nodes)}
        incoming: dict[str, set[str]] = {node.node_id: set() for node in self.nodes}
        outgoing: dict[str, set[str]] = {node.node_id: set() for node in self.nodes}
        for edge in self.edges:
            incoming[edge.target].add(edge.source)
            outgoing[edge.source].add(edge.target)
        remaining = set(by_id)
        levels: list[tuple[SlotDependencyNode, ...]] = []
        while remaining:
            ready = tuple(
                sorted(
                    (identity for identity in remaining if not incoming[identity]),
                    key=declared.__getitem__,
                )
            )
            if not ready:
                raise ValueError("slot dependency graph must be acyclic")
            levels.append(tuple(by_id[identity] for identity in ready))
            for identity in ready:
                remaining.remove(identity)
                for target in outgoing[identity]:
                    incoming[target].discard(identity)
        return tuple(levels)

    def stream_assignment(self, *, max_streams: int = 4) -> tuple[tuple[str, str], ...]:
        """Assign each level round-robin without changing declaration order."""

        if max_streams < 1:
            raise ValueError("max_streams must be positive")
        return tuple(
            (node.node_id, f"slot-{index % max_streams}")
            for level in self.dependency_levels()
            for index, node in enumerate(level)
        )


class EagerSlotExecutor:
    """Reference single-stream executor for an accepted dependency graph."""

    def __init__(self, graph: SlotDependencyGraph) -> None:
        self.graph = graph
        self.schedule = graph.topological_order()

    def execute(
        self, operations: Mapping[str, Callable[[], object]]
    ) -> tuple[tuple[str, object], ...]:
        missing = tuple(
            node.node_id for node in self.schedule if node.node_id not in operations
        )
        if missing:
            raise ValueError(f"eager slot executor has no operation for {missing[0]!r}")
        return tuple(
            (node.node_id, operations[node.node_id]()) for node in self.schedule
        )


def uplink_dependency_graph(
    channel: str,
    entities: tuple[EntityIds, ...],
    *,
    allocation_ids: tuple[str, ...] = (),
) -> SlotDependencyGraph:
    """Build UE TX -> link -> shared RU/FH -> DU dependencies."""

    if not entities:
        raise ValueError("an uplink dependency graph requires scheduled entities")
    if allocation_ids and len(allocation_ids) != len(entities):
        raise ValueError("allocation identities must match scheduled entities")
    first = entities[0]
    if any(
        (value.du_id, value.radio_unit_id, value.fronthaul_association_id)
        != (first.du_id, first.radio_unit_id, first.fronthaul_association_id)
        for value in entities
    ):
        raise ValueError("one eager UL graph currently requires one RU/DU association")
    nodes: list[SlotDependencyNode] = []
    edges: list[SlotDependencyEdge] = []
    link_nodes = []
    for index, value in enumerate(entities):
        allocation = allocation_ids[index] if allocation_ids else f"{channel}-{index}"
        prefix = f"allocation:{allocation}"
        high = f"{prefix}:ue-high-phy"
        low = f"{prefix}:ue-low-phy"
        link = f"{prefix}:radio-link"
        nodes.extend(
            (
                SlotDependencyNode(
                    node_id=high,
                    channel=channel,
                    operation="transmit",
                    owner=RuntimeOwnerRef("ue-high-phy", value.ue_id),
                    allocation_id=allocation,
                ),
                SlotDependencyNode(
                    node_id=low,
                    channel=channel,
                    operation="transmit",
                    owner=RuntimeOwnerRef("ue-low-phy", value.ue_id),
                    allocation_id=allocation,
                ),
                SlotDependencyNode(
                    node_id=link,
                    channel=channel,
                    operation="propagate",
                    owner=RuntimeOwnerRef("radio-link", value.radio_link_id),
                    allocation_id=allocation,
                ),
            )
        )
        edges.extend(
            (
                SlotDependencyEdge(high, low, "UE high-PHY precedes low-PHY"),
                SlotDependencyEdge(low, link, "UE radio output precedes propagation"),
            )
        )
        link_nodes.append(link)
    shared = (
        SlotDependencyNode(
            node_id="slot:phy-ru",
            channel=channel,
            operation="receive",
            owner=RuntimeOwnerRef("phy-ru", first.radio_unit_id),
        ),
        SlotDependencyNode(
            node_id="slot:ru-fronthaul",
            channel=channel,
            operation="project",
            owner=RuntimeOwnerRef("ru-fronthaul-endpoint", first.radio_unit_id),
        ),
        SlotDependencyNode(
            node_id="slot:fronthaul-transport",
            channel=channel,
            operation="transfer",
            owner=RuntimeOwnerRef(
                "logical-fronthaul-transport", first.fronthaul_association_id
            ),
        ),
        SlotDependencyNode(
            node_id="slot:du-fronthaul",
            channel=channel,
            operation="project",
            owner=RuntimeOwnerRef("du-fronthaul-endpoint", first.du_id),
        ),
        SlotDependencyNode(
            node_id="slot:phy-du",
            channel=channel,
            operation="receive",
            owner=RuntimeOwnerRef("phy-du", first.du_id),
        ),
    )
    nodes.extend(shared)
    edges.extend(
        SlotDependencyEdge(link, shared[0].node_id, "all links feed one RU aggregate")
        for link in link_nodes
    )
    edges.extend(
        SlotDependencyEdge(source.node_id, target.node_id, reason)
        for source, target, reason in zip(
            shared[:-1],
            shared[1:],
            (
                "PHY-RU output enters the RU endpoint",
                "RU endpoint output crosses the association",
                "transport output enters the DU endpoint",
                "DU endpoint output enters PHY-DU",
            ),
            strict=True,
        )
    )
    return SlotDependencyGraph(tuple(nodes), tuple(edges))


def downlink_dependency_graph(
    channel: str,
    entities: tuple[EntityIds, ...],
) -> SlotDependencyGraph:
    """Build DU -> fronthaul -> RU -> link -> UE RX dependencies."""

    if not entities:
        raise ValueError("a downlink dependency graph requires scheduled entities")
    first = entities[0]
    if any(
        (value.du_id, value.radio_unit_id, value.fronthaul_association_id)
        != (first.du_id, first.radio_unit_id, first.fronthaul_association_id)
        for value in entities
    ):
        raise ValueError("one eager DL graph currently requires one RU/DU association")
    shared = (
        SlotDependencyNode(
            node_id="slot:phy-du",
            channel=channel,
            operation="transmit",
            owner=RuntimeOwnerRef("phy-du", first.du_id),
        ),
        SlotDependencyNode(
            node_id="slot:du-fronthaul",
            channel=channel,
            operation="project",
            owner=RuntimeOwnerRef("du-fronthaul-endpoint", first.du_id),
        ),
        SlotDependencyNode(
            node_id="slot:fronthaul-transport",
            channel=channel,
            operation="transfer",
            owner=RuntimeOwnerRef(
                "logical-fronthaul-transport", first.fronthaul_association_id
            ),
        ),
        SlotDependencyNode(
            node_id="slot:ru-fronthaul",
            channel=channel,
            operation="project",
            owner=RuntimeOwnerRef("ru-fronthaul-endpoint", first.radio_unit_id),
        ),
        SlotDependencyNode(
            node_id="slot:phy-ru",
            channel=channel,
            operation="transmit",
            owner=RuntimeOwnerRef("phy-ru", first.radio_unit_id),
        ),
    )
    nodes = list(shared)
    edges = [
        SlotDependencyEdge(source.node_id, target.node_id, reason)
        for source, target, reason in zip(
            shared[:-1],
            shared[1:],
            (
                "PHY-DU output enters the DU endpoint",
                "DU endpoint output crosses the association",
                "transport output enters the RU endpoint",
                "RU endpoint output enters PHY-RU",
            ),
            strict=True,
        )
    ]
    for index, value in enumerate(entities):
        prefix = f"ue:{index}"
        link = SlotDependencyNode(
            node_id=f"{prefix}:radio-link",
            channel=channel,
            operation="propagate",
            owner=RuntimeOwnerRef("radio-link", value.radio_link_id),
        )
        low = SlotDependencyNode(
            node_id=f"{prefix}:ue-low-phy",
            channel=channel,
            operation="receive",
            owner=RuntimeOwnerRef("ue-low-phy", value.ue_id),
        )
        high = SlotDependencyNode(
            node_id=f"{prefix}:ue-high-phy",
            channel=channel,
            operation="receive",
            owner=RuntimeOwnerRef("ue-high-phy", value.ue_id),
        )
        nodes.extend((link, low, high))
        edges.extend(
            (
                SlotDependencyEdge(
                    shared[-1].node_id,
                    link.node_id,
                    "PHY-RU transmission enters the directional radio link",
                ),
                SlotDependencyEdge(
                    link.node_id,
                    low.node_id,
                    "propagation precedes UE low-PHY reception",
                ),
                SlotDependencyEdge(
                    low.node_id,
                    high.node_id,
                    "UE low-PHY precedes high-PHY reception",
                ),
            )
        )
    return SlotDependencyGraph(tuple(nodes), tuple(edges))


def _prefixed_graph(graph: SlotDependencyGraph, prefix: str) -> SlotDependencyGraph:
    identities = {node.node_id: f"{prefix}:{node.node_id}" for node in graph.nodes}
    return SlotDependencyGraph(
        tuple(
            SlotDependencyNode(
                node_id=identities[node.node_id],
                channel=node.channel,
                operation=node.operation,
                owner=node.owner,
                allocation_id=node.allocation_id,
            )
            for node in graph.nodes
        ),
        tuple(
            SlotDependencyEdge(
                identities[edge.source], identities[edge.target], edge.reason
            )
            for edge in graph.edges
        ),
    )


def runsim_dependency_graph(
    entities: tuple[EntityIds, ...],
) -> SlotDependencyGraph:
    """Represent RUNSIM's accepted UL-then-DL slot ordering."""

    uplink = _prefixed_graph(uplink_dependency_graph("runsim", entities), "ul")
    downlink = _prefixed_graph(downlink_dependency_graph("runsim", entities), "dl")
    return SlotDependencyGraph(
        (*uplink.nodes, *downlink.nodes),
        (
            *uplink.edges,
            SlotDependencyEdge(
                "ul:slot:phy-du",
                "dl:slot:phy-du",
                "accepted RUNSIM slot processes UL before DL",
            ),
            *downlink.edges,
        ),
    )


def derived_bfw_dependency_graph(
    entities: tuple[EntityIds, ...],
) -> SlotDependencyGraph:
    """Represent committed SRS estimate state feeding DU/RU-owned BFW."""

    if not entities:
        raise ValueError("BFW dependency graph requires estimate owners")
    du_id = entities[0].du_id
    source = SlotDependencyNode(
        "state:srs-estimates", "srs", "read-committed-estimates"
    )
    solve = SlotDependencyNode(
        node_id="slot:phy-du-bfw",
        channel="bfw",
        operation="derive-beam-weights",
        owner=RuntimeOwnerRef("phy-du", du_id),
    )
    return SlotDependencyGraph(
        (source, solve),
        (
            SlotDependencyEdge(
                source.node_id, solve.node_id, "SRS estimates precede BFW derivation"
            ),
        ),
    )


__all__ = [
    "EagerSlotExecutor",
    "SlotDependencyEdge",
    "SlotDependencyGraph",
    "SlotDependencyNode",
    "derived_bfw_dependency_graph",
    "downlink_dependency_graph",
    "runsim_dependency_graph",
    "uplink_dependency_graph",
]
