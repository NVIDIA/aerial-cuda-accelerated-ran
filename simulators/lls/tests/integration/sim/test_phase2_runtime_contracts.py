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

"""Phase-2 runtime-owner and normalized control contract gates."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aerial_lls.runtime import EntityIds
from aerial_lls.sim.control.fapi import (
    PhyDuChannelResult,
    PhyDuResult,
    PhyFapiAdapter,
    SchedulerRuntime,
    UeGrant,
)
from aerial_lls.sim.session import SimulationTopology
from aerial_lls.sim.session.components import (
    DuFronthaulEndpointRuntime,
    LogicalFronthaulTransportRuntime,
    PhyDuRuntime,
    PhyRuRuntime,
    RadioLinkRuntime,
    RuFronthaulEndpointRuntime,
    RuntimeComponentBinding,
    RuntimeOwnerRef,
    UeHighPhyRuntime,
    UeLowPhyRuntime,
)
from aerial_lls.sim.topology.runtime_entities import SimulationEntities


class _Component:
    pass


def test_entities_expose_concrete_channel_neutral_runtime_owners() -> None:
    entities = SimulationEntities.from_topology(SimulationTopology.with_ues(1))
    assert isinstance(entities.ues[0].high_phy, UeHighPhyRuntime)
    assert isinstance(entities.ues[0].low_phy, UeLowPhyRuntime)
    assert isinstance(entities.radio_links[0].pipeline, RadioLinkRuntime)
    assert isinstance(entities.radio_units[0].phy_ru, PhyRuRuntime)
    assert isinstance(entities.radio_units[0].fronthaul, RuFronthaulEndpointRuntime)
    assert isinstance(
        entities.fronthaul_associations[0].transport,
        LogicalFronthaulTransportRuntime,
    )
    assert isinstance(entities.dus[0].fronthaul, DuFronthaulEndpointRuntime)
    assert isinstance(entities.dus[0].phy_du, PhyDuRuntime)
    assert isinstance(entities.dus[0].phy_du.fapi, PhyFapiAdapter)


def test_registry_binds_components_and_state_to_explicit_owners() -> None:
    entities = SimulationEntities.from_topology(SimulationTopology.with_ues(1))
    ids = SimulationTopology().entities_for_ue_index(0)
    components = tuple(_Component() for _ in range(8))
    bindings = tuple(
        RuntimeComponentBinding(RuntimeOwnerRef(kind, owner_id), "signature", value)
        for kind, owner_id, value in zip(
            (
                "ue-high-phy",
                "ue-low-phy",
                "radio-link",
                "phy-ru",
                "ru-fronthaul-endpoint",
                "logical-fronthaul-transport",
                "du-fronthaul-endpoint",
                "phy-du",
            ),
            (
                ids.ue_id,
                ids.ue_id,
                ids.radio_link_id,
                ids.radio_unit_id,
                ids.radio_unit_id,
                ids.fronthaul_association_id,
                ids.du_id,
                ids.du_id,
            ),
            components,
            strict=True,
        )
    )
    entities.bind_components(bindings)

    owners = (
        entities.ues[0].high_phy,
        entities.ues[0].low_phy,
        entities.radio_links[0].pipeline,
        entities.radio_units[0].phy_ru,
        entities.radio_units[0].fronthaul,
        entities.fronthaul_associations[0].transport,
        entities.dus[0].fronthaul,
        entities.dus[0].phy_du,
    )
    assert tuple(owner.resolve("signature") for owner in owners) == components
    value = torch.arange(4)
    projected = owners[0].invoke(
        "signature", components[0], "transmit", lambda tensor: tensor, value
    )
    assert projected is value
    assert owners[0].invocation_count("transmit") == 1
    owners[0].commit_state("pusch", value)
    assert owners[0].state("pusch") is value


@dataclass(frozen=True, slots=True)
class _Configuration:
    name: str


def test_mac_fapi_phy_du_translation_preserves_typed_identity_and_tensors() -> None:
    entities = EntityIds()
    configuration = _Configuration("pusch")
    payload = torch.arange(8, dtype=torch.uint8)
    control = SchedulerRuntime().schedule(
        1,
        lambda _index: UeGrant(
            allocation_id="allocation-0",
            channel="pusch",
            workflow=configuration,
            entities=entities,
            payload=payload,
            harq_process_id=3,
            redundancy_version=2,
            new_data_indicator=0,
        ),
    )
    assert control.fapi.configurations[0].configuration is configuration
    assert control.fapi.tx_data_requests[0].payload is payload

    adapter = PhyFapiAdapter()
    command = adapter.build_slot_command(control.fapi, absolute_slot=17)
    pdu = command.commands[0]
    assert pdu.configuration is configuration
    assert pdu.payload is payload
    assert (
        pdu.harq_process_id,
        pdu.redundancy_version,
        pdu.new_data_indicator,
    ) == (3, 2, 0)

    crc = torch.zeros((), dtype=torch.uint8)
    decoded = payload.clone()
    result = PhyDuResult(
        command.command_id,
        command.cell_id,
        (
            PhyDuChannelResult(
                request_id=pdu.request_id,
                channel=pdu.channel,
                entities=pdu.entities,
                crc=crc,
                rx_data=decoded,
            ),
        ),
    )
    indication_bundle = adapter.build_indication_bundle(result)
    assert indication_bundle.command_id == command.command_id
    indication = indication_bundle.indications[0]
    assert indication.crc is crc
    assert indication.rx_data is decoded
