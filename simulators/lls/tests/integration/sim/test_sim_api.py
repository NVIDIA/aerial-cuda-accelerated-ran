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

"""Public TC7201 typed-authoring contract tests."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

import aerial_lls.sim as sim
from aerial_lls.sim.topology.mapping import resolve_pusch_config
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _scenario() -> sim.Scenario:
    return sim.Scenario(
        carrier=sim.Carrier(mu=1, n_id_cell=0),
        grid=sim.Grid(n_re=3276, n_sym=14, n_ant=4, fft_size=4096),
        channels=[
            sim.Pusch(
                rnti=0,
                mcs=1,
                mcs_table=1,
                prb=range(273),
                layers=1,
                start_symbol_index=0,
                n_symbols=14,
            )
        ],
    )


def test_sim_exports_are_curated() -> None:
    assert sim.__all__ == [
        "BeamWeightState",
        "CapabilityError",
        "AllocationResult",
        "AllocationId",
        "AwgnRadioLink",
        "CdlRadioLink",
        "CellSpec",
        "ChannelAllocationSpec",
        "DefaultedScenarioIntent",
        "Carrier",
        "Cell",
        "Du",
        "DuSpec",
        "DirectionalRadioLinkSpec",
        "DlAllocationResult",
        "DlSlotResult",
        "ExecutionCapabilityProfile",
        "EagerSlotExecutor",
        "ErrorRateView",
        "EvmView",
        "FronthaulAssociationSpec",
        "FronthaulSplitProfile",
        "Grid",
        "Gnb",
        "GnbSpec",
        "ChannelRxInput",
        "ChannelStageContext",
        "ChannelStageProjector",
        "ChannelStageView",
        "ChannelTxOutput",
        "DlDuTransmit",
        "DlPduIntent",
        "DlRadioLinkOutput",
        "DlRuTransmit",
        "DlUeRxInput",
        "DownlinkSlotStages",
        "DownlinkStageView",
        "FadingState",
        "HarqSoftBufferState",
        "LLSError",
        "LEGACY_SCENARIO_SCHEMA",
        "MixedUlLink",
        "AcceptedMixedDlInput",
        "CompatibilityDlTxContribution",
        "DlRuPlanInput",
        "DlRuPlanResult",
        "MixedDlPlanInput",
        "MixedDlPlanResult",
        "MixedDlSlotPlan",
        "MixedUlPlanConfig",
        "MixedUlPlanInput",
        "MixedUlPlanResult",
        "MixedUlSlotPlan",
        "MetricView",
        "Phase1Topology",
        "PHASE1_EXECUTION_CAPABILITY",
        "PersistentReceiverState",
        "Bfw",
        "Csirs",
        "DlAllocation",
        "DownlinkAllocation",
        "Pdcch",
        "Pdsch",
        "PhysicalAllocation",
        "Prach",
        "Pucch",
        "Pusch",
        "Srs",
        "Ssb",
        "PuschResult",
        "PrachSessionState",
        "PrachWorkflowDriver",
        "SsbWorkflowDriver",
        "PdcchWorkflowDriver",
        "PdschWorkflowDriver",
        "CsirsWorkflowDriver",
        "DlMixSlotDriver",
        "PucchSessionState",
        "PucchWorkflowDriver",
        "SrsSessionState",
        "SrsWorkflowDriver",
        "BfwSessionState",
        "BfwWorkflowDriver",
        "estimate_input_from_shared_state",
        "PuschSessionState",
        "PuschWorkflowDriver",
        "PuschSlotTransaction",
        "RunResult",
        "RadioLink",
        "RadioLinkBinding",
        "RadioLinkOutput",
        "RadioLinkRuntimeState",
        "RECEIVER_ORDER",
        "RadioUnit",
        "RadioUnitSpec",
        "RadioUnitRuntimeState",
        "ResultAccumulator",
        "ResultAnalysis",
        "ResolvedSlot",
        "ResolvedAllocation",
        "ResolvedCell",
        "ResolvedDu",
        "ResolvedFronthaulAssociation",
        "ResolvedGnb",
        "ResolvedRadioLink",
        "ResolvedRoute",
        "ResolvedRadioUnit",
        "ResolvedScenario",
        "ResolvedServingRelation",
        "ResolvedUe",
        "ResolutionEvent",
        "ResolutionTrace",
        "ResolvedRunSimConfiguration",
        "RunSimAuthoredInput",
        "RunSimComponentConfiguration",
        "RunSimDefaultedIntent",
        "RunSimNormalizedIntent",
        "RunSimResolvedTopology",
        "ConfigurationDelta",
        "ResourceFootprint",
        "ResolvedAllocationDependency",
        "RuAggregate",
        "SCENARIO_SCHEMA",
        "SCENARIO_SPEC_SCHEMA",
        "Scenario",
        "ScenarioSpec",
        "ScenarioResolutionSequence",
        "ScenarioSchemaError",
        "ServingRelation",
        "ServingRelationSpec",
        "ScheduledAllocation",
        "DownlinkAllocationSpec",
        "downlink_allocation_specs",
        "SessionStateVersions",
        "SessionStateRoot",
        "SessionLifecycle",
        "SessionChannelDriver",
        "SimulationClock",
        "SimulationResultRecord",
        "SimulationSession",
        "SimulationTopology",
        "SlotResult",
        "SlotExecutionResult",
        "SlotDependencyEdge",
        "SlotDependencyGraph",
        "SlotDependencyNode",
        "SlotSpec",
        "SlotSignature",
        "SlotTransaction",
        "SlotCommitCandidate",
        "SweepAnalysis",
        "SharedSlotState",
        "SharedStateUpdate",
        "TdlRadioLink",
        "TensorView",
        "UeComposedSignal",
        "Ue",
        "UeSpec",
        "ValidatedScenarioIntent",
        "TypedUplinkSlot",
        "ChannelEstimateState",
        "UlAllocation",
        "UlAllocationResult",
        "UlSlotResult",
        "UnsupportedChannelError",
        "UnsupportedConfigurationError",
        "UnsupportedExecutionModeError",
        "analyze_result",
        "analyze_snr_sweep",
        "derived_bfw_dependency_graph",
        "downlink_dependency_graph",
        "runsim_dependency_graph",
        "run_pusch_slot",
        "resolve_ul_slot",
        "resolve_scenario",
        "resolve_scenario_sequence",
        "resolve_runsim_configuration",
        "ordered_downlink_contributions",
        "uplink_dependency_graph",
        "evm",
    ]


def test_authoring_objects_are_deeply_immutable_at_the_channel_boundary() -> None:
    scenario = _scenario()
    assert isinstance(scenario.channels, tuple)
    with pytest.raises(FrozenInstanceError):
        scenario.carrier.mu = 0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        scenario.channels[0].mcs = 2  # type: ignore[misc]


def test_tc7201_authoring_maps_to_the_frozen_semantic_configuration() -> None:
    scenario = _scenario()
    config = resolve_pusch_config(scenario.channels[0], scenario.carrier, scenario.grid)
    assert config.case_id == 7201
    assert config.coding.transport_block_size == 16136
    assert config.channel.rng_seed == 7201
    assert config.carrier.subcarriers == 3276


def test_unaccepted_configuration_fails_before_execution() -> None:
    scenario = _scenario()
    assert (
        resolve_pusch_config(
            sim.Pusch(mcs=2), scenario.carrier, scenario.grid
        ).coding.mcs_index
        == 2
    )
    with pytest.raises(sim.UnsupportedConfigurationError, match="BWP exceeds"):
        resolve_pusch_config(sim.Pusch(bwp_size=274), scenario.carrier, scenario.grid)
    result = scenario.run(device="cpu")
    assert result.pusch is not None
    assert result.pusch.tb_bits.device.type == "cpu"
    assert not bool(result.pusch.block_error)
    with pytest.raises(sim.UnsupportedExecutionModeError, match="requires fidelity"):
        scenario.run(device="cuda:0", fidelity="fast")


def test_pusch_public_fields_and_radio_link_overrides_resolve_immutably() -> None:
    authored = sim.Pusch(
        mcs=2,
        prb=range(10, 110),
        bwp_start=5,
        bwp_size=200,
        redundancy_version=2,
        scid=1,
        data_scrambling_id=17,
        dmrs_scrambling_id=19,
        dmrs_additional_position=1,
        harq_process_id=3,
        new_data_indicator=0,
        radio_unit_id="ru-0",
    )
    link = sim.AwgnRadioLink(
        ue_id="ue-0",
        cell_id="cell-0",
        radio_unit_id="ru-0",
        snr_db=12.5,
        seed=99,
    )
    resolved = resolve_pusch_config(
        authored,
        sim.Carrier(),
        sim.Grid(),
        radio_link=link,
        gnb_antennas=8,
    )
    assert resolved.coding.mcs_index == 2
    assert resolved.allocation.rb_start == 10
    assert resolved.allocation.rb_size == 100
    assert resolved.allocation.bwp_start == 5
    assert resolved.coding.redundancy_version == 2
    assert resolved.dmrs.scid == 1
    assert resolved.data_scrambling_identity == 17
    assert resolved.dmrs.scrambling_identity == 19
    assert resolved.harq_process_id == 3
    assert resolved.channel.snr_db == 12.5
    assert resolved.channel.rng_seed == 99
    assert resolved.channel.output_antennas == 8

    scenario = sim.Scenario(
        carrier=sim.Carrier(),
        channels=(authored,),
        gnb=sim.Gnb(
            "gnb-0",
            8,
            (
                sim.Cell(
                    id="cell-0", numerology=1, physical_cell_id=0, grid_size_rb=273
                ),
            ),
        ),
        du=sim.Du(
            id="du-0", gnb_id="gnb-0", cell_ids=("cell-0",), radio_unit_ids=("ru-0",)
        ),
        ues=(sim.Ue("ue-0", 4),),
        radio_units=(sim.RadioUnit("ru-0", 8, ("cell-0",)),),
        radio_links=(link,),
    )
    assert scenario.to_spec().allocations[0].radio_unit_id == "ru-0"


def test_scenario_rejects_empty_channels_and_represents_multiple_allocations() -> None:
    with pytest.raises(sim.UnsupportedChannelError, match="at least one"):
        sim.Scenario(carrier=sim.Carrier(), channels=[])
    scenario = sim.Scenario(carrier=sim.Carrier(), channels=[sim.Pusch(), sim.Pusch()])
    assert len(scenario.channels) == 2
    with pytest.raises(sim.UnsupportedConfigurationError, match="allocations overlap"):
        scenario.run(device="cpu")


def test_versioned_yaml_round_trip_is_exact(tmp_path: Path) -> None:
    scenario = _scenario()
    path = scenario.to_yaml(tmp_path / "tc7201.yaml")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert document["schema"] == "lls.scenario.v2"
    assert document["channels"][0]["prb"] == {
        "start": 0,
        "stop": 273,
        "step": 1,
    }
    assert sim.Scenario.from_yaml(path) == scenario


def test_legacy_pusch_yaml_remains_readable(tmp_path: Path) -> None:
    scenario = _scenario()
    path = scenario.to_yaml(tmp_path / "legacy-tc7201.yaml")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["schema"] = "lls.scenario.v1"
    document["channels"][0].pop("allocation_id")
    document["channels"][0].pop("slot_offset")
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    assert sim.Scenario.from_yaml(path) == scenario


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (lambda value: value.update({"unknown": 1}), "unknown scenario fields"),
        (lambda value: value.update({"schema": "lls.scenario.v3"}), "schema must be"),
        (
            lambda value: value["channels"][0].update({"unknown": 1}),
            "unknown PUSCH fields",
        ),
        (
            lambda value: value["channels"][0].update({"_channel": "csirs"}),
            "unknown CSIRS fields",
        ),
    ],
)
def test_yaml_rejects_unknown_versions_fields_and_channels(
    tmp_path: Path,
    mutation,
    error: str,
) -> None:
    path = _scenario().to_yaml(tmp_path / "tc7201.yaml")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutation(document)
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(
        (sim.ScenarioSchemaError, sim.UnsupportedChannelError), match=error
    ):
        sim.Scenario.from_yaml(path)


def test_tc7201_case_manifest_matches_the_frozen_oracle() -> None:
    manifest = ROOT / "tests/fixtures/case_manifests/tc7201_semantic_manifest.json"
    frozen = ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json"
    assert json.loads(manifest.read_text()) == json.loads(frozen.read_text())
