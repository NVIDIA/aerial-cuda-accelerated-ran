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

"""Pre-ULMIX authoring, link ownership, and slot-transaction contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from aerial_lls.prach.catalogs.gentv import prach_gentv_case
from aerial_lls.pucch.catalogs.gentv import pucch_gentv_case
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim import (
    AwgnRadioLink,
    Carrier,
    Cell,
    ChannelTxOutput,
    Du,
    Gnb,
    Grid,
    MixedUlLink,
    MixedUlPlanConfig,
    MixedUlPlanInput,
    MixedUlSlotPlan,
    Prach,
    PrachWorkflowDriver,
    Pucch,
    PucchWorkflowDriver,
    Pusch,
    RadioUnit,
    ResolvedSlot,
    ResourceFootprint,
    Scenario,
    SimulationSession,
    SlotSpec,
    Ue,
    UnsupportedConfigurationError,
    resolve_ul_slot,
)
from aerial_lls.sim.slots.uplink_plan import _apply_flat_channel_batch


def _scenario(*channels: Pusch | Prach | Pucch) -> Scenario:
    cell = Cell(id="cell-0", numerology=1, physical_cell_id=0, grid_size_rb=273)
    return Scenario(
        carrier=Carrier(mu=1, n_id_cell=0),
        grid=Grid(n_re=3276, n_sym=14, n_ant=4, fft_size=4096),
        channels=channels,
        gnb=Gnb(id="gnb-0", antennas=4, cells=(cell,)),
        du=Du(
            id="du-0",
            gnb_id="gnb-0",
            cell_ids=(cell.id,),
            radio_unit_ids=("ru-0",),
        ),
        ues=(Ue(id="ue-0", antennas=1),),
        radio_units=(RadioUnit(id="ru-0", antennas=4, cell_ids=(cell.id,)),),
        radio_links=(
            AwgnRadioLink(
                ue_id="ue-0",
                cell_id=cell.id,
                radio_unit_id="ru-0",
                snr_db=20.0,
                seed=1,
            ),
        ),
    )


def test_one_ue_can_author_pusch_and_prach_in_one_slot_and_yaml(
    tmp_path: Path,
) -> None:
    scenario = _scenario(
        Pusch(allocation_id="pusch-0"),
        Prach(allocation_id="prach-0"),
    )
    assert {allocation.channel for allocation in scenario.channels} == {
        "pusch",
        "prach",
    }
    assert len(scenario.radio_links) == 1
    path = scenario.to_yaml(tmp_path / "mixed-ul.yaml")
    assert Scenario.from_yaml(path) == scenario


def test_radio_link_identity_is_unique_per_ue_cell_ru_relationship() -> None:
    scenario = _scenario(Pusch())
    duplicate = AwgnRadioLink(
        ue_id="ue-0",
        cell_id="cell-0",
        radio_unit_id="ru-0",
        snr_db=10.0,
        seed=2,
        id="other-link",
    )
    with pytest.raises(ValueError, match="exactly one link"):
        Scenario(
            carrier=scenario.carrier,
            grid=scenario.grid,
            channels=scenario.channels,
            gnb=scenario.gnb,
            ues=scenario.ues,
            radio_units=scenario.radio_units,
            radio_links=(*scenario.radio_links, duplicate),
        )


def test_du_scope_is_meaningful_and_must_match_gnb_cells_and_radio_units() -> None:
    scenario = _scenario(Pusch())
    assert scenario.du is not None
    assert scenario.du.cell_ids == ("cell-0",)
    with pytest.raises(ValueError, match="radio-unit scope"):
        replace(
            scenario,
            du=replace(scenario.du, radio_unit_ids=("ru-other",)),
        )


def test_slot_resolution_binds_allocation_to_unique_wireless_link() -> None:
    scenario = _scenario(Pusch(allocation_id="pusch-0"))
    workflow = object()
    resolved = resolve_ul_slot(
        scenario,
        workflows={"pusch-0": workflow},
        slot=SlotSpec(scenario.channels, slot_index=7),
    )
    allocation = resolved.allocations[0]
    assert resolved.slot_index == 7
    assert allocation.workflow is workflow
    assert allocation.radio_link_id == "link-ue-0-cell-0-ru-0"
    assert allocation.footprint == ResourceFootprint(
        domain="regular_grid",
        slot_offset=0,
        start_symbol=0,
        symbol_count=14,
        prb_start=0,
        prb_count=273,
    )


def test_slot_resolution_rejects_ambiguous_radio_unit_link() -> None:
    scenario = _scenario(Pusch(allocation_id="pusch-0"))
    ambiguous = replace(
        scenario,
        du=replace(
            scenario.du,
            radio_unit_ids=("ru-0", "ru-1"),
        ),
        radio_units=(
            *scenario.radio_units,
            RadioUnit(id="ru-1", antennas=4, cell_ids=("cell-0",)),
        ),
        radio_links=(
            *scenario.radio_links,
            AwgnRadioLink(
                id="link-ue-0-cell-0-ru-1",
                ue_id="ue-0",
                cell_id="cell-0",
                radio_unit_id="ru-1",
                snr_db=20.0,
                seed=1,
            ),
        ),
    )
    with pytest.raises(
        UnsupportedConfigurationError,
        match="cannot select between multiple radio units",
    ):
        resolve_ul_slot(
            ambiguous,
            workflows={"pusch-0": object()},
        )


def test_slot_resolution_rejects_same_ue_regular_grid_collision() -> None:
    scenario = _scenario(
        Pusch(allocation_id="left", prb=range(0, 20)),
        Pusch(allocation_id="right", prb=range(10, 30)),
    )
    with pytest.raises(UnsupportedConfigurationError, match="overlap"):
        resolve_ul_slot(
            scenario,
            workflows={"left": object(), "right": object()},
        )


def test_mixed_execution_fails_before_clock_rng_or_results_change() -> None:
    policy = ExecutionPolicy(device="cpu")
    with SimulationSession(policy) as session:
        before = session.state_versions
        first = ResolvedSlot.single(
            allocation_id="pusch-0",
            channel="pusch",
            workflow=object(),
            numerology=0,
        ).allocations[0]
        second = ResolvedSlot.single(
            allocation_id="prach-0",
            channel="prach",
            workflow=object(),
            numerology=0,
        ).allocations[0]
        mixed = ResolvedSlot(0, 0, (first, second))
        with pytest.raises(NotImplementedError, match="mixed UL"):
            session.run_ul_slot(mixed)
        assert session.state_versions == before
        assert session.results.records == ()


def test_slot_execution_rejects_link_identity_before_state_change() -> None:
    policy = ExecutionPolicy(device="cpu")
    with SimulationSession(policy) as session:
        before = session.state_versions
        slot = ResolvedSlot.single(
            allocation_id="pusch-0",
            channel="pusch",
            workflow=object(),
            numerology=0,
            radio_link_id="wrong-link",
        )
        with pytest.raises(ValueError, match="does not match"):
            session.run_ul_slot(slot)
        assert session.state_versions == before


def test_stage_products_preserve_device_backed_tensors() -> None:
    grid = torch.zeros((12, 14, 1), dtype=torch.complex64)
    product = ChannelTxOutput(
        allocation_id="pusch-0",
        channel="pusch",
        ue_id="ue-0",
        regular_grid=grid,
    )
    assert product.regular_grid is grid


def test_prach_catalog_projects_shared_entities_and_links() -> None:
    scenario = prach_gentv_case(5001).scenario
    assert isinstance(scenario, Scenario)
    assert scenario.gnb is not None
    assert len(scenario.ues) == 1
    assert len(scenario.radio_units) == 1
    assert len(scenario.radio_links) == 1
    assert all(isinstance(value, Prach) for value in scenario.channels)


def test_pucch_catalog_projects_shared_entities_and_links() -> None:
    scenario = pucch_gentv_case(6700).scenario
    assert isinstance(scenario, Scenario)
    assert scenario.gnb is not None
    assert len(scenario.ues) == 4
    assert len(scenario.radio_units) == 1
    assert len(scenario.radio_links) == 4
    assert all(isinstance(value, Pucch) for value in scenario.channels)


@pytest.mark.gpu
def test_run_ul_slot_matches_direct_pusch_and_prach_execution() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )

    pusch = pusch_gentv_case(7201).configs[0]
    with SimulationSession(policy) as direct_session:
        direct_pusch = direct_session.run_pusch(pusch)
    with SimulationSession(policy) as slot_session:
        pusch_slot_result = slot_session.run_ul_slot(
            ResolvedSlot.single(
                allocation_id="pusch-0",
                channel="pusch",
                workflow=pusch,
                numerology=pusch.carrier.numerology,
            )
        )
        slot_pusch = pusch_slot_result.allocations[0].accepted
    assert torch.equal(
        direct_pusch.accepted.raw_receive_grid,
        slot_pusch.accepted.raw_receive_grid,
    )
    assert torch.equal(
        direct_pusch.accepted.rng_final_offset,
        slot_pusch.accepted.rng_final_offset,
    )
    assert pusch_slot_result.allocations[0].stages is not None
    assert (
        pusch_slot_result.allocations[0].stages.tx_outputs[0].regular_grid
        is slot_pusch.accepted.transmit.resource_grid
    )

    prach = prach_gentv_case(5001).config
    with SimulationSession(
        policy, channel_drivers=(PrachWorkflowDriver(),)
    ) as direct_session:
        direct_prach = direct_session.run_channel("prach", prach)
    with SimulationSession(
        policy, channel_drivers=(PrachWorkflowDriver(),)
    ) as slot_session:
        prach_slot_result = slot_session.run_ul_slot(
            ResolvedSlot.single(
                allocation_id="prach-0",
                channel="prach",
                workflow=prach,
                numerology=prach.carrier.numerology,
            )
        )
        slot_prach = prach_slot_result.allocations[0].accepted
    assert torch.equal(
        direct_prach.accepted.raw_receive_samples,
        slot_prach.accepted.raw_receive_samples,
    )
    assert torch.equal(
        direct_prach.accepted.rng_final_offset,
        slot_prach.accepted.rng_final_offset,
    )
    assert prach_slot_result.allocations[0].stages is not None
    assert (
        prach_slot_result.allocations[0].stages.ru_aggregate.time_waveform
        is slot_prach.accepted.raw_receive_samples
    )

    pucch = pucch_gentv_case(6001).config
    with SimulationSession(
        policy,
        ue_count=pucch.ue_count,
        channel_drivers=(PucchWorkflowDriver(),),
    ) as direct_session:
        direct_pucch = direct_session.run_channel("pucch", pucch)
    with SimulationSession(
        policy,
        ue_count=pucch.ue_count,
        channel_drivers=(PucchWorkflowDriver(),),
    ) as slot_session:
        pucch_slot_result = slot_session.run_ul_slot(
            ResolvedSlot.single(
                allocation_id="pucch-0",
                channel="pucch",
                workflow=pucch,
                numerology=pucch.carrier.numerology,
            )
        )
        slot_pucch = pucch_slot_result.allocations[0].accepted
    assert torch.equal(
        direct_pucch.accepted.detector_input,
        slot_pucch.accepted.detector_input,
    )
    assert torch.equal(
        direct_pucch.accepted.rng_final_offset,
        slot_pucch.accepted.rng_final_offset,
    )
    assert pucch_slot_result.allocations[0].stages is not None
    assert (
        pucch_slot_result.allocations[0].stages.rx_inputs[0].regular_grid
        is slot_pucch.accepted.detector_input
    )


def test_mixed_plan_contract_rejects_duplicate_allocations() -> None:
    matrix = torch.ones((1, 1), dtype=torch.complex128)
    with pytest.raises(ValueError, match="unique"):
        MixedUlPlanConfig(
            case_id=1,
            allocation_channels=(("same", "pucch"), ("same", "pusch")),
            links=(
                MixedUlLink(
                    link_id="link-0", ue_id="ue-0", radio_unit_id="ru-0", matrix=matrix
                ),
            ),
            snr_db=40.0,
            receive_rng_seed=1,
            receive_rng_offset=0,
        )


def test_flat_channel_batch_preserves_per_link_spatial_order() -> None:
    grids = [
        torch.complex(
            torch.arange(24, dtype=torch.float64).reshape(3, 2, 4) + offset,
            torch.arange(24, dtype=torch.float64).reshape(3, 2, 4) - offset,
        )
        for offset in (0.0, 2.0, 5.0)
    ]
    matrices = [
        torch.complex(
            torch.arange(12, dtype=torch.float64).reshape(4, 3) + offset,
            torch.arange(12, dtype=torch.float64).reshape(4, 3) - offset,
        )
        for offset in (1.0, 3.0, 7.0)
    ]
    gains = [0.5, 1.0, 1.5]
    actual = _apply_flat_channel_batch(grids, matrices, gains)
    expected = []
    for grid, matrix, gain in zip(grids, matrices, gains):
        value = grid[..., :1] * matrix[:1, :]
        for layer in range(1, matrix.shape[0]):
            value = value + grid[..., layer : layer + 1] * matrix[layer : layer + 1, :]
        expected.append(value * gain)
    for batched, individual in zip(actual, expected):
        torch.testing.assert_close(batched, individual, rtol=0, atol=0)


def test_flat_channel_batch_chunking_preserves_exact_results(monkeypatch) -> None:
    grids = [
        torch.complex(
            torch.arange(24, dtype=torch.float64).reshape(3, 2, 4) + offset,
            torch.arange(24, dtype=torch.float64).reshape(3, 2, 4) - offset,
        )
        for offset in range(5)
    ]
    matrices = [
        torch.complex(
            torch.arange(12, dtype=torch.float64).reshape(4, 3) + offset,
            torch.arange(12, dtype=torch.float64).reshape(4, 3) - offset,
        )
        for offset in range(5)
    ]
    gains = [0.5, 0.75, 1.0, 1.25, 1.5]
    unchunked = _apply_flat_channel_batch(grids, matrices, gains)
    projected_bytes_per_link = (
        grids[0][..., :1].numel() * matrices[0].shape[1] * grids[0].element_size()
    )
    monkeypatch.setattr(
        "aerial_lls.sim.slots.uplink_plan._FLAT_CHANNEL_BATCH_MAX_PROJECTED_BYTES",
        2 * projected_bytes_per_link,
    )
    chunked = _apply_flat_channel_batch(grids, matrices, gains)

    assert len(chunked) == len(unchunked)
    for actual, expected in zip(chunked, unchunked):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_mixed_plan_composes_per_ue_before_one_shared_noise() -> None:
    device = torch.device("cuda:0")
    matrix = torch.ones((1, 2), dtype=torch.complex128, device=device)
    config = MixedUlPlanConfig(
        case_id=1,
        allocation_channels=(("pucch-0", "pucch"), ("pusch-0", "pusch")),
        links=(
            MixedUlLink(
                link_id="link-0", ue_id="ue-0", radio_unit_id="ru-0", matrix=matrix
            ),
        ),
        snr_db=40.0,
        receive_rng_seed=1,
        receive_rng_offset=0,
    )
    policy = ExecutionPolicy(device=device, precision="fp64", noise_backend="threefry")
    plan = MixedUlSlotPlan(config, policy)
    grid = torch.ones((12, 14, 1), dtype=torch.complex128, device=device)
    try:
        result = plan.run(
            MixedUlPlanInput(
                (
                    ChannelTxOutput("pucch-0", "pucch", "ue-0", regular_grid=grid),
                    ChannelTxOutput("pusch-0", "pusch", "ue-0", regular_grid=grid),
                )
            )
        )
    finally:
        plan.close()
    assert torch.equal(result.ue_signals[0].regular_grid, 2 * grid)
    assert torch.equal(
        result.ru_aggregate.clean_regular_grid,
        torch.full((12, 14, 2), 2 + 0j, dtype=torch.complex128, device=device),
    )
    assert [value.channel for value in result.rx_inputs] == ["pucch", "pusch"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_mixed_plan_donor_order_overwrites_regular_grid() -> None:
    device = torch.device("cuda:0")
    matrix = torch.ones((1, 1), dtype=torch.complex128, device=device)
    config = MixedUlPlanConfig(
        case_id=1,
        allocation_channels=(("pucch-0", "pucch"), ("pusch-0", "pusch")),
        links=(
            MixedUlLink(
                link_id="link-0", ue_id="ue-0", radio_unit_id="ru-0", matrix=matrix
            ),
        ),
        snr_db=40.0,
        receive_rng_seed=1,
        receive_rng_offset=0,
        regular_grid_overwrite_order=("pucch", "pusch"),
    )
    policy = ExecutionPolicy(device=device, precision="fp64", noise_backend="threefry")
    plan = MixedUlSlotPlan(config, policy)
    pucch = torch.ones((12, 14, 1), dtype=torch.complex128, device=device)
    pusch = torch.zeros_like(pucch)
    pusch[0, 0, 0] = 2
    try:
        result = plan.run(
            MixedUlPlanInput(
                (
                    ChannelTxOutput("pucch-0", "pucch", "ue-0", regular_grid=pucch),
                    ChannelTxOutput("pusch-0", "pusch", "ue-0", regular_grid=pusch),
                )
            )
        )
    finally:
        plan.close()
    expected = pucch.clone()
    expected[0, 0, 0] = 2
    assert torch.equal(result.ue_signals[0].regular_grid, expected)


@pytest.mark.gpu
def test_typed_ulmix_slot_commits_and_rolls_back_atomically() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config
    from aerial_lls.sim import SimulationTopology
    from aerial_lls.sim.slots.uplink import resolve_ulmix_slot

    config = build_ulmix_case_config(504)
    topology = SimulationTopology.with_ues(config.ue_count)
    slot = resolve_ulmix_slot(config, topology=topology)
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    with SimulationSession(policy, topology=topology) as session:
        result = session.run_ul_slot(slot)
        assert session.clock.absolute_slot == 1
        assert session.results.records[-1].channel == "ulmix"
        assert session.shared_state.version == 1
        assert session.last_slot_dependency_graph is not None
        assert session.last_slot_control is not None
        assert session.last_phy_du_command is not None
        assert session.last_phy_du_result is not None
        assert len(session.last_slot_control.grants) == len(slot.allocations)
        assert tuple(
            value.request_id for value in session.last_phy_du_command.commands
        ) == tuple(value.allocation_id for value in session.last_slot_control.grants)
        assert {value.allocation_id for value in result.allocations} == {
            value[0] for value in config.allocation_bindings
        }
        assert all(value.stages is not None for value in result.allocations)

    def fail_after_shared_state(checkpoint: str) -> None:
        if checkpoint == "transaction.after_shared_state":
            raise RuntimeError("injected mixed-slot failure")

    with SimulationSession(
        policy,
        topology=topology,
        failure_injector=fail_after_shared_state,
    ) as session:
        before = session.state_versions
        with pytest.raises(RuntimeError, match="injected mixed-slot failure"):
            session.run_ul_slot(slot)
        assert session.state_versions == before
        assert session.results.records == ()
