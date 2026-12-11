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

"""Direct typed Scenario execution over the common session."""

from __future__ import annotations

from dataclasses import replace
from inspect import getdoc
from pathlib import Path

import pytest
import torch

from aerial_lls.catalogs.mixed_uplink import build_ulmix_case_config
from aerial_lls.prach.catalogs.gentv import prach_gentv_case
from aerial_lls.pucch.catalogs.gentv import pucch_gentv_case
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.sim import (
    Scenario,
    UnsupportedChannelError,
    UnsupportedConfigurationError,
    UnsupportedExecutionModeError,
)
from aerial_lls.srs.catalogs.gentv import srs_gentv_case


def test_scenario_from_case_public_docstring_is_complete() -> None:
    docstring = getdoc(Scenario.from_case)

    assert docstring is not None
    for section in ("Args:", "Returns:", "Raises:", "Examples:"):
        assert section in docstring


@pytest.mark.parametrize(
    ("family", "case_id", "expected_channels"),
    (
        ("pusch", 7201, ("pusch",)),
        ("prach", 5001, ("prach",)),
        ("pucch", 6001, ("pucch",)),
        ("srs", 8001, ("srs",)),
        ("ssb", 1001, ("ssb",)),
        ("pdcch", 2001, ("pdcch",)),
        ("pdsch", 3201, ("pdsch",)),
        ("csirs", 4001, ("csirs",)),
        ("bfw", 9000, ("bfw",)),
        (
            "ulmix",
            505,
            ("pucch", "pucch", "pucch", "pucch", "pusch", "pusch", "prach"),
        ),
        ("dlmix", 100, ("ssb", "pdcch", "pdcch", "pdsch", "pdsch")),
    ),
)
def test_scenario_from_case_supports_every_registered_family(
    family: str,
    case_id: int,
    expected_channels: tuple[str, ...],
) -> None:
    scenario = Scenario.from_case(family, case_id)

    assert isinstance(scenario, Scenario)
    assert tuple(item.channel for item in scenario.channels) == expected_channels


def test_scenario_from_case_normalizes_family_case() -> None:
    scenario = Scenario.from_case("PDSCH", 3201)

    assert tuple(item.channel for item in scenario.channels) == ("pdsch",)


def test_scenario_from_case_rejects_unknown_family() -> None:
    with pytest.raises(UnsupportedConfigurationError, match="not registered"):
        Scenario.from_case("unknown", 1)


@pytest.mark.parametrize("family", ("ssb", "pdcch", "pdsch", "csirs", "bfw"))
def test_scenario_from_case_rejects_unknown_catalog_case(family: str) -> None:
    with pytest.raises(UnsupportedConfigurationError, match="not in catalog"):
        Scenario.from_case(family, 999_999)


def test_scenario_from_case_rejects_nonaccepted_bfw_case() -> None:
    from aerial_lls.bfw import gentv_case_ids

    accepted = set(gentv_case_ids())
    all_cases = set(gentv_case_ids(include_disabled=True, include_load_only=True))
    nonaccepted = min(all_cases - accepted)

    with pytest.raises(UnsupportedConfigurationError, match="not in catalog"):
        Scenario.from_case("bfw", nonaccepted)


def test_direction_specific_case_factories_remain_compatible() -> None:
    assert Scenario.from_downlink_case("pdsch", 3201) == Scenario.from_case(
        "pdsch", 3201
    )
    assert Scenario.from_ulmix_case(505) == Scenario.from_case("ulmix", 505)
    assert Scenario.from_dlmix_case(100) == Scenario.from_case("dlmix", 100)


def test_downlink_case_factory_preserves_invalid_family_error() -> None:
    with pytest.raises(UnsupportedChannelError, match="not a standalone downlink"):
        Scenario.from_downlink_case("pusch", 7201)


def test_ulmix_case_projects_typed_allocations_and_strict_yaml(
    tmp_path: Path,
) -> None:
    scenario = Scenario.from_ulmix_case(505)
    assert scenario.ulmix_case_id == 505
    assert tuple(value.channel for value in scenario.channels) == (
        "pucch",
        "pucch",
        "pucch",
        "pucch",
        "pusch",
        "pusch",
        "prach",
    )
    assert tuple(value.allocation_id for value in scenario.channels) == (
        "pucch-0",
        "pucch-1",
        "pucch-2",
        "pucch-3",
        "pusch-0",
        "pusch-1",
        "prach-0-0",
    )
    path = scenario.to_yaml(tmp_path / "ulmix-505.yaml")
    assert Scenario.from_yaml(path) == scenario


def test_direct_scenario_cpu_policy_and_multislot_schedule_fail_closed() -> None:
    scenario = pusch_gentv_case(7201).scenario
    result = scenario.run(device="cpu")
    assert result.pusch is not None
    assert result.pusch.tb_bits.device.type == "cpu"
    assert not bool(result.pusch.block_error)
    with pytest.raises(UnsupportedExecutionModeError, match="requires fidelity"):
        scenario.run(device="cuda:0", fidelity="fast")
    gapped = replace(
        scenario,
        channels=(
            replace(scenario.channels[0], allocation_id="slot-0", slot_offset=0),
            replace(scenario.channels[0], allocation_id="slot-2", slot_offset=2),
        ),
    )
    with pytest.raises(UnsupportedConfigurationError, match="contiguous"):
        gapped.run(device="cpu")


@pytest.mark.gpu
@pytest.mark.parametrize(
    "scenario",
    (
        pusch_gentv_case(7201).scenario,
        prach_gentv_case(5001).scenario,
        pucch_gentv_case(6001).scenario,
        srs_gentv_case(8001).scenario,
    ),
    ids=("pusch", "prach", "pucch", "srs"),
)
def test_every_typed_single_channel_runs_directly(scenario: Scenario) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = scenario.run(device="cuda:0")
    assert len(result.slots) == 1
    if scenario.channels[0].channel == "pusch":
        assert result.pusch is not None
        assert not bool(result.pusch.block_error.item())
    else:
        assert result.execution_slots
        assert result.allocations[0].analysis.tensors


@pytest.mark.gpu
def test_forced_graph_one_shot_scenario_executes_without_preflight() -> None:
    """A one-shot Scenario may capture lazily during its only committed run."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    runtime = RuntimeConfig.create(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        backend="graph",
        require_graph=True,
        require_available=True,
    )
    with runtime.activated():
        result = pusch_gentv_case(7201).scenario.run(device="cuda:0")
    assert result.pusch is not None
    assert not bool(result.pusch.block_error.item())


@pytest.mark.gpu
def test_direct_multislot_prach_catalog_executes_one_spanning_workflow() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    scenario = prach_gentv_case(5013).scenario

    result = scenario.run(device="cuda:0")

    assert tuple(slot.slot_index for slot in result.execution_slots) == (0, 1)
    assert tuple(
        (slot.start_absolute_slot, slot.end_absolute_slot)
        for slot in result.execution_slots
    ) == ((0, 1), (1, 2))
    assert len({id(value.accepted) for value in result.allocations}) == 1
    assert len(result.analysis) == len(result.allocations)


@pytest.mark.gpu
def test_mixed_and_multislot_scenarios_run_through_one_public_api() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    mixed = Scenario.from_ulmix_case(505)
    mixed_result = mixed.run(device="cuda:0")
    assert len(mixed_result.execution_slots) == 1
    assert len(mixed_result.allocations) == 7
    assert mixed_result.allocations[0].accepted.passed

    base = pusch_gentv_case(7201).scenario
    multi = replace(
        base,
        channels=(
            replace(
                base.channels[0],
                case_id=None,
                allocation_id="pusch-slot-0",
                slot_offset=0,
            ),
            replace(
                base.channels[0],
                case_id=None,
                allocation_id="pusch-slot-1",
                slot_offset=1,
            ),
        ),
    )
    multi_result = multi.run(device="cuda:0")
    assert tuple(value.slot_index for value in multi_result.execution_slots) == (0, 1)
    assert tuple(
        (value.start_absolute_slot, value.end_absolute_slot)
        for value in multi_result.execution_slots
    ) == ((0, 1), (1, 2))


@pytest.mark.gpu
def test_explicit_shared_workflow_is_a_true_mixed_slot() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = build_ulmix_case_config(505)
    scenario = replace(Scenario.from_ulmix_case(505), ulmix_case_id=None)
    workflows = {allocation.allocation_id: config for allocation in scenario.channels}
    result = scenario.run(device="cuda:0", workflows=workflows)
    assert len(result.allocations) == len(config.allocation_bindings)
    accepted = result.allocations[0].accepted
    assert all(value.accepted is accepted for value in result.allocations)
    assert accepted.passed


def test_partial_explicit_mixed_workflow_is_rejected() -> None:
    scenario = replace(Scenario.from_ulmix_case(505), ulmix_case_id=None)
    with pytest.raises(UnsupportedConfigurationError, match="missing"):
        scenario.run(device="cpu", workflows={"pucch-0": object()})
