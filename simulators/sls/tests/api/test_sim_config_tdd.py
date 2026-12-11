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


from __future__ import annotations

from pathlib import Path

import pytest

from aerial_sls import RuntimeContext, SimConfig, Simulation
from aerial_sls.frame import normalize_tdd_pattern
from aerial_sls.loader import load_blocks

_BASELINE_TDD_PATTERN = "DDDSUUDDDD"


def test_five_slot_pattern_repeats_to_ten() -> None:
    assert normalize_tdd_pattern("DDDSU") == tuple("DDDSUDDDSU")


def test_baseline_ten_slot_pattern_is_preserved() -> None:
    assert normalize_tdd_pattern(_BASELINE_TDD_PATTERN) == tuple(_BASELINE_TDD_PATTERN)


@pytest.mark.parametrize(
    "pattern",
    ["", "DDDU", "DDDSUXDDDD", "DDDSU ", "dddsu", "DDDSUUDDDDD"],
)
def test_invalid_tdd_patterns(pattern: str) -> None:
    with pytest.raises(ValueError, match="tdd_pattern"):
        normalize_tdd_pattern(pattern)


def test_sim_config_accepts_literal_tdd_pattern() -> None:
    config = SimConfig(duplex="TDD", direction="both", tdd_pattern="DDDSUUDDDD")
    assert config.simulation_mode == 5


def test_tdd_requires_a_pattern() -> None:
    with pytest.raises(ValueError, match="requires tdd_pattern"):
        SimConfig(duplex="TDD", tdd_pattern="")


def test_fdd_rejects_a_tdd_pattern() -> None:
    with pytest.raises(ValueError, match="only valid"):
        SimConfig(duplex="FDD", tdd_pattern="DDDSU")


def test_explicit_fdd_keeps_an_empty_pattern() -> None:
    config = SimConfig(duplex="FDD")

    assert config.direction == "dl"
    assert config.tdd_pattern == ""


@pytest.mark.parametrize(
    ("duplex", "pattern", "slots"),
    [("FDD", "", []), ("TDD", "DDDSU", [1, 1, 1, 3, 2, 1, 1, 1, 3, 2])],
)
def test_loader_activates_the_saved_pattern_only_for_tdd(
    tmp_path: Path, duplex: str, pattern: str, slots: list[int]
) -> None:
    path = tmp_path / "params.toml"
    path.write_text('[simulation]\nduplex = "FDD"\ntdd_pattern = "DDDSU"\n')
    blocks, sim, _ = load_blocks(path, overrides={"simulation.duplex": duplex})
    params = Simulation(**blocks, sim=sim, runtime=RuntimeContext(device="cpu")).build_params(1)

    assert sim.duplex == duplex
    assert params.tdd_pattern == pattern
    assert params.tdd_slot_struct == slots


@pytest.mark.parametrize(
    ("direction", "pattern"),
    [("dl", "UUUUU"), ("ul", "DDDDD"), ("both", "DDDDD"), ("both", "SSSSS")],
)
def test_pattern_must_cover_the_simulated_directions(direction: str, pattern: str) -> None:
    with pytest.raises(ValueError, match="missing required slot types"):
        SimConfig(duplex="TDD", direction=direction, tdd_pattern=pattern)


def test_loader_to_params_round_trip() -> None:
    blocks, sim, _ = load_blocks(
        overrides={
            "csi.type": "perfect",
            "simulation.duplex": "TDD",
            "simulation.direction": "both",
            "simulation.tdd_pattern": _BASELINE_TDD_PATTERN,
        }
    )
    params = Simulation(**blocks, sim=sim, runtime=RuntimeContext(device="cpu")).build_params(1)
    assert params.tdd_slot_struct == [1, 1, 1, 3, 2, 2, 1, 1, 1, 1]


def test_five_slot_pattern_expands_before_parameter_lowering() -> None:
    blocks, sim, _ = load_blocks(
        overrides={
            "csi.type": "perfect",
            "simulation.duplex": "TDD",
            "simulation.direction": "both",
            "simulation.tdd_pattern": "DDDSU",
        }
    )

    params = Simulation(**blocks, sim=sim, runtime=RuntimeContext(device="cpu")).build_params(1)

    assert params.tdd_pattern == "DDDSU"
    assert params.tdd_slot_struct == [1, 1, 1, 3, 2, 1, 1, 1, 3, 2]
