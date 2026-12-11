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

"""CLI config overrides — characterization tests (precedence, coercion, errors)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

import aerial_sls as sls
from _sim_params import sim_params
from aerial_sls import cli
from aerial_sls.cli import _coerce_value, build_parser, collect_overrides, main
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.loader import RuntimeConfig, load_blocks
from aerial_sls.shared.rng import make_generator


def test_seed_alias_wins_over_set() -> None:
    args = build_parser().parse_args(["--set", "simulation.seed=555", "--seed", "111"])
    assert collect_overrides(args)["simulation.seed"] == 111


def test_partial_override_preserves_section_keys(tmp_path: Path) -> None:
    toml = tmp_path / "c.toml"
    toml.write_text("[scene]\nnum_tiers = 2\nnum_ues_cell = 15\n")
    blocks, _, _ = load_blocks(str(toml), overrides={"scene.num_tiers": 0})
    assert blocks["scene"].num_tiers == 0
    assert blocks["scene"].num_ues_cell == 15  # not reset to default


def test_coerce_value_types() -> None:
    assert _coerce_value("true") is True and _coerce_value("FALSE") is False
    assert _coerce_value("42") == 42 and isinstance(_coerce_value("42"), int)
    assert _coerce_value("3.14") == 3.14 and isinstance(_coerce_value("3.14"), float)
    assert _coerce_value("native") == "native"


def test_missing_config_file_raises_systemexit() -> None:
    with pytest.raises(SystemExit):
        main(["--config", "/definitely/not/here.toml"])


def test_runtime_config_resolves_matching_precision() -> None:
    runtime = RuntimeConfig(device="cpu", dtype="float32").to_context()
    assert runtime.device == torch.device("cpu")
    assert runtime.real_dtype == torch.float32
    assert runtime.complex_dtype == torch.complex64


def test_main_passes_the_configured_runtime_to_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    contexts = []
    original = cli.Simulation

    def capture(*args: Any, **kwargs: Any) -> sls.Simulation:
        contexts.append(kwargs["runtime"])
        return original(*args, **kwargs)

    monkeypatch.setattr(cli, "Simulation", capture)
    main(
        [
            "--set",
            "runtime.device=cpu",
            "--set",
            "runtime.dtype=float64",
            "--set",
            "channel.backend=native",
            "--set",
            "scene.num_tiers=0",
            "--set",
            "scene.num_ues_cell=1",
            "--set",
            "simulation.num_slots=1",
        ]
    )
    assert len(contexts) == 1
    assert contexts[0].device.type == "cpu"
    assert contexts[0].real_dtype == torch.float64


_TINY_CUDA_RUN = [
    "--set",
    "channel.backend=native",
    "--set",
    "scene.num_tiers=0",
    "--set",
    "scene.num_ues_cell=2",
    "--set",
    "simulation.num_slots=2",
    "--seed",
    "7",
    "--device",
    "cuda",
]


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="--device cuda needs a CUDA host")
def test_main_runs_end_to_end_on_cuda(capsys: pytest.CaptureFixture[str]) -> None:
    """The documented ``--device cuda`` invocation completes a run."""

    main(_TINY_CUDA_RUN)
    assert "UE throughput" in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA host to differ")
def test_seeded_ue_drop_is_identical_under_a_cuda_device_context() -> None:
    """An ambient CUDA context must not change a seeded host-side UE drop."""

    p = sim_params(num_tiers=0, num_ues_cell=3, build_codebook=False, build_phy=False)
    bs = place_base_station_sites(p.num_tiers, p.isd)

    on_cpu = place_user_equipment(p, bs, generator=make_generator(7, device="cpu"))
    with torch.device("cuda"):
        on_cuda = place_user_equipment(p, bs, generator=make_generator(7, device="cpu"))

    assert on_cuda.ue_position.device.type == "cpu"
    assert torch.equal(on_cpu.ue_position, on_cuda.ue_position)
    assert torch.equal(on_cpu.dist_bs_ue, on_cuda.dist_bs_ue)
    assert torch.equal(on_cpu.ue_position_zaxis, on_cuda.ue_position_zaxis)
