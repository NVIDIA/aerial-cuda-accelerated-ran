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

"""CLI front-door smoke tests (guard the run.py -> Simulation rewrite)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from aerial_sls import memory as mem
from aerial_sls.api import Simulation
from aerial_sls.api._errors import SimError
from aerial_sls.cli import main


def test_cli_main_runs_tiny_and_prints_summary(capsys: pytest.CaptureFixture[str]) -> None:
    main(
        [
            "--set",
            "scene.num_tiers=0",
            "--device",
            "cpu",
            "--set",
            "channel.backend=native",
            "--set",
            "scene.num_ues_cell=2",
            "--set",
            "simulation.num_slots=1",
            "--seed",
            "0",
        ]
    )
    out = capsys.readouterr().out
    assert out.strip(), "CLI should print a KPI summary"


def test_cli_bad_set_raises_systemexit() -> None:
    with pytest.raises(SystemExit):
        main(["--set", "not_a_pair"])  # no '=' -> SystemExit from collect_overrides


@pytest.mark.parametrize("seed", [None, 7])
def test_cli_memory_bypass_reaches_drop_and_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], seed: int | None
) -> None:
    monkeypatch.setattr(mem, "_available_host_bytes", lambda: 0)
    args = [
        "--device",
        "cpu",
        "--set",
        "channel.backend=native",
        "--set",
        "scene.num_tiers=0",
        "--set",
        "scene.num_ues_cell=1",
        "--set",
        "simulation.num_slots=1",
    ]
    if seed is not None:
        args += ["--seed", str(seed)]

    with pytest.raises(SystemExit, match="host RAM.*--skip-memory-check"):
        main(args)

    main([*args, "--skip-memory-check"])

    assert "UE throughput" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--set", "runtime.dtype=float16"], "runtime.dtype"),
        (["--device", "not-a-device"], "runtime.device"),
        (["--set", "channel.backend=bad"], "backend"),
        (["--set", "traffic.model=bad"], "model"),
        (["--set", "simulation.duplex=PDD"], "duplex"),
    ],
)
def test_cli_reports_configuration_errors_without_traceback(
    args: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(args)

    stderr = capsys.readouterr().err
    rendered = stderr or str(exc.value)
    assert exc.value.code
    assert "aerial-sls:" in rendered
    assert message in rendered
    assert "Traceback" not in stderr


def test_cli_reports_parameter_validation_errors_without_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--device",
                "cpu",
                "--set",
                "channel.backend=native",
                "--set",
                "scheduler.allocation_size_rbs=1000",
            ]
        )

    stderr = capsys.readouterr().err
    rendered = stderr or str(exc.value)
    assert exc.value.code
    assert "aerial-sls:" in rendered
    assert "scheduler.allocation_size_rbs" in rendered
    assert "Traceback" not in stderr


def test_cli_reports_unavailable_gpu3gpp_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(SystemExit, match=r"aerial-sls:.*CUDA device"):
        main(["--set", "channel.backend=gpu3gpp", "--set", "simulation.num_slots=1"])


def test_cli_reports_seeded_drop_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_drop(*args: Any, **kwargs: Any) -> None:
        raise SimError("drop rejected")

    monkeypatch.setattr(Simulation, "gen_drop", fail_drop)

    with pytest.raises(SystemExit, match="aerial-sls: drop rejected"):
        main(["--set", "channel.backend=native", "--seed", "7"])


def test_cli_does_not_hide_unexpected_programming_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Simulation, "run", lambda *args, **kwargs: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        main(["--set", "channel.backend=native", "--set", "simulation.num_slots=1"])


def test_cli_does_not_hide_unexpected_runtime_value_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_run(*args: Any, **kwargs: Any) -> None:
        raise ValueError("unexpected runtime failure")

    monkeypatch.setattr(Simulation, "run", fail_run)

    with pytest.raises(ValueError, match="unexpected runtime failure"):
        main(["--set", "channel.backend=native", "--set", "simulation.num_slots=1"])


@pytest.mark.parametrize(
    ("selector", "expected"),
    [(None, "median"), ("median", "median"), ("all", None), ("1,3", (1, 3))],
)
def test_cli_dump_cell_selection_reaches_exporter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: str | None, expected: object
) -> None:
    captured = {}

    def dump(self: Simulation, directory: str, **kwargs: Any) -> Any:
        captured.update(directory=directory, **kwargs)
        return SimpleNamespace(summary=lambda: "exported")

    monkeypatch.setattr(Simulation, "dump_lls", dump)
    args = ["--dump-lls", str(tmp_path / "dump"), "--device", "cpu"]
    if selector is not None:
        args += ["--dump-cells", selector]
    main(args)
    assert captured["cells"] == expected
    assert captured["directory"] == str(tmp_path / "dump")


@pytest.mark.parametrize("selector", ["", "0", "-1", "1,1", "1,", "all,1", "1.5"])
def test_cli_invalid_dump_cell_selection_is_rejected(tmp_path: Path, selector: str) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--dump-lls", str(tmp_path / "dump"), f"--dump-cells={selector}"])
    assert error.value.code == 2
    assert not (tmp_path / "dump").exists()


@pytest.mark.parametrize("selector", ["median", "all", "1,3"])
def test_cli_dump_cell_selection_requires_export(selector: str) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--dump-cells", selector])
    assert error.value.code == 2
