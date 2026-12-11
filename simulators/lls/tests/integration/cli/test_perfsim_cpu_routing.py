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

"""Performance command routing must honor resolved device and backend choices."""

import argparse
from pathlib import Path
from unittest.mock import patch

import pytest

from aerial_lls.regression.applications.performance import run_perfsim
from aerial_lls.test import run_perfsim as cli


@pytest.mark.parametrize("campaign", ("snr-search", "required-snr"))
@pytest.mark.parametrize("device", ("cpu", "auto"))
def test_cpu_dft_dry_run_accepts_explicit_and_resolved_cpu(
    campaign: str, device: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        run_perfsim, "resolve_cli_device", lambda *args, **kwargs: ("cpu", ())
    )
    assert (
        cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                campaign,
                "--case",
                "7911",
                "--pusch-channel-estimator",
                "dft",
                "--backend",
                "prepared",
                "--device",
                device,
                "--result-json",
                str(tmp_path / "result.json"),
                "--dry-run",
            ]
        )
        == 0
    )


@pytest.mark.parametrize("device", ("cpu", "auto"))
def test_group2_runtime_keeps_the_requested_original_cpu_backend(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_perfsim, "resolve_cli_device", lambda *args, **kwargs: ("cpu", ())
    )
    args = cli._parser().parse_args(
        [
            "--test-group",
            "2",
            "--campaign",
            "snr-search",
            "--case",
            "7704",
            "--srs-channel-estimator",
            "rkhs",
            "--backend",
            "original",
            "--device",
            device,
        ]
    )
    captured = {}

    class CapturedRuntime(Exception):
        pass

    def capture_runtime(**kwargs: object) -> None:
        captured.update(kwargs)
        raise CapturedRuntime

    with patch.object(run_perfsim.RuntimeConfig, "create", side_effect=capture_runtime):
        with pytest.raises(CapturedRuntime):
            run_perfsim._execute_group2_required_snr_search((), args)
    assert captured["device"] == "cpu"
    assert captured["backend"] == "original"
    assert captured["require_graph"] is False


def test_prepared_dft_stays_unavailable_when_auto_resolves_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        run_perfsim, "resolve_cli_device", lambda *args, **kwargs: ("cuda:0", (0,))
    )
    args = cli._parser().parse_args(
        [
            "--test-group",
            "3",
            "--pusch-channel-estimator",
            "dft",
            "--backend",
            "prepared",
            "--device",
            "auto",
        ]
    )
    with pytest.raises(SystemExit, match="2"):
        run_perfsim._validate_perfsim_snr_search_backend(
            args, argparse.ArgumentParser()
        )


@pytest.mark.parametrize("campaign", ("snr-search", "required-snr"))
@pytest.mark.parametrize(
    "device,gpu_ids",
    (("auto", "bad"), ("cuda:0", ""), ("banana", "")),
)
def test_invalid_device_selection_is_a_cli_error(
    campaign: str,
    device: str,
    gpu_ids: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="2"):
        cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                campaign,
                "--case",
                "7911",
                "--pusch-channel-estimator",
                "dft",
                "--backend",
                "prepared",
                "--device",
                device,
                "--gpu-ids",
                gpu_ids,
                "--result-json",
                str(tmp_path / "result.json"),
                "--dry-run",
            ]
        )
    error = capsys.readouterr().err
    assert "error:" in error
    assert "Traceback" not in error
