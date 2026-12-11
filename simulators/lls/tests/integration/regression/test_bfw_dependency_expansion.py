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

"""BFW dependency-DAG and standalone projection contracts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import aerial_lls.regression.applications.gentv.testCompGenTV_bfw as bfw_cli
from aerial_lls.bfw import gentv_case_ids, load_only_tv_ids, resolve_gentv_case
from aerial_lls.regression.regression_profile import CoverageProfile, PerformanceProfile
from aerial_lls.regression.runregression_gentv import build_runregression_gentv_plan
from aerial_lls.runtime import ExecutionPolicy


def _arguments(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        mode="genTV",
        expand_dependencies=True,
        dependency_tv_dir=None,
        output_root=tmp_path,
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        workers=1,
        caseSet=[9000],
        label="9000",
        subset=(0, 1),
    )


def _plan(tmp_path: Path, cases: tuple[int, ...], dependency=None):
    profile = CoverageProfile(
        level=3,
        name="BFW test",
        target_runtime="test",
        tv={"bfw": cases},
        perf=PerformanceProfile(),
    )
    return build_runregression_gentv_plan(
        profile,
        selected_channels=("bfw",),
        selected_modes=("gentv",),
        policy=ExecutionPolicy(device="cpu"),
        workdir=tmp_path,
        dependency_tv_dir=dependency,
    ).campaign


def test_bfw_independent_compliance_is_disabled() -> None:
    assert bfw_cli._flags("genTV") == (1, 0)
    with pytest.raises(ValueError, match="independent compliance is disabled"):
        bfw_cli._flags("testCompliance")
    with pytest.raises(ValueError, match="independent compliance is disabled"):
        bfw_cli._flags("both")


def test_tc9469_dependencies_are_explicit_campaign_edges(tmp_path: Path) -> None:
    plan = _plan(tmp_path, (9000, 9469))
    identities = {item.identity for item in plan.items}
    assert {"bfw-source:21833", "bfw-source:21843"} <= identities
    assert {f"bfw:{case}" for case in range(9470, 9475)} <= identities
    target = next(item for item in plan.items if item.identity == "bfw:9469")
    assert set(target.dependencies) == {
        "bfw-source:21833",
        "bfw-source:21843",
        *(f"bfw:{case}" for case in range(9470, 9475)),
    }


def test_existing_source_artifacts_are_not_rescheduled(tmp_path: Path) -> None:
    directory = tmp_path / "GPU_test_input"
    directory.mkdir()
    (directory / "TVnr_ULMIX_21833_gNB_FAPI_s0.h5").touch()

    plan = _plan(tmp_path, (9469,))

    identities = {item.identity for item in plan.items}
    assert "bfw-source:21833" not in identities
    assert "bfw-source:21843" in identities
    target = next(item for item in plan.items if item.identity == "bfw:9469")
    assert "bfw-source:21833" not in target.dependencies


def test_external_dependency_root_suppresses_source_generation(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path, (9469,), tmp_path / "accepted")
    assert not any(item.identity.startswith("bfw-source:") for item in plan.items)
    target = next(item for item in plan.items if item.identity == "bfw:9469")
    assert set(target.dependencies) == {
        *(f"bfw:{case}" for case in range(9470, 9475)),
    }


def test_dependency_worker_uses_its_assigned_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = []
    monkeypatch.setattr(bfw_cli, "worker_device", lambda _default: "cuda:3")
    monkeypatch.setattr(
        bfw_cli,
        "_run_source_dependency",
        lambda tv_id, args: captured.append((tv_id, args.device)),
    )

    arguments = bfw_cli._worker_arguments(_arguments(tmp_path))
    bfw_cli._dependency_worker(8412, arguments)

    assert captured == [(8412, "cuda:3")]


def test_standalone_expand_is_a_projection_over_the_common_campaign(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    args = _arguments(tmp_path)
    calls = []
    monkeypatch.setattr(
        bfw_cli,
        "_execute_expanded_campaign",
        lambda cases, runtime: calls.append((tuple(cases), runtime)) or (0, 0, 1, 0),
    )

    assert bfw_cli._execute(args, emit_report=False) == (0, 0, 1, 0)
    assert calls == [((9000,), args)]


@pytest.mark.parametrize(
    "main,loads",
    [
        (9284, (9283, 9827, 9829, 9831)),
        (9286, (9285, 9833, 9835, 9837)),
        (9288, (9287, 9839, 9841, 9843)),
    ],
)
def test_slot_case_dependency_closure(main: int, loads: tuple[int, ...]) -> None:
    assert load_only_tv_ids(resolve_gentv_case(main)) == loads
    assert set(loads) <= set(gentv_case_ids(include_load_only=True))
    assert not set(loads) & set(gentv_case_ids())


@pytest.mark.parametrize("expanded", [False, True])
def test_bfw_cli_snr_option_reaches_configuration_validation(
    tmp_path: Path, expanded: bool
) -> None:
    from aerial_lls.test.testCompGenTV_bfw import main

    # Invalid per-UE counts fail before numerical simulation, after parsing.
    with pytest.raises(RuntimeError, match="target SNR"):
        main(
            [
                "9000",
                "--device",
                "cpu",
                "--target-snr-db",
                "1",
                "2",
                "3",
                "--output-root",
                str(tmp_path),
                *(["--expand-dependencies"] if expanded else []),
            ]
        )


@pytest.mark.parametrize(
    "case,ids",
    [
        (609, (9827, 9829, 9831)),
        (610, (9833, 9835, 9837)),
        (611, (9839, 9841, 9843)),
        (637, (9821, 9823, 9825)),
    ],
)
def test_slot_specific_bfw_launch_references(case: int, ids: tuple[int, ...]) -> None:
    from aerial_lls.regression.launch_patterns import genLaunchPatternFile as launch

    pattern = getattr(launch, f"case_{case}")(case, 20)
    for slot, tv in zip((25, 34, 35), ids, strict=True):
        assert (
            str(pattern.SCHED[slot].config[1].channels[1])
            == f"TVnr_{tv:04d}_gNB_FAPI_s0.h5"
        )
