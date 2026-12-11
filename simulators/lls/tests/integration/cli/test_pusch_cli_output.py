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

from types import SimpleNamespace

import pytest
import torch

import aerial_lls.regression.applications.gentv.testCompGenTV_pusch as pusch_cli
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _HARQ_SCHEDULE_OVERRIDES,
    _format_tc7201_row,
    _mode_flags,
    _parse_case_selection,
    _print_header,
    _print_summary,
)
from aerial_lls.test.testCompGenTV_pusch import _parser, _resolve_arguments


def test_tc7711_has_no_authored_harq_schedule_override() -> None:
    assert 7711 not in _HARQ_SCHEDULE_OVERRIDES


def test_tc7201_console_output_matches_lls(capsys) -> None:
    _print_header(1, 0, [7201])
    print(_format_tc7201_row(pass_flag=1, detected=1))
    _print_summary(compliance_count=0, error_count=0, tv_count=1, detection_errors=0)

    assert capsys.readouterr().out == (
        "PUSCH: genTV = 1, testCompliance = 0, caseSet = 7201\n"
        "TC#   mcsTable  mcs  nl  rb0 Nrb  sym0   Nsym  SCID  BWP0   nBWP   "
        "RNTI  rvIdx dataScId dmrs0 maxLen addPos dmrsScId nCdm port0  nAnt "
        "slotIdx Pass det\n" + "-" * 150 + "\n"
        "7201       1     1   1    0  273     0    14      0     0    273      0"
        "    0      0      2      1        0      0      2     0     4     0    1"
        "   1\n" + "-" * 150 + "\n"
        "Total Compliance TC = 0, PASS = 0, FAIL = 0, Total TV generated = 1, "
        "num of detErr = 0 \n\n"
    )


def test_lls_mode_flags_are_supported() -> None:
    assert _mode_flags("genTV") == (1, 0)
    assert _mode_flags("testCompliance") == (0, 1)
    assert _mode_flags("both") == (1, 1)


def test_lls_case_selection_and_legacy_mode_grammar() -> None:
    assert _parse_case_selection(["7201"]) == [7201]
    assert _parse_case_selection(["7201-7201"]) == [7201]
    assert _parse_case_selection(["7201,7202"]) == [7201, 7202]
    parser = _parser()
    args = _resolve_arguments(parser, parser.parse_args(["7201", "both"]))
    assert args.caseSet == [7201]
    assert args.mode == "both"


def test_lls_runtime_aliases_resolve_to_tc7201_policy() -> None:
    parser = _parser()
    args = _resolve_arguments(
        parser,
        parser.parse_args(
            [
                "7201",
                "--subset",
                "0",
                "1",
                "--rel-num",
                "10000",
                "--execution",
                "exact",
                "--noise-backend",
                "auto",
            ]
        ),
    )
    assert args.fidelity == "exact"
    assert args.precision == "fp64"
    assert args.noise_backend == "threefry"


def test_fast_gentv_uses_lls_workload_safe_precision_and_noise() -> None:
    parser = _parser()
    args = _resolve_arguments(
        parser,
        parser.parse_args(["7201", "--mode", "genTV", "--execution", "fast"]),
    )

    assert args.fidelity == "fast"
    assert args.precision == "fp64"
    assert args.noise_backend == "threefry"
    pusch_cli._validate_run_arguments(args)


def test_fast_compliance_uses_lls_workload_safe_precision_and_noise() -> None:
    parser = _parser()
    args = _resolve_arguments(
        parser,
        parser.parse_args(
            [
                "7201",
                "--mode",
                "testCompliance",
                "--execution",
                "fast",
                "--compliance-backend",
                "matlab",
            ]
        ),
    )

    assert args.fidelity == "fast"
    assert args.precision == "fp64"
    assert args.noise_backend == "threefry"
    pusch_cli._validate_run_arguments(args)


def test_symbolic_case_sets_include_registered_lls_cases() -> None:
    selected = _parse_case_selection(["selected"])
    compact = _parse_case_selection(["compact"])
    full = _parse_case_selection(["full"])

    assert _parse_case_selection([]) == selected
    assert len(selected) == 512
    assert len(compact) == len(full) == 670
    assert compact == full
    assert selected[0] == 7201
    assert selected[-1] == 7970
    assert 7226 not in selected
    assert 7018 in full
    assert 7374 in selected
    assert {7377, 7378}.isdisjoint(compact)


def test_retired_runtime_options_and_invalid_noise_backend_fail_closed() -> None:
    parser = _parser()
    for arguments in (
        ["7201", "--fidelity", "exact"],
        ["7201", "--execution-lane", "parity"],
        ["7201", "--noise-backend", "torch"],
    ):
        with pytest.raises(SystemExit) as failure:
            _resolve_arguments(parser, parser.parse_args(arguments))
        assert failure.value.code == 2


def test_parallel_gentv_aggregates_worker_results_in_case_order(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = _parser()
    args = _resolve_arguments(
        parser,
        parser.parse_args(["7201", "7202", "--mode", "genTV", "--workers", "4"]),
    )
    captured_calls = []

    def run_case_calls(calls, workers, *, native_threads):
        captured_calls.extend(calls)
        assert workers == 4
        assert native_threads == 1
        return [
            ((0, 0, 1, 0), "7201 row\n"),
            ((0, 0, 1, 0), "7202 row\n"),
        ]

    monkeypatch.setattr(pusch_cli, "run_case_calls", run_case_calls)

    assert pusch_cli._run(args) == 0
    assert [call[2][0] for call in captured_calls] == [7201, 7202]
    output = capsys.readouterr().out
    assert output.index("7201 row") < output.index("7202 row")
    assert "Total TV generated = 2, num of detErr = 0" in output


def test_parallel_compliance_aggregates_process_local_matlab_sessions(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = _parser()
    args = _resolve_arguments(
        parser,
        parser.parse_args(
            [
                "7201",
                "7202",
                "--mode",
                "testCompliance",
                "--compliance-backend",
                "matlab",
                "--workers",
                "4",
            ]
        ),
    )
    captured_calls = []

    def run_case_calls(calls, workers, *, native_threads):
        captured_calls.extend(calls)
        assert workers == 4
        assert native_threads == 1
        return [
            ((1, 0, 0, 0), "7201 compliance row\n"),
            ((1, 0, 0, 0), "7202 compliance row\n"),
        ]

    monkeypatch.setattr(pusch_cli, "run_case_calls", run_case_calls)

    assert pusch_cli._run(args) == 0
    assert [call[2][0] for call in captured_calls] == [7201, 7202]
    worker_arguments = captured_calls[0][2][1]
    assert worker_arguments["mode"] == "testCompliance"
    assert worker_arguments["compliance_backend"] == "matlab"
    output = capsys.readouterr().out
    assert output.index("7201 compliance row") < output.index("7202 compliance row")
    assert "Total Compliance TC = 2, PASS = 2, FAIL = 0" in output


def test_serial_gentv_compliance_runner_uses_simulation_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class FakeSession:
        def __init__(self, policy, **kwargs) -> None:
            calls.append(("create", policy, kwargs))

        def run_pusch(self, workflow):
            calls.append(("run", workflow.case_id))
            accepted = SimpleNamespace(
                receiver=SimpleNamespace(
                    transport_block_error=torch.zeros((), dtype=torch.uint8)
                )
            )
            return SimpleNamespace(accepted=accepted)

        def close(self) -> None:
            calls.append(("close",))

    monkeypatch.setattr(pusch_cli, "SimulationSession", FakeSession)
    parser = _parser()
    args = _resolve_arguments(
        parser,
        parser.parse_args(["7201", "--mode", "testCompliance"]),
    )
    assert pusch_cli._run_serial(args, emit_report=False) == (0, 0, 0, 0)
    assert [call[0] for call in calls] == ["create", "run", "close"]
