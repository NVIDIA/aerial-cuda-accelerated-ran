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

"""CPU-only contract gates for the LLS PUSCH performance API."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import aerial_lls.regression.applications.performance.testPerformance_pusch as performance
import aerial_lls.test.testPerformance_pusch as performance_cli
from aerial_lls.channel import add_awgn_torch


def _point(case_id: int, offset: float) -> performance._PerformancePoint:
    return performance._PerformancePoint(
        case_id=case_id,
        offset=offset,
        snr_db=10.0 + offset,
        cber=0.0,
        tber=0.0,
        csi1_ber=0.0,
        csi2_ber=0.0,
        cfo_error_hz=0.0,
        timing_error_microseconds=0.0,
        sinr_error_db=0.0,
        post_eq_sinr_error_db=0.0,
        channel_estimation_nmse_db=-20.0,
    )


def test_cli_exposes_every_mmimo_performance_case() -> None:
    assert all(case_id in performance._CASES for case_id in range(7701, 7749))


def test_parallel_cli_keeps_each_case_snr_sweep_in_one_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(performance, "configure_gpu_ids", lambda _value, *, workers: ())
    parser = performance_cli._parser()
    args = performance_cli._resolve(
        parser,
        parser.parse_args(
            performance_cli._normalize_cli_argv(
                [
                    "7001",
                    "7002",
                    "--mode",
                    "0",
                    "--snr-offset",
                    "-1",
                    "0",
                    "1",
                    "--workers",
                    "4",
                ]
            )
        ),
    )
    calls = []

    def run_campaign(tasks, offsets_by_task, **kwargs):
        from aerial_lls.regression.applications.performance.run_perfsim import (
            PerformanceDiagnostics,
            PerformanceMeasurements,
            PerformanceResult,
        )
        from aerial_lls.regression.performance_campaign import (
            CompatibilityPerformanceCase,
        )

        calls.append((tasks, offsets_by_task, kwargs))
        assert kwargs["workers"] == 4
        diagnostics = PerformanceDiagnostics(
            backend="original",
            rng_final_offset=None,
            peak_allocated_bytes=0,
            peak_reserved_bytes=0,
            telemetry_counters=(),
        )
        projected = []
        for task, offsets in zip(tasks, offsets_by_task, strict=True):
            points = tuple(
                PerformanceResult(
                    task=task,
                    trials=1,
                    errors=0,
                    error_rate=0.0,
                    snr_offset_db=offset,
                    runtime_seconds=0.0,
                    diagnostics=diagnostics,
                    details=PerformanceMeasurements(
                        cber=0.0,
                        tber=0.0,
                        csi1_ber=0.0,
                        csi2_ber=0.0,
                        cfo_error_hz=0.0,
                        timing_error_microseconds=0.0,
                        sinr_error_db=0.0,
                        post_eq_sinr_error_db=0.0,
                        snr_db=10.0 + offset,
                        channel_estimation_nmse_db=-20.0,
                        code_blocks=1,
                        code_block_errors=0,
                    ),
                )
                for offset in offsets
            )
            projected.append(
                CompatibilityPerformanceCase(
                    task=task,
                    points=points,
                    accepted=tuple(True for _point in points),
                    output="",
                    runtime_seconds=0.0,
                )
            )
        return tuple(projected)

    monkeypatch.setattr(
        "aerial_lls.regression.performance_campaign.run_performance_compatibility_campaign",
        run_campaign,
    )
    outcome = performance._execute(args, emit_header=False, emit_footer=False)

    assert outcome.total == 2
    assert outcome.failed == 0
    assert len(calls) == 1
    assert tuple(task.case_id for task in calls[0][0]) == (7001, 7002)
    assert calls[0][1] == ((-1.0, 0.0, 1.0),) * 2


def test_programmatic_return_tuple_matches_lls_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    points = (_point(7001, -1.0), _point(7001, 0.0))
    monkeypatch.setattr(
        performance,
        "_execute",
        lambda *_args, **_kwargs: performance._PerformanceOutcome(1, 0, {7001: points}),
    )

    result = performance.testPerformance_pusch(
        caseSet=7001,
        SNRoffset=[-1.0, 0.0],
        Nframe=1,
        puschTestMode=0,
        workers=1,
        _emit_header=False,
        _emit_footer=False,
        _return_margin_rates=True,
    )

    assert len(result) == 9
    total, failed, cber, tber, cfo, timing, snrs, csi1, csi2 = result
    assert (total, failed) == (1, 0)
    expected_shape = (len(performance._CATALOG_CASES), 2)
    assert all(
        value.shape == expected_shape
        for value in (cber, tber, cfo, timing, snrs, csi1, csi2)
    )
    row = performance._CATALOG_CASES.index(7001)
    np.testing.assert_array_equal(snrs[row], [9.0, 10.0])


def test_fast_cli_defaults_to_fp32_and_torch_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(performance, "configure_gpu_ids", lambda _value, *, workers: ())
    parser = performance_cli._parser()
    args = performance_cli._resolve(
        parser,
        parser.parse_args(["7001", "--mode", "0", "--execution", "fast"]),
    )

    assert args.fidelity == "fast"
    assert args.precision == "fp32"
    assert args.noise_backend == "torch"


def test_fast_cli_rejects_nonfast_numerical_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(performance, "configure_gpu_ids", lambda _value, *, workers: ())
    parser = performance_cli._parser()
    args = performance_cli._resolve(
        parser,
        parser.parse_args(
            [
                "7001",
                "--mode",
                "0",
                "--execution",
                "fast",
                "--precision",
                "fp64",
            ]
        ),
    )
    with pytest.raises(SystemExit, match="fast performance requires"):
        performance._validate_run_arguments(args)


def test_fast_cli_accepts_threefry_diagnostic_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(performance, "configure_gpu_ids", lambda _value, *, workers: ())
    parser = performance_cli._parser()
    args = performance_cli._resolve(
        parser,
        parser.parse_args(
            [
                "7001",
                "--mode",
                "0",
                "--execution",
                "fast",
                "--precision",
                "fp32",
                "--noise-backend",
                "threefry",
            ]
        ),
    )

    performance._validate_run_arguments(args)


def test_fast_cli_accepts_fp64_threefry_diagnostic_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(performance, "configure_gpu_ids", lambda _value, *, workers: ())
    parser = performance_cli._parser()
    args = performance_cli._resolve(
        parser,
        parser.parse_args(
            [
                "7001",
                "--mode",
                "0",
                "--execution",
                "fast",
                "--precision",
                "fp64",
                "--noise-backend",
                "threefry",
            ]
        ),
    )

    performance._validate_run_arguments(args)


def test_performance_points_use_simulation_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    zero = torch.zeros(())

    class FakeSession:
        def __init__(self, policy) -> None:
            calls.append(("create", policy))

        def prepare_channel(self, channel, workflow, *, preflight=True):
            calls.append(
                (
                    "prepare",
                    channel,
                    workflow.kind,
                    workflow.configs[0].case_id,
                    preflight,
                )
            )

        def run_pusch(self, workflow):
            calls.append(("run", workflow.kind, workflow.configs[0].case_id))
            accepted = SimpleNamespace(
                cber=zero,
                tber=zero,
                csi1_ber=zero,
                csi2_ber=zero,
                cfo_error_hz=zero,
                timing_error_microseconds=zero,
                sinr_error_db=zero,
                post_eq_sinr_error_db=zero,
                channel_estimation_nmse_db=torch.tensor(-20.0),
                code_blocks=torch.tensor(1),
                code_block_errors=torch.tensor(0),
                transport_blocks=torch.tensor(20),
                transport_block_errors=torch.tensor(0),
            )
            return SimpleNamespace(accepted=accepted)

        def close(self) -> None:
            calls.append(("close",))

    monkeypatch.setattr(performance, "SimulationSession", FakeSession)
    points = performance._run_pusch_performance_case(
        7001,
        {
            "device": "cuda:0",
            "torch_threads": 1,
            "snr_offsets": (0.0,),
            "frames": 1,
            "fidelity": "exact",
            "precision": "fp64",
            "noise_backend": "threefry",
        },
    )
    assert len(points) == 1
    assert points[0].case_id == 7001
    assert [call[0] for call in calls] == [
        "create",
        "prepare",
        "run",
        "close",
    ]
    assert calls[1] == ("prepare", "pusch", "performance", 7001, False)


def test_torch_noise_is_case_local_repeatable_and_preserves_fp32() -> None:
    values = torch.zeros((8, 2), dtype=torch.complex64)
    first_generator = torch.Generator().manual_seed(7201)
    second_generator = torch.Generator().manual_seed(7201)

    first_noise, first_output = add_awgn_torch(values, 3.0, first_generator)
    second_noise, second_output = add_awgn_torch(values, 3.0, second_generator)

    assert first_noise.dtype is torch.complex64
    assert first_output.dtype is torch.complex64
    torch.testing.assert_close(first_noise, second_noise, rtol=0, atol=0)
    torch.testing.assert_close(first_output, second_output, rtol=0, atol=0)
