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

"""Keep donor case-number branching at configuration resolution boundaries."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from aerial_lls.case_policy import (
    PerformanceAcceptancePolicy,
    resolve_pdsch_acceptance_policy,
    resolve_pusch_artifact_profile,
    resolve_pusch_performance_policy,
    resolve_srs_policies,
    resolve_ulmix_artifact_profile,
)
from aerial_lls.catalogs.mixed_uplink.naming import ulmix_configuration_path
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "src" / "aerial_lls"
NUMERICAL_NAMES = {
    "workflow.py",
    "transmitter.py",
    "receiver.py",
    "equalizer.py",
    "demapper.py",
    "detector.py",
    "channel_estimator.py",
    "performance.py",
}


def _mentions_case_id(node: ast.AST) -> bool:
    return any(
        isinstance(value, ast.Name)
        and "case_id" in value.id.lower()
        or isinstance(value, ast.Attribute)
        and "case_id" in value.attr.lower()
        for value in ast.walk(node)
    )


def _authored_case_literal(node: ast.AST) -> bool:
    return any(
        isinstance(value, ast.Constant)
        and isinstance(value.value, int)
        and not isinstance(value.value, bool)
        and value.value >= 100
        for value in ast.walk(node)
    )


def test_resolved_execution_and_artifacts_do_not_branch_on_case_numbers() -> None:
    targets = {
        *ROOT.joinpath("artifacts").rglob("*.py"),
        *(
            path
            for path in ROOT.rglob("*.py")
            if path.name in NUMERICAL_NAMES
            and "catalogs" not in path.parts
            and "config" not in path.parts
        ),
    }
    failures: list[str] = []
    for path in sorted(targets):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Compare)
                and _mentions_case_id(node)
                and _authored_case_literal(node)
            ):
                failures.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not failures, (
        "resolve case-number behavior into a typed policy before execution: "
        + ", ".join(failures)
    )


def test_ulmix_configuration_filename_policy_is_catalog_owned(tmp_path: Path) -> None:
    assert ulmix_configuration_path(tmp_path, 504).name == "Cfg_0504.yaml"
    assert ulmix_configuration_path(tmp_path, 21423).name == "Cfg_ULMIX_21423.yaml"


def test_representative_case_policies_are_explicit() -> None:
    srs_execution, srs_artifact = resolve_srs_policies(8801)
    assert srs_execution.initial_matrix_rng_offset == 0
    assert resolve_srs_policies(8161)[0].artifact_receiver == "reference"
    assert srs_artifact.srs_sparse_pdu_start is None

    pusch = resolve_pusch_artifact_profile(7705)
    assert dict(pusch.pusch_invalid_fapi_overrides)["pduIndex"] == 2**32 - 1
    assert resolve_pusch_artifact_profile(7324).pusch_include_static_slot

    assert resolve_ulmix_artifact_profile(504).ulmix_writer == "case_504"
    assert resolve_ulmix_artifact_profile(21423).ulmix_high_case_carrier_ports
    assert resolve_ulmix_artifact_profile(21475).ulmix_high_case_carrier_ports
    assert not resolve_ulmix_artifact_profile(21476).ulmix_high_case_carrier_ports
    assert resolve_ulmix_artifact_profile(21523).ulmix_high_case_carrier_ports

    assert resolve_pdsch_acceptance_policy(3354).compliance_bypass
    assert (
        resolve_pdsch_acceptance_policy(3270).allow_multi_user_detection_bypass is False
    )

    assert resolve_pusch_performance_policy(7051).metric == "CSI1 BER"
    assert resolve_pusch_performance_policy(7911).maximum_cfo_error_hz == 50.0
    assert resolve_pusch_performance_policy(7701).maximum_error_rate == 0.5
    assert resolve_pusch_performance_policy(7737).maximum_error_rate == 0.5
    assert resolve_pusch_performance_policy(7738).maximum_error_rate == 0.5
    assert resolve_pusch_performance_policy(7737).strict_error_rate
    assert resolve_pusch_performance_policy(7738).strict_error_rate
    assert resolve_pusch_performance_policy(7748).maximum_error_rate == 0.5


def test_mode10_high_snr_relaxation_is_case_and_snr_scoped() -> None:
    def point(
        snr_db: float,
        sinr_error_db: float,
        post_eq_sinr_error_db: float,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            snr_db=snr_db,
            cfo_error_hz=0.0,
            timing_error_microseconds=0.0,
            sinr_error_db=sinr_error_db,
            post_eq_sinr_error_db=post_eq_sinr_error_db,
        )

    tdlb = resolve_pusch_performance_policy(7913)
    assert tdlb.failed(point(29.75, 3.4, 2.5))
    assert not tdlb.failed(point(30.0, 3.4, 2.5))
    assert tdlb.failed(point(30.0, 3.6, 2.5))

    tdlc = resolve_pusch_performance_policy(7918)
    assert tdlc.failed(point(23.75, 6.0, 5.0))
    assert not tdlc.failed(point(24.0, 12.4, 9.9))
    assert tdlc.failed(point(24.0, 12.6, 9.9))

    awgn = resolve_pusch_performance_policy(7911)
    assert awgn.failed(point(30.0, 3.1, 2.0))


@pytest.mark.parametrize(
    "metric,field",
    [
        ("TBER", "tber"),
        ("CSI1 BER", "csi1_ber"),
        ("CSI2 BER", "csi2_ber"),
    ],
)
@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), -0.01, 1.01]
)
def test_acceptance_rejects_invalid_active_rates(
    metric: str, field: str, value: float
) -> None:
    policy = PerformanceAcceptancePolicy(metric=metric)
    assert policy.failed(SimpleNamespace(**{field: value}))


@pytest.mark.parametrize(
    "field",
    [
        "cfo_error_hz",
        "timing_error_microseconds",
        "sinr_error_db",
        "post_eq_sinr_error_db",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), -0.01])
def test_acceptance_rejects_invalid_active_measurement_errors(
    field: str, value: float
) -> None:
    point = SimpleNamespace(
        cfo_error_hz=0.0,
        timing_error_microseconds=0.0,
        sinr_error_db=0.0,
        post_eq_sinr_error_db=0.0,
    )
    setattr(point, field, value)
    assert resolve_pusch_performance_policy(7911).failed(point)


@pytest.mark.parametrize(
    "strict,rate,failed",
    [
        (False, 0.5, False),
        (True, 0.5, True),
        (True, 0.49, False),
        (False, 0.51, True),
    ],
)
def test_acceptance_preserves_rate_threshold_semantics(
    strict: bool, rate: float, failed: bool
) -> None:
    policy = PerformanceAcceptancePolicy(strict_error_rate=strict)
    assert policy.failed(SimpleNamespace(tber=rate)) is failed


def test_acceptance_ignores_inactive_metrics_and_transport_counters() -> None:
    point = SimpleNamespace(
        tber=float("nan"),
        csi1_ber=0.0,
        csi2_ber=float("nan"),
        cfo_error_hz=float("nan"),
        transport_blocks=0,
    )
    assert not resolve_pusch_performance_policy(7051).failed(point)
    point.cfo_error_hz = 50.0
    point.timing_error_microseconds = 0.25
    point.sinr_error_db = 3.0
    point.post_eq_sinr_error_db = 3.0
    point.channel_estimation_nmse_db = -20.0
    assert not resolve_pusch_performance_policy(7911).failed(point)
