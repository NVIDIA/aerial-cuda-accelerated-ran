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

"""Scheduler configuration retains only the selected policy's validated settings."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

import aerial_sls as sls
import aerial_sls.scheduler as scheduler_package
from aerial_sls import RuntimeContext, api
from aerial_sls.scheduler.baseline.config import BaselineParameters
from aerial_sls.scheduler.config import Scheduler, resolve_scheduler
from aerial_sls.scheduler.greedy.config import GreedyParameters


def test_scheduler_is_the_public_configuration_boundary() -> None:
    assert sls.Scheduler is api.Scheduler is scheduler_package.Scheduler is Scheduler
    for module in (sls, api, scheduler_package):
        assert not hasattr(module, "BaselineSchedulerConfig")
        assert not hasattr(module, "BaselineParameters")


def test_scheduler_defaults_preserve_shared_settings_without_inactive_parameters() -> None:
    scheduler = Scheduler()

    assert scheduler.algorithm == "greedy"
    assert scheduler.allocation_size_rbs == 16
    assert scheduler.max_total_ues == 16
    assert scheduler.max_mu_ues == 64
    assert scheduler.num_threads == 0
    assert scheduler.dl_report_source is None
    assert scheduler.ul_report_source is None
    assert scheduler.parameters == GreedyParameters()
    assert Scheduler(parameters={}).parameters == GreedyParameters()
    assert Scheduler(algorithm="baseline").parameters == BaselineParameters()
    baseline = Scheduler(algorithm="baseline").parameters
    assert isinstance(baseline, BaselineParameters)
    assert baseline.max_layers_per_allocation == 16
    assert baseline.underfill_strategy == "zero-pad"
    assert baseline.precoding_size_rbs == 1


@pytest.mark.parametrize("size", [1, 2, 4, 8, 16])
def test_baseline_accepts_supported_precoding_sizes(size: int) -> None:
    scheduler = Scheduler(algorithm="baseline", parameters={"precoding_size_rbs": size})
    assert isinstance(scheduler.parameters, BaselineParameters)
    assert scheduler.parameters.precoding_size_rbs == size


@pytest.mark.parametrize("size", [0, 3, 32, 1.0, True, None])
def test_baseline_rejects_unsupported_precoding_sizes(size: int | float | bool | None) -> None:
    with pytest.raises(ValueError, match="precoding_size_rbs"):
        Scheduler(algorithm="baseline", parameters={"precoding_size_rbs": size})


@pytest.mark.parametrize("algorithm", ["greedy", "baseline"])
def test_scheduler_defaults_to_trace_regularization_for_both_policies(algorithm: str) -> None:
    """Both policies use the same default dimensionless trace coefficient.

    Args:
        algorithm: Scheduler policy whose public default is checked.
    """
    assert Scheduler(algorithm=algorithm).parameters.rzf_regularization == 0.01


def test_obsolete_greedy_selector_is_rejected() -> None:
    """Only the current policy name is accepted by the public configuration."""
    with pytest.raises(ValueError, match="unsupported scheduler algorithm 'pf_greedy'"):
        Scheduler(algorithm="pf_greedy")


@pytest.mark.parametrize("field", ["rzf_regularization", "min_rcond"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "0.1"])
def test_greedy_spatial_settings_require_positive_finite_numbers(
    field: str, value: int | float | bool | str
) -> None:
    """Reject unusable spatial controls at the public configuration boundary.

    Args:
        field: Greedy spatial setting under validation.
        value: Invalid value supplied through the public API.
    """
    with pytest.raises(ValueError, match=field):
        Scheduler(parameters={field: value})


def test_greedy_conditioning_threshold_cannot_exceed_one() -> None:
    """A reciprocal condition number is at most one."""
    parameters = Scheduler(parameters={"min_rcond": 1}).parameters
    assert isinstance(parameters, GreedyParameters)
    assert parameters.min_rcond == 1
    with pytest.raises(ValueError, match="min_rcond"):
        Scheduler(parameters={"min_rcond": 1.01})


def test_total_ue_limit_is_shared_by_both_downlink_policies() -> None:
    greedy = Scheduler(max_total_ues=7)
    baseline = Scheduler(algorithm="baseline", max_total_ues=7)

    assert greedy.max_total_ues == 7
    assert baseline.max_total_ues == 7
    assert not hasattr(baseline.parameters, "max_total_ues")


@pytest.mark.parametrize("capacity", [0, -1, 1.5, 1.0, True, False])
def test_total_ue_limit_requires_a_positive_non_boolean_integer(
    capacity: int | float | bool,
) -> None:
    with pytest.raises(ValueError, match="max_total_ues must be a positive integer"):
        Scheduler(max_total_ues=capacity)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


def test_baseline_parameters_are_an_immutable_snapshot_of_the_input_mapping() -> None:
    supplied = {
        "pf_window_slots": 23,
        "rzf_regularization": 0.01,
        "max_layers_per_allocation": 8,
    }
    scheduler = Scheduler(algorithm="baseline", parameters=supplied)
    supplied["pf_window_slots"] = 99

    assert scheduler.parameters == BaselineParameters(23, 0.01, 8)
    with pytest.raises(FrozenInstanceError):
        scheduler.parameters.pf_window_slots = 99  # ty: ignore[invalid-assignment]  # Exercise invalid input validation.


def test_resolved_parameters_can_only_be_reused_for_the_matching_policy() -> None:
    parameters = BaselineParameters(pf_window_slots=7)
    assert Scheduler(algorithm="baseline", parameters=parameters).parameters is parameters
    with pytest.raises((TypeError, ValueError), match="greedy"):
        Scheduler(parameters=parameters)


@pytest.mark.parametrize("exponent", [-1, float("nan"), float("inf"), -float("inf"), True, "1"])
def test_greedy_rejects_invalid_pf_exponents(exponent: int | float | bool | str) -> None:
    with pytest.raises(ValueError, match="pf_exponent must be a finite, nonnegative number"):
        Scheduler(parameters={"pf_exponent": exponent})


@pytest.mark.parametrize("exponent", [0, 0.5, 1.0, 2])
def test_greedy_parameters_preserve_valid_exponents_as_an_immutable_snapshot(
    exponent: int | float,
) -> None:
    supplied = {"pf_exponent": exponent}
    scheduler = Scheduler(parameters=supplied)
    supplied["pf_exponent"] = 99

    assert scheduler.parameters == GreedyParameters(pf_exponent=exponent)
    with pytest.raises(FrozenInstanceError):
        scheduler.parameters.pf_exponent = 99  # ty: ignore[invalid-assignment]  # Exercise invalid input validation.
    with pytest.raises(TypeError, match="pf_exponent"):
        Scheduler(algorithm="baseline", parameters={"pf_exponent": exponent})


@pytest.mark.parametrize("parameters", [{"max_total_ues": 2}, {"unknown": 1}])
def test_greedy_rejects_shared_or_unknown_policy_parameters(parameters: dict[str, int]) -> None:
    with pytest.raises(TypeError, match=next(iter(parameters))):
        Scheduler(parameters=parameters)


@pytest.mark.parametrize("parameters", [1, [], SimpleNamespace(max_total_ues=2)])
def test_baseline_rejects_unrecognized_parameter_containers(
    parameters: int | list[object] | SimpleNamespace,
) -> None:
    with pytest.raises(TypeError, match="parameters"):
        Scheduler(algorithm="baseline", parameters=parameters)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


@pytest.mark.parametrize("field", ["max_total_ues", "max_mu_ues", "band_offset", "unknown"])
def test_baseline_rejects_shared_obsolete_and_unknown_parameter_names(field: str) -> None:
    with pytest.raises(TypeError, match=field):
        Scheduler(algorithm="baseline", parameters={field: 2})


@pytest.mark.parametrize(
    "field",
    [
        "pf_exponent",
        "min_rcond",
        "pf_window_slots",
        "rzf_regularization",
        "max_layers_per_allocation",
        "underfill_strategy",
        "precoding_size_rbs",
        "baseline",
    ],
)
def test_scheduler_rejects_policy_fields_outside_parameters(field: str) -> None:
    with pytest.raises(TypeError, match=field):
        Scheduler(**{field: 2})  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


@pytest.mark.parametrize("limit", [0, 1.5, True])
def test_baseline_requires_a_positive_integer_layer_limit(limit: int | float | bool) -> None:
    with pytest.raises(ValueError, match="max_layers_per_allocation"):
        Scheduler(algorithm="baseline", parameters={"max_layers_per_allocation": limit})


@pytest.mark.parametrize("strategy", ["mcs-reduce", "power-boost", "zero_pad", None, False])
def test_baseline_accepts_only_zero_padding(strategy: str | bool | None) -> None:
    with pytest.raises(ValueError, match="underfill_strategy must be 'zero-pad'"):
        Scheduler(algorithm="baseline", parameters={"underfill_strategy": strategy})


@pytest.mark.parametrize(
    "scheduler",
    [
        Scheduler(),
        Scheduler(parameters={"pf_exponent": 0.5}),
        Scheduler(algorithm="baseline"),
        Scheduler(
            algorithm="baseline",
            max_total_ues=7,
            max_mu_ues=8,
            parameters={"pf_window_slots": 23, "rzf_regularization": 0.01},
        ),
    ],
)
def test_runtime_uses_the_resolved_scheduler_configuration(scheduler: Scheduler) -> None:
    params = sls.Simulation(
        scene=sls.Scene(num_tiers=0, num_ues_cell=2),
        channel=sls.Channel(backend="native"),
        scheduler=scheduler,
        runtime=RuntimeContext(device="cpu"),
    ).build_params(1)

    assert params.scheduler is scheduler
    if scheduler.algorithm == "greedy":
        assert isinstance(scheduler.parameters, GreedyParameters)
        expected_exponent = scheduler.parameters.pf_exponent
    else:
        expected_exponent = 1.0
    assert params.alpha_sched == expected_exponent
    assert params.max_num_ues_mu_mimo == scheduler.max_mu_ues
    for removed in (
        "scheduler_algorithm",
        "scheduler_pf_window_slots",
        "scheduler_rzf_regularization",
        "scheduler_max_total_ues",
    ):
        assert not hasattr(params, removed)


@pytest.mark.parametrize(
    ("section", "error_type", "message"),
    [
        (
            {"algorithm": "missing", "baseline": None, "unknown": 1},
            TypeError,
            "[scheduler.baseline] must be a table",
        ),
        (
            {"algorithm": "missing", "pf_window_slots": 1, "unknown": 1},
            ValueError,
            "[scheduler] key(s) ['pf_window_slots'] belong under ['scheduler.baseline']",
        ),
        (
            {"algorithm": "missing", "unknown": 1},
            ValueError,
            "unknown [scheduler] key(s) or subsection(s): ['unknown']",
        ),
    ],
)
def test_scheduler_resolution_preserves_configuration_error_precedence(
    section,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type) as error:
        resolve_scheduler(section)

    assert str(error.value) == message
