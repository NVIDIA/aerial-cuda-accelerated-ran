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

"""Validate the measurements required by optional greedy SRS channel estimation."""

from __future__ import annotations

import pytest

from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.engine import validate_run_config
from aerial_sls.loader import ConfigError, load_blocks
from aerial_sls.scheduler.greedy.config import GreedyParameters
from aerial_sls.sim_params import SimParams


def _params(
    *,
    duplex: str = "TDD",
    direction: str = "dl",
    csi: Csi | tuple[Csi, ...] | None = None,
    dl_report_source: str | None = None,
) -> SimParams:
    return build_params(
        scene=Scene(num_tiers=0, num_ues_cell=1),
        channel=Channel(backend="native"),
        harq=Harq(),
        csi=(Csi(type="csirs"), Csi(type="srs")) if csi is None else csi,
        scheduler=Scheduler(
            parameters={"use_srs_channel": True}, dl_report_source=dl_report_source
        ),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=20),
        duplex=duplex,
        direction=direction,
        tdd_pattern="DDDSU" if duplex == "TDD" else "",
        num_slots=1,
        build_codebook=False,
        build_phy=False,
    )


@pytest.mark.parametrize("value", [0, 1, 1.0, "true", None])
def test_srs_channel_selection_requires_a_boolean(value: int | float | str | None) -> None:
    """Reject truthy non-booleans rather than silently enabling another model.

    Args:
        value: Invalid setting supplied at the public configuration boundary.
    """
    with pytest.raises(ValueError, match="use_srs_channel must be a boolean"):
        Scheduler(parameters={"use_srs_channel": value})


def test_srs_channel_selection_is_disabled_by_default() -> None:
    """Existing greedy configurations retain their selected-report model."""
    parameters = Scheduler().parameters
    assert isinstance(parameters, GreedyParameters)
    assert parameters.use_srs_channel is False


@pytest.mark.parametrize("use_srs", [False, True])
def test_channel_selection_does_not_change_admission_or_conditioning_defaults(
    use_srs: bool,
) -> None:
    """Channel selection preserves the explicit reference-policy defaults.

    Args:
        use_srs: Whether reciprocal SRS supplies the channel estimates.
    """
    params = Scheduler(parameters={"use_srs_channel": use_srs}).parameters
    assert isinstance(params, GreedyParameters)
    assert params.admission_metric == "nominal_tbs"
    assert params.conditioning_basis == "full_power"


@pytest.mark.parametrize("field", ["admission_metric", "conditioning_basis"])
@pytest.mark.parametrize("value", ["unknown", True, None])
def test_greedy_policy_selectors_reject_unsupported_values(
    field: str, value: str | bool | None
) -> None:
    """Reject unsupported policy names at the public configuration boundary.

    Args:
        field: Admission or conditioning selector.
        value: Invalid selector value.
    """
    with pytest.raises(ValueError, match=field):
        Scheduler(parameters={field: value})


@pytest.mark.parametrize("granularity", [None, "per_allocation", "wideband"])
def test_srs_channel_selection_preserves_greedy_cqi_granularity(granularity: str | None) -> None:
    """SRS channels do not change the UE's configured CQI reporting bandwidth.

    Args:
        granularity: Explicit CSI-RS CQI bandwidth, or None for greedy's default.
    """
    params = _params(csi=(Csi(type="csirs", cqi_granularity=granularity), Csi(type="srs")))
    validate_run_config(params)

    assert params.dl_report_source == "csirs"
    csirs = next(process for process in params.feedback_processes if process.source == "csirs")
    assert csirs.cqi_granularity == (granularity or "per_allocation")


@pytest.mark.parametrize(
    "kwargs",
    [{"duplex": "FDD"}, {"direction": "ul"}, {"direction": "both"}],
)
def test_srs_channel_selection_requires_downlink_only_tdd(kwargs: dict[str, str]) -> None:
    """Reject unsupported payload directions or absent reciprocity during build.

    Args:
        kwargs: Incompatible simulation settings.
    """
    with pytest.raises(ValueError, match="use_srs_channel requires downlink-only TDD"):
        _params(**kwargs)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


@pytest.mark.parametrize(
    ("csi", "missing_source"),
    [
        ((Csi(type="csirs"),), "srs"),
        ((Csi(type="perfect"), Csi(type="srs")), "csirs"),
    ],
)
def test_srs_channel_selection_requires_both_measurement_sources(
    csi: tuple[Csi] | tuple[Csi, Csi], missing_source: str
) -> None:
    """Name the missing process before any channel or PHY state is constructed.

    Args:
        csi: Configured feedback processes with one required source absent.
        missing_source: Source that must be named by the validation error.
    """
    with pytest.raises(ValueError, match=f"configured '{missing_source}' feedback process"):
        _params(csi=csi)


def test_srs_channel_selection_requires_csirs_downlink_quality() -> None:
    """Configuring both measurements does not permit another CQI source."""
    with pytest.raises(ValueError, match="use_srs_channel requires dl_report_source='csirs'"):
        _params(
            csi=(Csi(type="csirs"), Csi(type="srs"), Csi(type="perfect")),
            dl_report_source="perfect",
        )


def test_runtime_revalidates_srs_requirements_after_parameter_mutation() -> None:
    """A manually constructed runtime cannot bypass reciprocity requirements."""
    params = _params()
    params.simulation_mode = 1

    with pytest.raises(ValueError, match="use_srs_channel requires downlink-only TDD"):
        validate_run_config(params)


def test_srs_channel_selection_is_available_through_the_selected_toml_policy() -> None:
    """The loader resolves the flag in the greedy policy's own table."""
    blocks, _, _ = load_blocks(
        None,
        overrides={
            "scheduler.greedy.use_srs_channel": True,
            "scheduler.greedy.admission_metric": "full_tb_delta",
            "scheduler.greedy.conditioning_basis": "directions",
        },
    )

    assert blocks["scheduler"].parameters.use_srs_channel is True
    assert blocks["scheduler"].parameters.admission_metric == "full_tb_delta"
    assert blocks["scheduler"].parameters.conditioning_basis == "directions"
    with pytest.raises(ConfigError, match="use_srs_channel must be a boolean"):
        load_blocks(None, overrides={"scheduler.greedy.use_srs_channel": 1})
