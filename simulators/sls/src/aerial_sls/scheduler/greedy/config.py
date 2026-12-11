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

"""Parameter schema owned by the greedy proportional-fair scheduler."""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...sim_params import SimParams


@dataclass(frozen=True)
class GreedyParameters:
    """Configure greedy proportional-fair scoring and downlink spatial selection.

    Args:
        pf_exponent: Finite, nonnegative, dimensionless exponent applied to
            accumulated scheduled throughput in the PF denominator. The default
            is 1.0; zero removes throughput history from the scheduling metric.
        rzf_regularization: Positive finite dimensionless coefficient multiplying
            the real trace of the downlink channel Gram matrix to obtain its
            diagonal regularization, default ``0.01``.
        min_rcond: Minimum reciprocal 1-norm condition number of an unregularized
            downlink MU channel Gram matrix, in ``(0, 1]``, default ``0.01``. The
            ``conditioning_basis`` selects whether column powers are retained.
            Larger values reject more poorly conditioned groups. This and
            ``rzf_regularization`` apply to downlink only; uplink uses its
            existing receive beamformer.
        admission_metric: Downlink new-data PF numerator, independent of the
            channel model. The default, ``"nominal_tbs"``, uses one nominal
            allocation's TBS at the estimated MCS.
            It can admit a weak PRBG that lowers the complete transport block's
            capacity. ``"full_tb_delta"`` uses the supported bit count after a
            trial minus the count before the current PRBG, including MCS changes
            on previously assigned PRBGs. A seed or appended UE must gain
            capacity. MU trials must also improve the group's PF-weighted score;
            an existing member may lose capacity when other gains outweigh that
            loss. HARQ retransmissions retain their MCS and TBS under either rule.
        conditioning_basis: Downlink MU conditioning input, ``"full_power"``
            (default) or ``"directions"``, independent of
            the channel model. The default retains channel strengths in the
            Gram matrix. ``"directions"`` normalizes columns to unit power for
            the conditioning test, so orthogonal channels can pass despite
            unequal strengths. Zero columns and linearly dependent directions
            cannot pass. RZF and SINR evaluation retain the full channel powers;
            MCS support and PF admission requirements still apply.
        use_srs_channel: Whether to use reciprocal SRS channel directions and
            PRB variation with CSI-RS downlink quality and rank. Defaults to
            ``False``; enabling it requires downlink-only TDD with both sources
            and ``dl_report_source="csirs"``. It does not change the admission
            or conditioning policy.

    Raises:
        ValueError: A numeric parameter is boolean, nonnumeric, nonfinite or
            outside its range, a policy selector is unsupported, or
            ``use_srs_channel`` is not a boolean.
    """

    pf_exponent: float = 1.0
    rzf_regularization: float = 0.01
    min_rcond: float = 1e-2
    use_srs_channel: bool = False
    admission_metric: str = "nominal_tbs"
    conditioning_basis: str = "full_power"

    def __post_init__(self) -> None:
        """Validate scoring and precoding controls before constructing runtime state."""
        if type(self.use_srs_channel) is not bool:
            raise ValueError(f"use_srs_channel must be a boolean, got {self.use_srs_channel!r}")
        for name, choices in (
            ("admission_metric", ("nominal_tbs", "full_tb_delta")),
            ("conditioning_basis", ("full_power", "directions")),
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {value!r}")
        value = self.pf_exponent
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"pf_exponent must be a finite, nonnegative number, got {value!r}")
        for name, value, maximum in (
            ("rzf_regularization", self.rzf_regularization, math.inf),
            ("min_rcond", self.min_rcond, 1.0),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or not 0 < value <= maximum
            ):
                bound = " in (0, 1]" if maximum == 1.0 else ""
                raise ValueError(f"{name} must be a finite, positive number{bound}, got {value!r}")


def validate_srs_channel_config(
    parameters: GreedyParameters,
    *,
    is_tdd: bool,
    direction: str,
    dl_report_source: str | None,
    configured_sources: Collection[str],
) -> None:
    """Check the measurements required by the optional greedy SRS channel model.

    Args:
        parameters: Resolved greedy policy settings.
        is_tdd: Whether the simulation uses TDD channel reciprocity.
        direction: Payload direction, ``"dl"``, ``"ul"`` or ``"both"``.
        dl_report_source: Resolved source supplying downlink CQI and rank.
        configured_sources: Names of configured feedback sources.

    Returns:
        None. Disabled SRS channel estimation imposes no additional requirements.

    Raises:
        ValueError: Enabled SRS channel estimation lacks downlink-only TDD,
            either measurement source, or CSI-RS as the downlink report source.
    """
    if not parameters.use_srs_channel:
        return
    if not is_tdd or direction != "dl":
        raise ValueError("greedy use_srs_channel requires downlink-only TDD")
    for source in ("csirs", "srs"):
        if source not in configured_sources:
            raise ValueError(
                f"greedy use_srs_channel requires a configured {source!r} feedback process"
            )
    if dl_report_source != "csirs":
        raise ValueError("greedy use_srs_channel requires dl_report_source='csirs'")


def validate_srs_channel_runtime(p: SimParams) -> None:
    """Validate the greedy SRS configuration represented by runtime parameters.

    Args:
        p: Runtime parameters with resolved greedy settings and feedback processes.

    Returns:
        None. Disabled SRS channel estimation imposes no additional requirements.

    Raises:
        ValueError: Enabled SRS estimation lacks downlink-only TDD, both feedback
            sources, or CSI-RS as the downlink quality source.
    """
    assert isinstance(p.scheduler.parameters, GreedyParameters)
    validate_srs_channel_config(
        p.scheduler.parameters,
        is_tdd=p.simulation_mode in {3, 4, 5},
        direction=p.direction,
        dl_report_source=p.dl_report_source,
        configured_sources={process.source for process in p.feedback_processes},
    )
