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

"""Fail-closed registry for explicitly accepted host numerical islands."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator

from .policy import ExecutionPolicy
from .telemetry import RuntimeTelemetry

_ACTIVE_HOST_BOUNDARY: ContextVar[tuple[ExecutionPolicy, RuntimeTelemetry] | None] = (
    ContextVar("lls_active_host_numerical_boundary", default=None)
)


@dataclass(frozen=True, slots=True)
class HostNumericalException:
    name: str
    owner: str
    reason: str
    retirement_condition: str

    def __post_init__(self) -> None:
        if not all((self.name, self.owner, self.reason, self.retirement_condition)):
            raise ValueError("host numerical exception fields must not be empty")


class HostNumericalBoundaryRegistry:
    def __init__(self, exceptions: tuple[HostNumericalException, ...] = ()) -> None:
        if len({value.name for value in exceptions}) != len(exceptions):
            raise ValueError("host numerical exception names must be unique")
        self._exceptions = {value.name: value for value in exceptions}

    def require(
        self,
        policy: ExecutionPolicy,
        name: str,
        telemetry: RuntimeTelemetry | None = None,
    ) -> HostNumericalException:
        if policy.host_numerical_compatibility == "forbid":
            raise RuntimeError(
                f"execution policy forbids host numerical boundary {name!r}"
            )
        if policy.host_numerical_compatibility not in {"registered", name}:
            raise RuntimeError(
                "execution policy selected a different host numerical exception"
            )
        try:
            exception = self._exceptions[name]
        except KeyError as error:
            raise RuntimeError(
                f"host numerical boundary {name!r} is not registered"
            ) from error
        if telemetry is not None:
            telemetry.increment("host_numerical_boundary_count")
            telemetry.increment(f"host_numerical_boundary_count.{name}")
        return exception

    @contextmanager
    def enter(
        self,
        policy: ExecutionPolicy,
        name: str,
        telemetry: RuntimeTelemetry | None = None,
    ) -> Iterator[HostNumericalException]:
        yield self.require(policy, name, telemetry)


REFERENCE_HOST_NUMERICAL_EXCEPTIONS = (
    HostNumericalException(
        name="reference-flat-channel-reduction",
        owner="radio-link",
        reason="Preserve the frozen exact flat-channel accumulation order.",
        retirement_condition="Retire after the device reduction matches exact artifacts and traces.",
    ),
    HostNumericalException(
        name="reference-runsim-ofdm-fronthaul",
        owner="RUNSIM PHY-RU/fronthaul",
        reason="Preserve reference FFT and O-RAN compression bit layouts.",
        retirement_condition="Retire after tensor-native FFT/compression matches every split profile.",
    ),
    HostNumericalException(
        name="reference-prach-rate-conversion",
        owner="PRACH",
        reason="Preserve the non-native-rate reference conversion.",
        retirement_condition="Retire after the device implementation matches accepted PRACH artifacts.",
    ),
    HostNumericalException(
        name="reference-control-channel-decode",
        owner="PDCCH/SSB UE high-PHY",
        reason="Preserve accepted CA-SCL DCI and BCH reference decoding.",
        retirement_condition="Retire after a device Polar/BCH decoder meets exact parity.",
    ),
    HostNumericalException(
        name="receiver-final-decision-scalar",
        owner="receiving high-PHY",
        reason="Publish bounded final syndrome, detection, and HARQ decisions.",
        retirement_condition="Retire as device-side loop control removes each scalar synchronization.",
    ),
)

REFERENCE_HOST_NUMERICAL_BOUNDARIES = HostNumericalBoundaryRegistry(
    REFERENCE_HOST_NUMERICAL_EXCEPTIONS
)


@contextmanager
def activate_host_numerical_policy(
    policy: ExecutionPolicy, telemetry: RuntimeTelemetry
) -> Iterator[None]:
    """Bind the plan policy used by production host-reference entries."""

    token = _ACTIVE_HOST_BOUNDARY.set((policy, telemetry))
    try:
        yield
    finally:
        _ACTIVE_HOST_BOUNDARY.reset(token)


@contextmanager
def enter_registered_host_numerical_boundary(
    name: str,
) -> Iterator[HostNumericalException | None]:
    """Enforce and count a registered boundary during prepared execution.

    Direct configuration/oracle utility calls outside a prepared numerical
    plan remain usable and are not reported as production execution.
    """

    active = _ACTIVE_HOST_BOUNDARY.get()
    if active is None:
        yield None
        return
    policy, telemetry = active
    with REFERENCE_HOST_NUMERICAL_BOUNDARIES.enter(
        policy, name, telemetry
    ) as exception:
        yield exception


__all__ = [
    "HostNumericalBoundaryRegistry",
    "HostNumericalException",
    "activate_host_numerical_policy",
    "enter_registered_host_numerical_boundary",
    "REFERENCE_HOST_NUMERICAL_BOUNDARIES",
    "REFERENCE_HOST_NUMERICAL_EXCEPTIONS",
]
