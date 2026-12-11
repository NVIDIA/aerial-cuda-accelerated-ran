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

"""Capability and validation evidence scoped to execution signatures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .execution_signature import ExecutionSignature


@dataclass(frozen=True, slots=True)
class CapabilityBackendDecision:
    requested: str
    selected: Literal["eager", "graph"]
    reason: str
    capability: SignatureCapability | None = None


@dataclass(frozen=True, slots=True)
class SignatureCapability:
    signature: ExecutionSignature
    executor: Literal["eager", "graph"] = "eager"
    graph_supported: bool = False
    batch_axes: tuple[str, ...] = ()
    stream_policy: str = "serial"
    cache_budget_bytes: int | None = None
    workspace_budget_bytes: int | None = None
    result_lease_policy: str = "next_run_attempt_or_reset"
    evidence: tuple[str, ...] = ()
    graph_rejection_reason: str | None = None
    level: Literal[
        "prepared_eager", "graph_stage", "graph_slot", "eager_only", "unsupported"
    ] = "eager_only"
    schema: str = "lls.signature-capability.v1"

    def __post_init__(self) -> None:
        if self.level in ("graph_stage", "graph_slot") and not self.graph_supported:
            raise ValueError("graph capability level requires accepted graph support")
        if self.graph_supported and self.level == "eager_only":
            object.__setattr__(self, "level", "graph_stage")
        if self.executor == "graph" and not self.graph_supported:
            raise ValueError("graph executor requires accepted graph support")
        if not self.graph_supported and not self.graph_rejection_reason:
            raise ValueError("eager-only signature requires a graph rejection reason")
        for budget in (self.cache_budget_bytes, self.workspace_budget_bytes):
            if budget is not None and budget < 0:
                raise ValueError("signature memory budgets must be nonnegative")


class SignatureCapabilityRegistry:
    """Fail-closed registry keyed by the full execution signature."""

    def __init__(self) -> None:
        self._values: dict[str, SignatureCapability] = {}

    def register(self, capability: SignatureCapability) -> None:
        key = capability.signature.cache_key
        previous = self._values.get(key)
        if previous is not None and previous != capability:
            raise ValueError("execution signature capability is already registered")
        self._values[key] = capability

    def require(
        self,
        signature: ExecutionSignature,
        *,
        backend: Literal["eager", "graph"] = "eager",
        batch_axes: tuple[str, ...] = (),
    ) -> SignatureCapability:
        try:
            capability = self._values[signature.cache_key]
        except KeyError as error:
            raise RuntimeError(
                "execution signature has no accepted capability"
            ) from error
        if backend == "graph" and not capability.graph_supported:
            raise RuntimeError("execution signature has no accepted graph capability")
        if any(value not in capability.batch_axes for value in batch_axes):
            raise RuntimeError("execution signature has no accepted batch capability")
        return capability

    def select(
        self,
        signature: ExecutionSignature,
        *,
        requested: Literal["original", "prepared", "graph", "auto"],
    ) -> CapabilityBackendDecision:
        """Select graph only for an explicitly registered accepted signature."""

        capability = self._values.get(signature.cache_key)
        if requested in ("original", "prepared"):
            return CapabilityBackendDecision(
                requested=requested,
                selected="eager",
                reason=f"authoritative {requested}",
                capability=capability,
            )
        if capability is None:
            if requested == "graph":
                raise RuntimeError(
                    "forced graph signature has no registered qualification"
                )
            return CapabilityBackendDecision(
                requested=requested,
                selected="eager",
                reason="unregistered signature is fail-closed",
                capability=None,
            )
        if not capability.graph_supported:
            if requested == "graph":
                raise RuntimeError(
                    "execution signature has no accepted graph capability"
                )
            return CapabilityBackendDecision(
                requested=requested,
                selected="eager",
                reason=capability.graph_rejection_reason or "signature is eager-only",
                capability=capability,
            )
        return CapabilityBackendDecision(
            requested=requested,
            selected="graph",
            reason="accepted signature capability",
            capability=capability,
        )

    @property
    def capabilities(self) -> tuple[SignatureCapability, ...]:
        return tuple(self._values[key] for key in sorted(self._values))


__all__ = [
    "CapabilityBackendDecision",
    "SignatureCapability",
    "SignatureCapabilityRegistry",
]
