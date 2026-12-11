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

"""Explicit asynchronous completion and accepted-result storage contracts."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Literal

import torch

from .policy import DeviceContext
from .streams import CompletionEventPool
from .telemetry import RuntimeTelemetry

CompletionState = Literal["pending", "complete", "released"]


class CompletionToken:
    """One event generation that guards an accepted GPU result.

    A token never shares an execution stream with another thread.  Consumers
    either synchronize the recorded event explicitly or enqueue a dependency
    on a consumer-owned stream.  Releasing an event is safe after either wait
    has captured its recorded generation.
    """

    __slots__ = (
        "_device",
        "_event",
        "_pool",
        "_telemetry",
        "_state",
        "_lock",
    )

    def __init__(
        self,
        *,
        device: torch.device,
        event: torch.cuda.Event | None,
        pool: CompletionEventPool | None,
        telemetry: RuntimeTelemetry,
        complete: bool,
    ) -> None:
        self._device = device
        self._event = event
        self._pool = pool
        self._telemetry = telemetry
        self._state: CompletionState = "complete" if complete else "pending"
        self._lock = Lock()

    @classmethod
    def completed(
        cls, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> CompletionToken:
        return cls.completed_for_device(context.device, telemetry)

    @classmethod
    def completed_for_device(
        cls,
        device: torch.device | str,
        telemetry: RuntimeTelemetry,
    ) -> CompletionToken:
        """Create a completed token for an already stable host/device value."""

        telemetry.increment("completion_token_count")
        telemetry.increment("completion_token_completed_count")
        return cls(
            device=torch.device(device),
            event=None,
            pool=None,
            telemetry=telemetry,
            complete=True,
        )

    @classmethod
    def record(
        cls,
        context: DeviceContext,
        pool: CompletionEventPool | None,
        telemetry: RuntimeTelemetry,
    ) -> CompletionToken:
        """Record producer completion and update the runtime counters.

        Args:
            context: Device and optional producer stream. On CUDA, an absent
                stream selects the current stream for this context's device.
            pool: Prepared event pool, or None for a result-owned event.
            telemetry: Counters for token publication, waits and release.

        CPU contexts return an already completed token.
        """
        if context.device.type != "cuda":
            return cls.completed(context, telemetry)
        producer_stream = context.stream
        if producer_stream is None:
            producer_stream = torch.cuda.current_stream(context.device)
        # Eager results may outlive arbitrarily many later calls. Their events
        # belong to the result instead of consuming prepared-runtime leases.
        event = torch.cuda.Event() if pool is None else pool.acquire()
        event.record(producer_stream)
        telemetry.increment("completion_token_count")
        telemetry.increment("completion_token_pending_count")
        return cls(
            device=context.device,
            event=event,
            pool=pool,
            telemetry=telemetry,
            complete=False,
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def state(self) -> CompletionState:
        with self._lock:
            return self._state

    @property
    def ready(self) -> bool:
        with self._lock:
            if self._state != "pending":
                return True
            assert self._event is not None
            return bool(self._event.query())

    def _release_locked(self) -> None:
        if self._event is not None:
            if self._pool is not None:
                self._pool.release(self._event)
            self._event = None
            self._pool = None
        self._state = "released"
        self._telemetry.increment("completion_token_release_count")

    def wait(self) -> None:
        """Wait on the host at an explicit consumer boundary."""

        with self._lock:
            if self._state != "pending":
                return
            assert self._event is not None
            with torch.cuda.device(self._device):
                self._event.synchronize()
            self._telemetry.increment("result_completion_wait_count")
            self._telemetry.increment("explicit_synchronization_count")
            self._release_locked()

    def wait_on(self, stream: torch.cuda.Stream) -> None:
        """Order a consumer-owned stream without a host synchronization."""

        if torch.device(stream.device) != self._device:
            raise ValueError("completion consumer stream belongs to another device")
        with self._lock:
            if self._state != "pending":
                return
            assert self._event is not None
            stream.wait_event(self._event)
            self._telemetry.increment("result_completion_stream_wait_count")
            self._release_locked()

    def release_if_ready(self) -> bool:
        """Return a completed event generation to its bounded pool."""

        with self._lock:
            if self._state != "pending":
                return True
            assert self._event is not None
            if not self._event.query():
                return False
            self._release_locked()
            return True

    def discard(self) -> None:
        """Retire an unpublished token without introducing a host wait."""

        with self._lock:
            if self._state == "pending":
                assert self._event is not None
                if self._pool is not None:
                    self._pool.retire(self._event)
                # CUDA releases an owned event asynchronously if still pending.
                self._event = None
                self._pool = None
                self._state = "released"
                self._telemetry.increment("completion_token_release_count")
                self._telemetry.increment("completion_token_discard_count")

    def __del__(self) -> None:
        # A caller may intentionally ignore an accepted result.  Abandoning
        # its event generation retires to its pool or releases its owned event
        # without a host wait.  Interpreter teardown may already have dismantled CUDA, so
        # this best-effort path must never raise.
        try:
            self.discard()
        except BaseException:
            pass


@dataclass(frozen=True, slots=True)
class ResultStorageDescriptor:
    """Public lifetime facts for storage backing an accepted execution."""

    kind: str
    owner: str
    valid_until: str
    device: str
    generation: int | None = None
    byte_count: int | None = None

    def __post_init__(self) -> None:
        if not self.kind or not self.owner or not self.valid_until:
            raise ValueError("result storage descriptor fields must not be empty")
        if self.generation is not None and self.generation < 0:
            raise ValueError("result storage generation must be non-negative")
        if self.byte_count is not None and self.byte_count < 0:
            raise ValueError("result storage byte count must be non-negative")

    @classmethod
    def from_execution(
        cls, execution: object, *, device: torch.device
    ) -> ResultStorageDescriptor:
        lease = getattr(execution, "lease", None)
        if lease is None:
            return cls(
                kind="owned_value",
                owner="accepted_execution",
                valid_until="accepted_result_release",
                device=str(device),
            )
        return cls(
            kind=str(getattr(lease, "storage", "workspace_view")),
            owner="prepared_plan",
            valid_until=str(getattr(lease, "valid_until", "accepted_result_release")),
            device=str(device),
            generation=int(getattr(lease, "generation", 0)),
        )


__all__ = ["CompletionState", "CompletionToken", "ResultStorageDescriptor"]
