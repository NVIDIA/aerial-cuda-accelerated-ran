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

"""Shadow-validation transaction for the accepted LLS RNG schedule."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal

import torch

from .rng import (
    RngAudit,
    RngTraceEvent,
    ThreefrySnapshot,
    ThreefryStream,
    rng_stream_authority,
)


class RngParityError(RuntimeError):
    """The observed plan-local RNG schedule did not close at its result."""


@dataclass(frozen=True, slots=True)
class RngState:
    seed: int = 0
    offset: int = 0
    version: int = 0


@dataclass(frozen=True, slots=True)
class RngTransactionResult:
    state: RngState
    events: tuple[RngTraceEvent, ...]


class RngTransaction:
    """Own candidate stream mutation and stage one session RNG cursor.

    Streams remain physically attached to prepared numerical plans, but every
    mutation is claimed by the active session transaction before it occurs.
    The transaction owns the pre-run snapshots, draw schedule, validation,
    rollback, and committed logical cursor. This preserves LLS's explicit
    reset/seek order without leaving component-local RNG state authoritative.
    """

    _DRAW_OPERATIONS = frozenset({"raw", "uniform", "normal", "payload_bits"})

    def __init__(self, committed: RngState) -> None:
        self.committed = committed
        self.audit = RngAudit()
        self._owned_streams: dict[ThreefryStream, ThreefrySnapshot] = {}
        self._candidate: RngState | None = None
        self._status: Literal["open", "validated", "committed", "aborted"] = "open"

    @property
    def status(self) -> str:
        return self._status

    @property
    def candidate_state(self) -> RngState:
        if self._status != "validated" or self._candidate is None:
            raise RuntimeError("RNG candidate state is not validated")
        return self._candidate

    @contextmanager
    def capture(self) -> Iterator[RngTransaction]:
        if self._status != "open":
            raise RuntimeError("RNG transaction capture requires open state")
        with rng_stream_authority(self._claim_stream), self.audit.capture():
            yield self

    @property
    def owned_stream_count(self) -> int:
        return len(self._owned_streams)

    def _claim_stream(self, stream: ThreefryStream) -> None:
        if self._status != "open":
            raise RuntimeError("RNG stream mutation requires an open transaction")
        if stream not in self._owned_streams:
            self._owned_streams[stream] = stream.snapshot()

    def validate_final_offset(self, expected: torch.Tensor) -> None:
        if self._status != "open":
            raise RuntimeError("RNG transaction validation requires open state")
        if expected.numel() != 1:
            raise RngParityError("accepted RNG final offset must be scalar")
        expected_offset = int(expected.item())
        events = self.audit.events
        self._validate_boundaries(events)
        matching_draw = next(
            (
                event
                for event in reversed(events)
                if event.after_offset == expected_offset
                and event.operation in self._DRAW_OPERATIONS
            ),
            None,
        )
        matching = matching_draw or next(
            (
                event
                for event in reversed(events)
                if event.after_offset == expected_offset
            ),
            None,
        )
        if matching is None:
            raise RngParityError(
                "accepted RNG final offset does not match an observed boundary: "
                f"offset={expected_offset}"
            )
        self._candidate = RngState(
            seed=matching.seed,
            offset=expected_offset,
            version=self.committed.version + 1,
        )
        self._status = "validated"

    def validate_without_trace(self) -> None:
        """Advance only the version for a non-numerical contract fake."""

        if self._status != "open":
            raise RuntimeError("RNG transaction validation requires open state")
        self._candidate = RngState(
            seed=self.committed.seed,
            offset=self.committed.offset,
            version=self.committed.version + 1,
        )
        self._status = "validated"

    @classmethod
    def _validate_boundaries(cls, events: tuple[RngTraceEvent, ...]) -> None:
        if not events:
            raise RngParityError("accepted execution produced no audited RNG events")
        offsets: dict[int, int] = {}
        for event in events:
            prior = offsets.get(event.stream_index)
            if prior is not None and event.before_offset != prior:
                raise RngParityError(
                    f"RNG stream {event.stream_index} has a discontinuous boundary"
                )
            if event.operation in cls._DRAW_OPERATIONS:
                if event.after_offset - event.before_offset != event.count:
                    raise RngParityError(
                        f"RNG draw {event.site} consumed an unexpected count"
                    )
            elif event.operation == "reset" and event.after_offset != 0:
                raise RngParityError("RNG reset did not return to offset zero")
            offsets[event.stream_index] = event.after_offset

    def commit(self) -> RngTransactionResult:
        result = self._prepare_commit()
        self._mark_committed()
        return result

    def _prepare_commit(self) -> RngTransactionResult:
        if self._status != "validated" or self._candidate is None:
            raise RuntimeError("RNG transaction must validate before commit")
        return RngTransactionResult(self._candidate, self.audit.events)

    def _mark_committed(self) -> None:
        if self._status != "validated":
            raise RuntimeError("RNG transaction must validate before commit")
        self._status = "committed"

    def abort(self) -> None:
        if self._status == "committed":
            raise RuntimeError("a committed RNG transaction cannot abort")
        for stream, snapshot in self._owned_streams.items():
            # Restore after the authority context has exited, so rollback does
            # not recursively claim the stream it is restoring.
            stream.restore(snapshot)
        self._candidate = None
        self._status = "aborted"


__all__ = [
    "RngParityError",
    "RngState",
    "RngTransaction",
    "RngTransactionResult",
]
