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

"""Numerical-to-observer trace requests with no artifact-layer dependency."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True, slots=True)
class DeferredArtifactRequest:
    kind: str
    arguments: tuple[object, ...]
    keyword_arguments: tuple[tuple[str, object], ...] = ()
    schema: str = "lls.deferred-artifact-request.v1"

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("deferred artifact request requires a kind")
        keys = tuple(key for key, _value in self.keyword_arguments)
        if len(keys) != len(set(keys)):
            raise ValueError("deferred artifact keyword names must be unique")


_REQUESTS: ContextVar[list[DeferredArtifactRequest] | None] = ContextVar(
    "lls_deferred_artifact_requests", default=None
)


@contextmanager
def capture_artifact_requests() -> Iterator[list[DeferredArtifactRequest]]:
    collector: list[DeferredArtifactRequest] = []
    token = _REQUESTS.set(collector)
    try:
        yield collector
    finally:
        _REQUESTS.reset(token)


@contextmanager
def discard_artifact_requests() -> Iterator[list[DeferredArtifactRequest]]:
    """Accept declarations during reversible preflight without publishing."""

    with capture_artifact_requests() as collector:
        yield collector


def request_artifact(
    kind: str,
    *arguments: object,
    **keyword_arguments: object,
) -> bool:
    """Record an observer request and return whether a collector accepted it."""

    collector = _REQUESTS.get()
    if collector is None:
        return False
    collector.append(
        DeferredArtifactRequest(
            kind,
            tuple(arguments),
            tuple(sorted(keyword_arguments.items())),
        )
    )
    return True


__all__ = [
    "DeferredArtifactRequest",
    "capture_artifact_requests",
    "discard_artifact_requests",
    "request_artifact",
]
