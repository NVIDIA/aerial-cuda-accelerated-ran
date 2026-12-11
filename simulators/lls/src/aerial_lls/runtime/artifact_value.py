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

"""Workload-neutral immutable artifact values and explicit terminal sinks."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True, slots=True)
class CapturedArtifact:
    """One fully serialized artifact awaiting an explicit Block-3 sink."""

    path: Path
    payload: bytes
    media_type: str = "application/x-hdf5"


CapturedH5Artifact = CapturedArtifact
_CAPTURED_ARTIFACTS: ContextVar[list[CapturedArtifact] | None] = ContextVar(
    "lls_captured_artifacts", default=None
)


@contextmanager
def capture_h5_artifacts() -> Iterator[list[CapturedArtifact]]:
    """Capture compatibility writers into memory without filesystem I/O."""

    collector: list[CapturedArtifact] = []
    token = _CAPTURED_ARTIFACTS.set(collector)
    try:
        yield collector
    finally:
        _CAPTURED_ARTIFACTS.reset(token)


def captured_artifact_collector() -> list[CapturedArtifact] | None:
    return _CAPTURED_ARTIFACTS.get()


def emit_captured_h5(artifacts: tuple[CapturedArtifact, ...]) -> tuple[Path, ...]:
    """Persist immutable images at an explicit Block-3 boundary."""

    emitted = []
    for artifact in artifacts:
        write_artifact_bytes(
            artifact.path, artifact.payload, media_type=artifact.media_type
        )
        emitted.append(artifact.path)
    return tuple(emitted)


def relocate_captured_artifacts(
    artifacts: tuple[CapturedArtifact, ...], output_root: str | Path
) -> tuple[CapturedArtifact, ...]:
    """Bind relative numerical artifact names to a Block-3 destination."""

    root = Path(output_root)
    return tuple(
        artifact
        if artifact.path.is_absolute()
        else CapturedArtifact(
            root / artifact.path, artifact.payload, artifact.media_type
        )
        for artifact in artifacts
    )


def write_artifact_bytes(
    path: str | Path,
    payload: bytes,
    *,
    media_type: str = "application/octet-stream",
) -> Path:
    output = Path(path)
    collector = _CAPTURED_ARTIFACTS.get()
    artifact = CapturedArtifact(output, bytes(payload), media_type)
    if collector is not None:
        collector.append(artifact)
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(artifact.payload)
    return output


def write_artifact_text(
    path: str | Path,
    payload: str,
    *,
    media_type: str = "text/plain; charset=utf-8",
) -> Path:
    return write_artifact_bytes(path, payload.encode("utf-8"), media_type=media_type)


def artifact_capture_active() -> bool:
    return _CAPTURED_ARTIFACTS.get() is not None


def prepare_artifact_path(path: str | Path) -> Path:
    output = Path(path)
    if not artifact_capture_active():
        output.parent.mkdir(parents=True, exist_ok=True)
    return output


__all__ = [
    "CapturedArtifact",
    "CapturedH5Artifact",
    "artifact_capture_active",
    "capture_h5_artifacts",
    "captured_artifact_collector",
    "emit_captured_h5",
    "prepare_artifact_path",
    "relocate_captured_artifacts",
    "write_artifact_bytes",
    "write_artifact_text",
]
