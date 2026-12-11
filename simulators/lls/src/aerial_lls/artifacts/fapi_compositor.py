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

"""Typed in-memory composition for one mixed-slot FAPI artifact."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from aerial_lls.artifacts.h5_projection import (
    MemoryH5Document,
    capture_h5_documents,
)

FapiRenderer = Callable[[Path], object]


@dataclass(frozen=True, slots=True)
class FapiComponentProjection:
    """One channel-local typed dataset document used as compositor input."""

    role: str
    document: MemoryH5Document


class InMemoryH5ArtifactCompositor:
    """Compose and serialize one ordered HDF5 document exactly once."""

    def __init__(
        self,
        destination: Path | str,
        *,
        base_role: str,
        render_base: FapiRenderer,
    ) -> None:
        self.destination = Path(destination)
        base = self.capture_component(base_role, render_base)
        self.document = base.document
        self._emitted = False

    @staticmethod
    def capture_component(
        role: str,
        renderer: FapiRenderer,
    ) -> FapiComponentProjection:
        if not role:
            raise ValueError("FAPI component role cannot be empty")
        target = Path(f"aerial_lls-{role}-component.h5")
        with capture_h5_documents() as captured:
            renderer(target)
        if len(captured) != 1:
            raise ValueError(
                f"FAPI component {role!r} emitted {len(captured)} artifacts"
            )
        return FapiComponentProjection(role, captured[0])

    @contextmanager
    def component(
        self,
        role: str,
        renderer: FapiRenderer,
    ) -> Iterator[MemoryH5Document]:
        component = self.capture_component(role, renderer)
        try:
            yield component.document
        finally:
            component.document.close()

    def apply(self, callback: Callable[[MemoryH5Document], None]) -> None:
        callback(self.document)

    def emit(self) -> Path:
        if self._emitted:
            raise RuntimeError("mixed-slot FAPI projection was already emitted")
        self.document.write_to(self.destination)
        self.document.close()
        self._emitted = True
        return self.destination

    def __enter__(self) -> "InMemoryH5ArtifactCompositor":
        return self

    def __exit__(self, error_type, error, traceback) -> None:
        if error_type is None:
            self.emit()
        elif not self._emitted:
            self.document.close()


class MixedSlotFapiCompositor(InMemoryH5ArtifactCompositor):
    """Typed specialization for one aggregate mixed-slot FAPI envelope."""


__all__ = [
    "FapiComponentProjection",
    "InMemoryH5ArtifactCompositor",
    "MixedSlotFapiCompositor",
]
