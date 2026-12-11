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

"""Text output fanout shared by command and reporting adapters."""

from __future__ import annotations

from typing import Protocol


class _TextStream(Protocol):
    def write(self, value: str, /) -> int | None:
        """Write text to the stream."""
        ...

    def flush(self) -> None:
        """Flush buffered stream output."""
        ...


class Tee:
    """Write to every destination, flushing only when requested."""

    flush_on_write = False

    def __init__(self, *streams: _TextStream) -> None:
        self.streams = streams

    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value)
            if self.flush_on_write:
                stream.flush()
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


class FlushingTee(Tee):
    """Publish every write immediately for live performance reports."""

    flush_on_write = True
