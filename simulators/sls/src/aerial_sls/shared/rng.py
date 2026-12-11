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

"""Explicit generator ownership for seeded CPU channel and placement draws."""

from __future__ import annotations

import contextlib
from collections.abc import Generator

import torch

__all__ = ["cpu_draws", "draw_device", "make_generator"]


def draw_device(generator: torch.Generator | None) -> torch.device:
    """Return the required device for a generator-driven tensor factory."""
    return generator.device if generator is not None else torch.device("cpu")


@contextlib.contextmanager
def cpu_draws() -> Generator[None]:
    """Keep unqualified seeded draws on the host under an ambient CUDA context."""
    with torch.device("cpu"):
        yield


def make_generator(seed: int, device: torch.device | str | None = None) -> torch.Generator:
    """Return a ``torch.Generator`` seeded with ``seed``.

    Args:
        seed: integer seed (the fixed simulation seed / per-link ``linkseed``).
        device: Generator device; defaults to CPU, matching geometry and
            channel draw streams.

    Returns:
        A device-matched seeded generator.
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    return torch.Generator(device=dev).manual_seed(int(seed))
