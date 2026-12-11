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

"""Backend policy for launch-bound SSB and CSI-RS kernels."""

from __future__ import annotations

from typing import Literal

import torch

SmallChannelBackend = Literal["torch", "numpy"]

_AUTO_BACKENDS: dict[str, SmallChannelBackend] = {
    # The SSB decoder remains dominated by small control-flow and polar/BCH
    # work.  A localized 240x4 NumPy island is faster than small CUDA kernels.
    "ssb": "numpy",
    # The compiled CSI-RS scatter/gather plan is large enough to amortize
    # launches and keeps the shared slot grid resident on the GPU.
    "csirs": "torch",
}


def resolve_small_channel_backend(
    channel: str,
    value: object,
    backend: Literal["auto", "torch", "numpy"] = "auto",
) -> SmallChannelBackend:
    """Resolve an optional per-channel override for a Torch input.

    NumPy inputs always remain NumPy and Torch CPU inputs remain Torch unless
    an explicit NumPy backend is requested.
    """

    name = channel.lower()
    if name not in _AUTO_BACKENDS:
        raise ValueError(f"unsupported small channel: {channel!r}")
    if not isinstance(value, torch.Tensor):
        return "numpy"
    if backend not in ("auto", "torch", "numpy"):
        raise ValueError("backend must be auto, torch, or numpy")
    if backend != "auto":
        return backend
    if value.device.type != "cuda":
        return "torch"
    return _AUTO_BACKENDS[name]


__all__ = ["SmallChannelBackend", "resolve_small_channel_backend"]
