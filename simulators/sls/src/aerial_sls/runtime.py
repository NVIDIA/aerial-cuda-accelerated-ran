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

"""Immutable device and precision settings owned by each simulation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["RuntimeContext"]


@dataclass(frozen=True, init=False)
class RuntimeContext:
    """Select tensor placement and a matched real/complex precision pair.

    Args:
        device: CPU or CUDA device selector. ``None`` selects the current CUDA
            device when available, otherwise CPU. CUDA selectors are bound to
            a concrete index at construction.
        dtype: Real precision, ``torch.float32`` or ``torch.float64``; complex
            tensors use ``torch.complex64`` or ``torch.complex128`` respectively.

    Raises:
        ValueError: The precision or device is unsupported or unavailable.
    """

    device: torch.device
    dtype: torch.dtype = torch.float32

    def __init__(
        self, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32
    ) -> None:
        """Validate and normalize the execution settings."""
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("runtime dtype must be torch.float32 or torch.float64")
        selector = device
        if selector is None:
            selector = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            device = torch.device(selector)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError(f"invalid runtime device {selector!r}") from exc
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("runtime device must be CPU or CUDA")
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("runtime device requires CUDA, but no device is visible")
            index = torch.cuda.current_device() if device.index is None else device.index
            if index >= torch.cuda.device_count():
                raise ValueError("runtime device exceeds the visible CUDA device count")
            device = torch.device("cuda", index)
        else:
            device = torch.device("cpu")
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "dtype", dtype)

    @property
    def real_dtype(self) -> torch.dtype:
        """Return the real floating dtype used by owned tensors.

        Returns:
            ``torch.float32`` or ``torch.float64``.
        """
        return self.dtype

    @property
    def complex_dtype(self) -> torch.dtype:
        """Return the complex dtype paired with the selected real precision.

        Returns:
            ``torch.complex64`` for float32, or ``torch.complex128`` for float64.
        """
        return torch.complex64 if self.dtype == torch.float32 else torch.complex128
