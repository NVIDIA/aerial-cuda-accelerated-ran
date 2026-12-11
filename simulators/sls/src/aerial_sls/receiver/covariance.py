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

"""Precision for interference covariance construction in the downlink receiver."""

from __future__ import annotations

import torch

from ..shared.math import hermitian_outer


def _covariance_dtype(channel: torch.Tensor) -> torch.dtype:
    """Keep small noise terms representable alongside strong interference."""
    return torch.complex128 if channel.dtype == torch.complex64 else channel.dtype


def _interference_outer(channel: torch.Tensor) -> torch.Tensor:
    """Form the covariance in its accumulation dtype, before rounding can remove noise."""
    return hermitian_outer(channel.to(_covariance_dtype(channel)))
