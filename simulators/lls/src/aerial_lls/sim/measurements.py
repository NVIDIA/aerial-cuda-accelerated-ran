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

"""Shared reductions for MATLAB-compatible reported measurements."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def last_dmrs_measurement_db(
    values: Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Select the last DMRS-position value reported by the MATLAB receiver."""

    tensor = (
        values
        if isinstance(values, torch.Tensor)
        else torch.as_tensor(values, dtype=torch.float64)
    )
    if tensor.numel() == 0:
        raise ValueError("a DMRS measurement requires at least one value")
    return tensor.reshape(-1)[-1]


def mean_reported_db(
    values: Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Average already reported slot measurements directly in dB."""

    tensor = (
        values
        if isinstance(values, torch.Tensor)
        else torch.as_tensor(values, dtype=torch.float64)
    )
    if tensor.numel() == 0:
        raise ValueError("a reported-measurement mean requires at least one value")
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.float64)
    return tensor.mean()


__all__ = ["last_dmrs_measurement_db", "mean_reported_db"]
