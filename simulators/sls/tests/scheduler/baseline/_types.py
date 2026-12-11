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

"""Typed keyword bundles shared by baseline scheduler fixtures."""

from collections.abc import Mapping
from typing import TypedDict

import torch

from aerial_sls.link_adaptation.illa import ILLA
from aerial_sls.phy.parameters import PhyParams
from aerial_sls.scheduler.baseline.group_evaluation import ChannelErrorAdjustment
from aerial_sls.scheduler.baseline.limits import LayerLimits


class _SearchInputs(TypedDict):
    layer_limits: LayerLimits
    olla_offsets: torch.Tensor
    delivered_average: torch.Tensor
    illa: ILLA
    phy: PhyParams
    regularization: float
    target_bler: float
    ce_error_adjust: ChannelErrorAdjustment


class _SchedulerOptions(TypedDict, total=False):
    max_total_ues: int
    parameters: Mapping[str, object] | None


class _ReportOptions(TypedDict, total=False):
    reported_rank: int
    cqi: float


def _required[T](value: T | None) -> T:
    """Return an initialized fixture field after checking its setup invariant."""
    assert value is not None
    return value
