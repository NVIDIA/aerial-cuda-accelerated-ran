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

"""Runtime scheduler-model selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .baseline import BaselinePfScheduler
from .config import SCHEDULER_ALGORITHMS
from .greedy import GreedyPfScheduler

if TYPE_CHECKING:
    from ..sim_params import SimParams
    from .model import SchedulerModel

__all__ = ["scheduler_model_from_params"]


def scheduler_model_from_params(params: SimParams) -> SchedulerModel:
    """Build the runtime model selected by the derived scheduler parameters.

    Args:
        params: Simulation parameters containing a resolved Scheduler configuration.

    Returns:
        GreedyPfScheduler or BaselinePfScheduler for the selected algorithm.

    Raises:
        ValueError: The resolved algorithm name is unsupported.
    """
    algorithm = params.scheduler.algorithm
    if algorithm == "greedy":
        return GreedyPfScheduler()
    if algorithm == "baseline":
        return BaselinePfScheduler()
    raise ValueError(
        f"unsupported scheduler algorithm {algorithm!r}; "
        f"expected one of {list(SCHEDULER_ALGORITHMS)}"
    )
