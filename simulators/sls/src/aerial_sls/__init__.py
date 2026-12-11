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

"""aerial_sls — a PyTorch 5G system-level simulator.

See ``README.md`` for the design overview and progress tracker.
"""

from .api import (
    Channel,
    Csi,
    Harq,
    Phy,
    Scene,
    Scheduler,
    SimConfig,
    SimError,
    Simulation,
    Traffic,
)
from .cli import main
from .report import BasicStats, basic_stats, print_basic_stats
from .results import (
    FeedbackStats,
    FileResult,
    LinkResults,
    RunMetadata,
    SimResults,
    TrafficResults,
    TrialStats,
)
from .runtime import RuntimeContext
from .sim_params import SimParams

__all__ = [
    "BasicStats",
    "Channel",
    "Csi",
    "FeedbackStats",
    "FileResult",
    "Harq",
    "LinkResults",
    "Phy",
    # public API
    "RunMetadata",
    "RuntimeContext",
    "Scene",
    "Scheduler",
    "SimConfig",
    "SimError",
    # configuration
    "SimParams",
    "SimResults",
    "Simulation",
    "Traffic",
    "TrafficResults",
    "TrialStats",
    # reporting
    "basic_stats",
    "main",
    "print_basic_stats",
]
