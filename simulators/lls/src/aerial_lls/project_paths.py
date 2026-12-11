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

"""Package-resource paths and invocation workspace resolution."""

from __future__ import annotations

from pathlib import Path

from aerial_lls.package_data import resource_directory

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PERF_PATTERN_ROOT = Path(str(resource_directory("perf_pattern")))
RUNSIM_CONFIG_ROOT = Path(str(resource_directory("runsim")))


def resolve_workspace(workdir: str | Path | None = None) -> Path:
    """Resolve user paths at invocation without creating directories."""

    return Path.cwd() if workdir is None else Path(workdir).resolve()


__all__ = [
    "PERF_PATTERN_ROOT",
    "PROJECT_ROOT",
    "RUNSIM_CONFIG_ROOT",
    "resolve_workspace",
]
