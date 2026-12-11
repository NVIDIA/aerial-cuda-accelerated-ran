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

"""Compatibility facade for the live translated RUNSIM generators.

This module intentionally owns no launch-pattern documents.  The executable
Python translations of MATLAB are the single runtime source of truth; these
helpers retain the older aerial_lls API for callers and tests.
"""

from __future__ import annotations

from pathlib import Path


def general_launch_pattern_cases() -> tuple[int, ...]:
    from .genLaunchPatternFile import _CASE_BUILDERS

    return tuple(sorted(int(value) for value in _CASE_BUILDERS))


def write_general_launch_pattern(case_id: int, output_root: Path | str) -> Path | None:
    from .genLaunchPatternFile import gen_launch_pattern

    return gen_launch_pattern(int(case_id), tv_dir=output_root)


def write_poc2_launch_patterns(
    selection: str, output_root: Path | str
) -> tuple[Path, ...]:
    from .genLP_POC2 import genLP_POC2

    selected = str(selection).lower()
    if selected not in {"full", "compact"}:
        raise ValueError("POC2 launch-pattern selection must be full or compact")
    root = Path(output_root)
    genLP_POC2(selected, tv_dir=root)
    # A full/compact invocation owns the inventory, so include all current
    # documents even when an identical path existed before the call.
    paths = tuple(sorted(root.glob("launch_pattern_F08_*.yaml")))
    if not paths:
        raise RuntimeError("translated POC2 generator produced no launch patterns")
    return paths


__all__ = [
    "general_launch_pattern_cases",
    "write_general_launch_pattern",
    "write_poc2_launch_patterns",
]
