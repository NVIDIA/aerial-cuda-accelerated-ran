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

"""Outer-layer materialization of dependencies required by composite TVs."""

from __future__ import annotations

import importlib
from typing import Any


def _scalar_or_sequence(value: object) -> tuple[object, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        return tuple(value)
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return tuple(value.reshape(-1).tolist())
    except ModuleNotFoundError:
        pass
    return (value,)


def prepare_combined_srs_bfw_dependencies(system: Any) -> None:
    """Generate source and load-only TVs before numerical simulation starts.

    This preserves the donor-compatible self-contained RUNSIM behavior while
    keeping dependency generation in the operational layer. Numerical
    ``sim`` code only consumes already-materialized estimates.
    """

    bfw = getattr(system, "bfw", [])
    if not bfw or "srsTv" not in bfw[0] or "loadOnly" in bfw[0]:
        return
    if getattr(system.SimCtrl.genTV, "bfwDependencyTvDir", None) is not None:
        return

    from aerial_lls.regression.applications.gentv.testCompGenTV_bfw import (
        testCompGenTV_bfw,
    )
    from aerial_lls.regression.applications.gentv.testCompGenTV_srs import (
        testCompGenTV_srs,
    )
    from aerial_lls.regression.applications.gentv.testCompGenTV_ulmix import (
        testCompGenTV_ulmix,
    )

    for source_tv in _scalar_or_sequence(bfw[0].srsTv):
        tv_id = int(source_tv)
        if 8000 <= tv_id <= 8999:
            testCompGenTV_srs(tv_id, "genTV")
        else:
            testCompGenTV_ulmix(tv_id, "genTV")
    load_only_tvs = _scalar_or_sequence(getattr(bfw[0], "bfwTv", []))
    for load_only_tv in load_only_tvs[1:]:
        testCompGenTV_bfw(int(load_only_tv), "genTV")

    # Nested translated generators update the MATLAB-style module global.
    # Restore the outer workspace just as MATLAB reloads its saved workspace.
    set_sim_ctrl = importlib.import_module(
        "aerial_lls.sim.configuration.setSimCtrl"
    ).setSimCtrl
    set_sim_ctrl(system.SimCtrl)


__all__ = ["prepare_combined_srs_bfw_dependencies"]
