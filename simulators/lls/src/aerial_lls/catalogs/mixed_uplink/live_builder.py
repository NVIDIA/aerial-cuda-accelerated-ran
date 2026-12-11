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

"""Readable ULMIX configuration-builder boundary.

The frozen SMOP translation is deliberately isolated in the private
``_generated_compatibility_builder`` module. Direct cases are authored and
customized together in ``config_catalog`` following the SSB layout.
"""

from __future__ import annotations

from typing import Any


def buildSysParForUlmixCaseLive(
    case_num: int,
    *,
    relNum: int = 10000,
    algSel: Any = None,
    VARY_PRB_NUM: int = -1,
) -> Any:
    """Build one ULMIX system with MATLAB-compatible ordered semantics."""

    from aerial_lls.catalogs.mixed_uplink.config_catalog import build_system

    return build_system(
        int(case_num),
        rel_num=int(relNum),
        alg_sel=algSel,
        vary_prb_num=int(VARY_PRB_NUM),
    )


__all__ = ["buildSysParForUlmixCaseLive"]
