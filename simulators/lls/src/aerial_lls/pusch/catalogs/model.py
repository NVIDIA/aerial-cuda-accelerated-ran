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

"""Compatibility imports for the former PUSCH performance catalog location.

New configuration authoring belongs in :mod:`aerial_lls.pusch.performance_config`.
This module remains import-only so existing callers do not break.
"""

from aerial_lls.pusch.performance_config import (
    FULL_ORDINARY_PERFORMANCE_CASES as FULL_ORDINARY_PERFORMANCE_CASES,
)
from aerial_lls.pusch.performance_config import (
    FULL_PERFORMANCE_CASES as FULL_PERFORMANCE_CASES,
)
from aerial_lls.pusch.performance_config import (
    LEVEL1_MMIMO_PERFORMANCE_CASES as LEVEL1_MMIMO_PERFORMANCE_CASES,
)
from aerial_lls.pusch.performance_config import (
    LEVEL2_PERFORMANCE_CASES as LEVEL2_PERFORMANCE_CASES,
)
from aerial_lls.pusch.performance_config import (
    MMIMO_PERFORMANCE_CASES as MMIMO_PERFORMANCE_CASES,
)
from aerial_lls.pusch.performance_config import (
    PUSCH_PERFORMANCE_CFG as PUSCH_PERFORMANCE_CFG,
)
from aerial_lls.pusch.performance_config import (
    RUNNABLE_MMIMO_PERFORMANCE_CASES as RUNNABLE_MMIMO_PERFORMANCE_CASES,
)
from aerial_lls.pusch.performance_config import (
    PuschMmimoPerformanceConfig as PuschMmimoPerformanceConfig,
)
from aerial_lls.pusch.performance_config import (
    PuschPerformanceCaseSpec as PuschPerformanceCaseSpec,
)
from aerial_lls.pusch.performance_config import (
    PuschPerformanceConfigBuilder as PuschPerformanceConfigBuilder,
)
from aerial_lls.pusch.performance_config import __all__ as __all__
from aerial_lls.pusch.performance_config import (
    mmimo_performance_config as mmimo_performance_config,
)
from aerial_lls.pusch.performance_config import (
    performance_case_config as performance_case_config,
)
from aerial_lls.pusch.performance_config import (
    performance_case_spec as performance_case_spec,
)
from aerial_lls.pusch.performance_config import (
    performance_manifest as performance_manifest,
)
