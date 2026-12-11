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

"""Optional external-oracle compliance backends."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from .pusch import (
    WaveformComplianceResult,
    check_pusch,
    check_pusch_multi,
    check_pusch_tc7201,
)
from .matlab_session import (
    MatlabComplianceError,
    close_shared_matlab_session,
)
from .prach import PrachComplianceResult, check_prach
from .pdsch import check_pdsch
from .pdcch import check_pdcch
from .csirs import check_csirs
from .ssb import check_ssb
from .pucch import PucchComplianceResult, check_pucch
from .srs import SrsComplianceResult, check_srs
# isort: on

__all__ = [
    "MatlabComplianceError",
    "PrachComplianceResult",
    "PucchComplianceResult",
    "SrsComplianceResult",
    "WaveformComplianceResult",
    "check_prach",
    "check_pdsch",
    "check_pdcch",
    "check_csirs",
    "check_ssb",
    "check_pucch",
    "check_srs",
    "check_pusch",
    "check_pusch_multi",
    "check_pusch_tc7201",
    "close_shared_matlab_session",
]
