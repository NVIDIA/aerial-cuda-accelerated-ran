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

"""Optional AI-RAN PUSCH channel-estimator model, excluded from the aerial_lls distribution."""

from .adapter import (
    BackendRecord,
    EstimatorModel,
    MlChestBackendFallbackWarning,
    MlChestDeviceFallbackWarning,
)
from .bundle import MXKN, QAT_SPEC, EngineUnavailable, read_bundle
from .estimator import MlChannelEstimator, routing_rejections

__all__ = [
    "BackendRecord",
    "EngineUnavailable",
    "EstimatorModel",
    "MXKN",
    "MlChannelEstimator",
    "MlChestBackendFallbackWarning",
    "MlChestDeviceFallbackWarning",
    "QAT_SPEC",
    "read_bundle",
    "routing_rejections",
]
