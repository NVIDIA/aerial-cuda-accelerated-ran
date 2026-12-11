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

"""Semantic manifests, traces, and first-divergence validation."""

from .compare import Divergence, TraceComparison, compare_manifests, compare_traces
from .model import (
    ComparisonPolicy,
    SemanticManifest,
    SemanticTrace,
    TensorDescriptor,
    TracePoint,
    TracePointId,
)

__all__ = [
    "ComparisonPolicy",
    "Divergence",
    "SemanticManifest",
    "SemanticTrace",
    "TensorDescriptor",
    "TraceComparison",
    "TracePoint",
    "TracePointId",
    "compare_manifests",
    "compare_traces",
]
