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

"""Narrow public Block-3 observation and materialization surface."""

from aerial_lls.runtime import (
    AcceptedObservation,
    AcceptedResultPipeline,
    CallableObservationConsumer,
    CapturedArtifact,
    GentvArtifactProjection,
    GentvHostProjection,
    GentvObservationPipeline,
    GentvOutcomeReceipt,
    ObservationConsumer,
    ObservationKind,
    ObservationReceipt,
    ObservationSpec,
    ObserverFailure,
)
from aerial_lls.sim.analysis import (
    MetricView,
    ResultAnalysis,
    SweepAnalysis,
    TensorView,
    analyze_result,
    analyze_snr_sweep,
)

__all__ = [
    "AcceptedObservation",
    "AcceptedResultPipeline",
    "CallableObservationConsumer",
    "CapturedArtifact",
    "GentvArtifactProjection",
    "GentvHostProjection",
    "GentvObservationPipeline",
    "GentvOutcomeReceipt",
    "MetricView",
    "ObservationConsumer",
    "ObservationKind",
    "ObservationReceipt",
    "ObservationSpec",
    "ObserverFailure",
    "ResultAnalysis",
    "SweepAnalysis",
    "TensorView",
    "analyze_result",
    "analyze_snr_sweep",
]
