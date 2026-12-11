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

"""Public source/installed-wheel consumer; checked statically without simulation."""

from pathlib import Path
from typing import assert_type

import numpy as np
import torch
from numpy.typing import NDArray

from aerial_lls import Carrier, Grid, Pusch
from aerial_lls.artifacts.simulation import (
    ArtifactSink,
    CallableArtifactSink,
    CapturedH5Artifact,
    emit_captured_artifacts,
    emit_to_sinks,
)
from aerial_lls.common.gold import build_Gold_sequence
from aerial_lls.common.qpsk import qpsk_modulate
from aerial_lls.execution import (
    CallableScenarioContributionResolver,
    ScenarioContributionRequest,
)


def matches(request: ScenarioContributionRequest) -> bool:
    return bool(request.slot_groups)


def execute(request: ScenarioContributionRequest, policy: object) -> object:
    return request


carrier = Carrier(mu=1, n_id_cell=0)
grid = Grid()
channel = Pusch(mcs=1)
resolver = CallableScenarioContributionResolver("synthetic", matches, execute)
assert_type(build_Gold_sequence(0, 8), NDArray[np.uint8])
assert_type(build_Gold_sequence(0, 8, as_tensor=True), torch.Tensor)
assert_type(qpsk_modulate(torch.tensor([0, 1]), 2), torch.Tensor)
assert_type(qpsk_modulate([0, 1], 2), NDArray[np.complex128])


def write_result(value: int) -> str:
    return str(value)


def captured_paths(value: object) -> tuple[Path, ...]:
    return emit_captured_artifacts(value)


sink: ArtifactSink[int, str] = CallableArtifactSink(write_result)
captured_type: type[CapturedH5Artifact] = CapturedH5Artifact
assert_type(sink.emit(1), str)
assert_type(emit_to_sinks(1, (sink,)), tuple[object, ...])
