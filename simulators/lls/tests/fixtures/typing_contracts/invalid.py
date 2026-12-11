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

"""Intentional static consumer mistakes; never executed as runtime examples."""

from aerial_lls import Carrier
from aerial_lls.artifacts.simulation import CallableArtifactSink
from aerial_lls.common.gold import build_Gold_sequence
from aerial_lls.execution import CallableScenarioContributionResolver

wrong_carrier = Carrier(mu="wrong")
wrong_callback = CallableScenarioContributionResolver(
    "synthetic", lambda request: "wrong", lambda request, policy: request
)
wrong_array: str = build_Gold_sequence(0, 8)


def write_result(value: int) -> str:
    return str(value)


wrong_sink = CallableArtifactSink(write_result)
wrong_sink.emit("wrong")
