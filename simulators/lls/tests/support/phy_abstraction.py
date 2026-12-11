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


"""Small physical-channel configuration shared by unit tests."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.pusch.config import PuschCaseConfig


def small_native_siso_config() -> PuschCaseConfig:
    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

    config = pusch_gentv_case(7208).configs[0]
    return replace(
        config,
        carrier=replace(config.carrier, tx_antennas=1),
        channel=replace(config.channel, input_antennas=1, output_antennas=1),
        precoding_enabled=False,
        normalize_power_over_layers=False,
    )
