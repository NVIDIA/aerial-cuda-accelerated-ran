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

"""TC7957-TC7963 time-domain delay and timing-advance gates."""

from __future__ import annotations

from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)


def test_tc7957_tc7963_resolve_lls_time_domain_delays() -> None:
    configs = [_case_configs(_manifest(case_id))[0] for case_id in range(7957, 7964)]

    assert all(config.channel.time_domain for config in configs)
    assert [config.channel.delay_seconds for config in configs] == [
        2.35e-6,
        -8.1e-6,
        8.3e-6,
        -0.26e-6,
        0.26e-6,
        12.0e-6,
        1.0e-6,
    ]
    assert [config.channel.gain for config in configs] == [
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        0.0,
    ]
    assert [config.channel.snr_db for config in configs] == [
        40.0,
        40.0,
        40.0,
        40.0,
        40.0,
        40.0,
        10.0,
    ]
    assert all(config.receiver.timing_estimation_enabled for config in configs)
    assert all(config.receiver.cfo_estimation_enabled for config in configs[:-1])
    assert not configs[-1].receiver.cfo_estimation_enabled
    assert not configs[-1].receiver.cfo_correction_enabled
