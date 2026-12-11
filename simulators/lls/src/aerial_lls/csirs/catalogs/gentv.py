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

"""Typed CSI-RS GenTV catalog."""

from functools import lru_cache

from aerial_lls.catalogs.downlink_gentv import DownlinkGentvCase
from aerial_lls.csirs import config_case_ids


class CsirsGentvCase(DownlinkGentvCase):
    channel = "csirs"


@lru_cache(maxsize=None)
def csirs_gentv_case(case_id: int) -> CsirsGentvCase:
    return CsirsGentvCase(int(case_id))


def csirs_gentv_cases() -> tuple[CsirsGentvCase, ...]:
    return tuple(csirs_gentv_case(value) for value in config_case_ids())


__all__ = ["CsirsGentvCase", "csirs_gentv_case", "csirs_gentv_cases"]
