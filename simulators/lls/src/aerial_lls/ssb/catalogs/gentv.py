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

"""Typed SSB GenTV catalog."""

from functools import lru_cache

from aerial_lls.catalogs.downlink_gentv import DownlinkGentvCase
from aerial_lls.ssb import config_case_ids


class SsbGentvCase(DownlinkGentvCase):
    channel = "ssb"


@lru_cache(maxsize=None)
def ssb_gentv_case(case_id: int) -> SsbGentvCase:
    return SsbGentvCase(int(case_id))


def ssb_gentv_cases() -> tuple[SsbGentvCase, ...]:
    return tuple(ssb_gentv_case(value) for value in config_case_ids())


__all__ = ["SsbGentvCase", "ssb_gentv_case", "ssb_gentv_cases"]
