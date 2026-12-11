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

"""Frequency-domain channel-estimation filter for PUCCH format 3."""

from functools import lru_cache

from .receiver_tables import _pf3 as _filter_kernel


@lru_cache(maxsize=32)
def PF3_FreqChEst_filter(nPrb, mu):
    n_prb = int(nPrb)
    mu = int(mu)
    delays = (4.69, 2.34, 1.17, 0.59, 0.29)
    if not 0 <= mu < len(delays):
        raise ValueError(f"mu = {mu} not supported")
    return _filter_kernel(n_prb, mu)


__all__ = ["PF3_FreqChEst_filter"]
