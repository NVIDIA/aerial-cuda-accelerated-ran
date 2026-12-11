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

"""Translation of ``prach/findDu.m``."""


def findDu(u, L_RA):
    u = int(u)
    length = int(L_RA)
    q = next(
        (candidate for candidate in range(length) if (candidate * u) % length == 1),
        None,
    )
    if q is None:
        raise ValueError("Can not find q < L_RA ...")
    d_u = q if q < length / 2 else length - q
    return d_u, q
