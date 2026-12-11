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

"""Complete translation of ``ssb/build_sss.m``."""

from __future__ import annotations

from aerial_lls.ssb.gen_sss import gen_sss


def build_sss(N_id, *, device=None):
    """Generate NR SSS from the physical cell ID."""
    n_id = int(N_id)
    n_id2 = n_id % 3
    n_id1 = (n_id - n_id2) // 3
    return gen_sss(n_id1, n_id2, device=device)
