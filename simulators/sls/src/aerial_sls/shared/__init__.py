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

"""Fidelity-neutral kernels shared by every engine backend.

These wrap the *same* EESM / MCS-BLER / PF logic the native loop uses, so a GPU
engine and the native engine cannot silently diverge on the parts that are meant
to be identical. They take explicit arguments (no engine/state coupling) and are
batched over arbitrary leading dimensions.
"""

from .math import (
    argmax_first,
    argmax_first_dim,
    argmin_first,
    c_phi,
    c_theta,
    hermitian_outer,
    interp1_linear,
    make_generator,
    rcond,
)

__all__ = [
    "argmax_first",
    "argmax_first_dim",
    "argmin_first",
    "c_phi",
    "c_theta",
    "hermitian_outer",
    "interp1_linear",
    "make_generator",
    "rcond",
]
