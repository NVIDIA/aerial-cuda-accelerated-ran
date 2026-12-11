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

"""Shared validation for public configuration values."""


def require_int_at_least(name: str, value: object, minimum: int) -> None:
    """Require a built-in integer at or above a lower bound.

    Args:
        name: Configuration field or argument name used in error messages.
        value: Candidate value; booleans and integer subclasses are rejected.
        minimum: Inclusive integer lower bound in the same units as value.

    Returns:
        None when value satisfies the integer and lower-bound requirements.

    Raises:
        ValueError: Value is not a built-in integer or is less than minimum.
    """
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
