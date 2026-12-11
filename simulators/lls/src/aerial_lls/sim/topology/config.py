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

"""Immutable author-facing carrier and resource-grid configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


def _positive_integer(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive built-in integer")
    return value


@dataclass(frozen=True, slots=True)
class Carrier:
    """Shared carrier values for an authored scenario.

    The initial public envelope is the LLS TC7201 carrier. Other values are
    representable here but are rejected by the workflow resolver until their
    corresponding behavior gates close.
    """

    mu: int = 1
    n_id_cell: int = 0
    n_slot_frame: int = 20
    sfn: int = 0

    def __post_init__(self) -> None:
        if type(self.mu) is not int or self.mu < 0:
            raise ValueError("mu must be a nonnegative built-in integer")
        if type(self.n_id_cell) is not int or not 0 <= self.n_id_cell <= 1007:
            raise ValueError("n_id_cell must be an integer in 0..1007")
        _positive_integer(self.n_slot_frame, "n_slot_frame")
        if type(self.sfn) is not int or not 0 <= self.sfn <= 1023:
            raise ValueError("sfn must be an integer in 0..1023")


@dataclass(frozen=True, slots=True)
class Grid:
    """Resource-grid geometry for one slot."""

    n_re: int = 3276
    n_sym: int = 14
    n_ant: int = 4
    fft_size: int = 4096
    cyclic_prefix: Literal["normal", "extended"] = "normal"

    def __post_init__(self) -> None:
        _positive_integer(self.n_re, "n_re")
        _positive_integer(self.n_sym, "n_sym")
        _positive_integer(self.n_ant, "n_ant")
        _positive_integer(self.fft_size, "fft_size")
        if self.fft_size < self.n_re:
            raise ValueError("fft_size must be greater than or equal to n_re")
        if self.cyclic_prefix not in ("normal", "extended"):
            raise ValueError("cyclic_prefix must be normal or extended")


__all__ = ["Carrier", "Grid"]
