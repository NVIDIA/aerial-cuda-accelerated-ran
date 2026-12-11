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

"""Public DU BFW generation boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class BfwGenerationResult:
    weights: tuple[Any, ...]
    compressed_weights: tuple[Any, ...]
    pdu_list: tuple[Any, ...]


def generate_bfw(
    pdu_list: Sequence[Any],
    carrier: Any,
    srs_estimate_database: Any,
    power_normalization_algorithm: int,
) -> BfwGenerationResult:
    """Generate BFW coefficients from the selected SRS estimate database."""

    from .generator import genBfw

    pdus = tuple(pdu_list)
    weights, compressed = genBfw(
        list(pdus),
        carrier,
        srs_estimate_database,
        int(power_normalization_algorithm),
    )
    return BfwGenerationResult(tuple(weights), tuple(compressed), pdus)


BfwTxResult = BfwGenerationResult


def transmit_bfw(
    pdu_list: Sequence[Any],
    carrier: Any,
    srs_estimate_database: Any,
    power_normalization_algorithm: int,
) -> BfwGenerationResult:
    """Compatibility spelling retained for the mixed-DL migration."""

    return generate_bfw(
        pdu_list=pdu_list,
        carrier=carrier,
        srs_estimate_database=srs_estimate_database,
        power_normalization_algorithm=power_normalization_algorithm,
    )


__all__ = [
    "BfwGenerationResult",
    "BfwTxResult",
    "generate_bfw",
    "transmit_bfw",
]
