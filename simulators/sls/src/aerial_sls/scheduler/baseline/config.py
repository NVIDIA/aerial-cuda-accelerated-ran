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

"""Parameter schema owned by the baseline scheduler."""

import math
from dataclasses import dataclass

from ...shared._validation import require_int_at_least

PRECODING_SIZES_RBS = (1, 2, 4, 8, 16)


@dataclass(frozen=True)
class BaselineParameters:
    """Configure baseline PF scoring, precoding, capacity, and padding.

    Args:
        pf_window_slots: Positive integer number of slots in the delivered
            throughput averaging window, default ``100``.
        rzf_regularization: Positive finite dimensionless coefficient multiplying
            the real trace of the channel Gram matrix to obtain its diagonal
            regularization, default ``0.01``.
        max_layers_per_allocation: Positive integer limit on the total layers
            scheduled together in one frequency allocation, default ``16``.
        underfill_strategy: Padding policy for unused transport-block capacity;
            only ``"zero-pad"`` is supported and is the default.
        precoding_size_rbs: Maximum PRBs sharing one precoder, one of ``1``,
            ``2``, ``4``, ``8`` or ``16``; default ``1``. Blocks align to PRB 0
            and are clipped at allocation boundaries.

    Raises:
        ValueError: A setting is outside its supported range or the padding
            strategy is unsupported.
    """

    pf_window_slots: int = 100
    rzf_regularization: float = 0.01
    max_layers_per_allocation: int = 16
    underfill_strategy: str = "zero-pad"
    precoding_size_rbs: int = 1

    def __post_init__(self) -> None:
        """Validate the baseline scheduler's tuning parameters."""
        require_int_at_least("pf_window_slots", self.pf_window_slots, 1)
        require_int_at_least("max_layers_per_allocation", self.max_layers_per_allocation, 1)
        if (
            type(self.precoding_size_rbs) is not int
            or self.precoding_size_rbs not in PRECODING_SIZES_RBS
        ):
            raise ValueError(f"precoding_size_rbs must be an integer in {PRECODING_SIZES_RBS}")
        if self.underfill_strategy != "zero-pad":
            raise ValueError(
                "baseline scheduler underfill_strategy must be 'zero-pad', "
                f"got {self.underfill_strategy!r}"
            )
        if not math.isfinite(self.rzf_regularization) or self.rzf_regularization <= 0:
            raise ValueError(
                "rzf_regularization must be positive and finite, "
                f"got {self.rzf_regularization!r}; "
                "unregularized ZF is not a supported mode"
            )
