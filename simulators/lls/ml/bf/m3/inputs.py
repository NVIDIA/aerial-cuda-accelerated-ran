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

"""Validate channel geometry, UE ownership and target SNR for ML-BFW TVs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import SimpleNamespace

from aerial_lls.bfw.config import BfwEstimateBufferConfig, BfwGroupConfig


def group_layout(
    group: BfwGroupConfig | SimpleNamespace,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return UE order, ranks and a permutation grouping caller layers by UE."""
    owners = tuple(group.ue_indices[: group.layer_count])
    ues = tuple(dict.fromkeys(owners))
    order = tuple(i for ue in ues for i, owner in enumerate(owners) if owner == ue)
    ranks = tuple(owners.count(ue) for ue in ues)
    return ues, ranks, order


def validate_ml_bfw_inputs(
    groups: Sequence[BfwGroupConfig | SimpleNamespace],
    estimates: Sequence[BfwEstimateBufferConfig] = (),
) -> None:
    """Reject invalid model inputs; backend selection is always explicit."""
    if not groups:
        raise ValueError("ML-BFW requires at least one downlink group")
    if len({group.group_index for group in groups}) != len(groups):
        raise ValueError("ML-BFW group indices must be unique")
    for group in groups:
        if group.placement != "dl":
            raise ValueError(
                "ML-BFW supports downlink groups only; select rzf for uplink"
            )
        if group.layer_count <= 0 or group.receive_antennas <= 0:
            raise ValueError("BFW antenna and layer counts must be positive")
        if group.prg_size <= 0 or group.prb_group_count <= 0:
            raise ValueError("BFW PRG dimensions must be positive")
        if len(group.ue_indices) < group.layer_count:
            raise ValueError("BFW layer ownership is incomplete")
        for ue, port in zip(
            group.ue_indices[: group.layer_count],
            group.ue_layer_indices[: group.layer_count],
            strict=True,
        ):
            if estimates:
                if ue < 0 or ue >= len(estimates):
                    raise ValueError("BFW references an invalid SRS buffer")
                estimate = estimates[ue]
                if (
                    port < 0
                    or port >= estimate.ue_antennas
                    or group.receive_antennas > estimate.gnb_antennas
                ):
                    raise ValueError("BFW references an invalid SRS antenna")
                if estimate.prg_size <= 0 or estimate.valid_prg_count <= 0:
                    raise ValueError("invalid SRS PRG geometry")
        ues, ranks, _ = group_layout(group)
        if group.target_snr_db is not None and len(group.target_snr_db) != len(ues):
            raise ValueError("BFW snrDb must follow the group's unique UE order")
        if group.target_snr_db is None or any(
            not math.isfinite(s) for s in group.target_snr_db
        ):
            raise ValueError(
                "ML-BFW requires finite target SNR for every UE; "
                "set the group's target_snr_db in the TV configuration (snrDb in YAML)"
            )
        if (
            group.receive_antennas != 64
            or len(ues) > 16
            or any(r < 1 or r > 4 for r in ranks)
            or sum(ranks) > 32
        ):
            raise ValueError(
                "ML-BFW requires 64 antennas, 1..16 UEs, ranks 1..4, and at most 32 active streams"
            )
        for ue in ues:
            if estimates and (
                group.prg_size < estimates[ue].prg_size
                or group.prg_size % estimates[ue].prg_size
            ):
                raise ValueError(
                    "ML-BFW PRG size must be a multiple of the SRS PRG size"
                )
