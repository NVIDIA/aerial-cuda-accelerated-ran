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

"""Typed, writer-independent projections of accepted PUSCH receiver data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import PuschCaseConfig
from .indications import artifact_dmrs_positions
from .workflow import PuschCaseResult


@dataclass(frozen=True, slots=True)
class PuschReceiverArtifactProjection:
    """Host values shared by RUNSIM capture and terminal artifact writers.

    The value owns no file format, destination, or writer lifecycle.  It is a
    typed projection of one accepted PUSCH result onto the legacy ULPIA tensor
    layouts needed at the Block-2/Block-3 boundary.
    """

    x72_input_h5: NDArray[np.generic]
    ree_inverse_input: NDArray[np.generic]


def project_pusch_receiver_artifacts(
    config: PuschCaseConfig,
    result: PuschCaseResult,
) -> PuschReceiverArtifactProjection:
    """Project one accepted receiver result without writing an artifact."""

    receiver = result.receiver
    output_streams = int(receiver.receive_grid.shape[-1])
    if config.static_dynamic_beamforming_enabled:
        output_streams = max(
            output_streams,
            int(config.digital_beamforming_interfaces or 0),
        )
    x72 = np.zeros(
        (
            max(config.carrier.subcarriers, 3276),
            config.carrier.symbols_per_slot,
            output_streams,
        ),
        dtype=np.complex64,
    )
    source = receiver.trace.get("equalized_dft_symbols", receiver.equalizer.symbols)
    source_host = source.detach().cpu().numpy().astype(np.complex64)
    streams = min(source_host.shape[-1], output_streams)
    x72[: source.shape[0], : source.shape[1], :streams] = source_host[..., :streams]
    x72_input_h5 = x72.transpose(2, 1, 0)
    if x72_input_h5.shape[0] == 1:
        x72_input_h5 = x72_input_h5.squeeze(0)

    residual = receiver.equalizer.residual_error.detach().cpu().numpy()
    first = 12 * (config.allocation.start_prb_one_based - 1)
    allocated = slice(first, first + 12 * config.allocation.rb_size)
    ree_inverse_input = np.zeros(
        (
            max(
                residual.shape[-1] if residual.ndim == 3 else 1,
                artifact_dmrs_positions(config),
            ),
            273,
            receiver.receive_grid.shape[-1],
            12,
        ),
        dtype=np.float32,
    )
    positions = residual if residual.ndim == 3 else residual[..., None]
    for position in range(positions.shape[-1]):
        selected = positions[:, allocated, position]
        inverse = (1 / np.maximum(selected, 1e-10)).reshape(
            config.allocation.layers,
            config.allocation.rb_size,
            12,
        )
        start = config.allocation.bwp_start + config.allocation.rb_start
        ree_inverse_input[
            position,
            start : start + config.allocation.rb_size,
            : config.allocation.layers,
            :,
        ] = inverse.transpose(1, 0, 2).astype(np.float32)
    if ree_inverse_input.shape[0] == 1:
        ree_inverse_input = ree_inverse_input[0]

    return PuschReceiverArtifactProjection(
        x72_input_h5=x72_input_h5,
        ree_inverse_input=ree_inverse_input,
    )


__all__ = [
    "PuschReceiverArtifactProjection",
    "project_pusch_receiver_artifacts",
]
