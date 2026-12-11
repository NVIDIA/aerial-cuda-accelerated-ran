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

"""Receiver selection on contiguous PRB ranges with frequency-dependent precoders."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..state import occupied
from .covariance import _covariance_dtype, _interference_outer

if TYPE_CHECKING:
    from ..state import FrequencyInstance


def physical_frequency_samples(
    cfr: torch.Tensor, *, granularity: str, rbs_per_prbg: int, frequency_axis: int
) -> tuple[torch.Tensor, int]:
    """Expand PRBG samples by their PRB width and return the samples per PRB."""
    if granularity == "prbg":
        return cfr.repeat_interleave(rbs_per_prbg, dim=frequency_axis), 1
    return cfr, 12 if granularity == "subcarrier" else 1


def frequency_interference_covariance(
    strong: set[int],
    instances: list[list[FrequencyInstance]],
    cfr_interf: torch.Tensor,
    *,
    samples_per_prb: int,
) -> torch.Tensor:
    """Accumulate each interfering transmission only over its occupied PRBs.

    Args:
        strong: Cell IDs whose scheduled interference is modeled explicitly.
        instances: Per-cell lists of frequency intervals and their precoders.
        cfr_interf: Complex ``(cell, sample, receive port, transmit port)``
            interfering channels, sampled at the receiver's frequency resolution.
        samples_per_prb: Number of channel samples per physical PRB, one or twelve.

    Returns:
        Complex ``(sample, receive port, receive port)`` interference covariance
        in linear power units, on the channel tensor's device. Complex64 channels
        use complex128 covariance accumulation to retain the receiver noise floor.
        Samples outside the interfering allocations remain zero.
    """
    covariance = torch.zeros(
        cfr_interf.shape[1],
        cfr_interf.shape[2],
        cfr_interf.shape[2],
        dtype=_covariance_dtype(cfr_interf),
        device=cfr_interf.device,
    )
    for cell in strong:
        for instance in instances[cell]:
            start = instance.prb_start * samples_per_prb
            stop = (instance.prb_start + instance.prb_length) * samples_per_prb
            beamformed = cfr_interf[cell, start:stop] @ frequency_precoder(
                instance, samples_per_prb
            )
            covariance[start:stop] += _interference_outer(beamformed)
    return covariance


def instance_precoders(
    instance: FrequencyInstance,
    served: torch.Tensor,
    ranks: torch.Tensor,
    *,
    samples_per_prb: int = 1,
) -> torch.Tensor:
    """Separate joint precoder columns into padded UE/layer positions.

    Args:
        instance: Interval with a shared 2-D or PRB-resolved 3-D precoder.
        served: Global UE IDs shaped ``(UE position,)`` on CPU; -1 is empty.
        ranks: Scheduled layer counts shaped ``(UE position,)`` on CPU.
        samples_per_prb: Channel samples per physical PRB, one or twelve.

    Returns:
        Complex ``(port, max_rank, UE position)`` or
        ``(prb_length * samples_per_prb, port, max_rank, UE position)`` tensor
        on the precoder's device, preserving its dtype.
        Unused layer positions are zero.
    """
    max_rank = max(1, int(ranks.max()))
    result = instance.precoder.new_zeros(*instance.precoder.shape[:-1], max_rank, served.shape[0])
    column = 0
    for position in occupied(served).nonzero(as_tuple=True)[0].tolist():
        rank = int(ranks[position])
        result[..., :rank, position] = instance.precoder[..., column : column + rank]
        column += rank
    return _frequency_samples(result, samples_per_prb, has_prb_axis=instance.precoder.ndim == 3)


def frequency_precoder(instance: FrequencyInstance, samples_per_prb: int) -> torch.Tensor:
    """Expand a PRB-resolved precoder to the receiver's frequency sampling.

    Args:
        instance: Physical interval and its shared or PRB-resolved precoder.
        samples_per_prb: Channel samples per PRB, one or twelve.

    Returns:
        Complex ``(port, layer)`` shared matrix or
        ``(prb_length * samples_per_prb, port, layer)`` frequency-resolved
        matrices, preserving dtype and device.
    """
    return _frequency_samples(
        instance.precoder, samples_per_prb, has_prb_axis=instance.precoder.ndim == 3
    )


def _frequency_samples(
    precoder: torch.Tensor, samples_per_prb: int, *, has_prb_axis: bool
) -> torch.Tensor:
    """Share each PRB's matrix across its channel samples without expanding shared matrices."""
    if not has_prb_axis or samples_per_prb == 1:
        return precoder
    return precoder.repeat_interleave(samples_per_prb, dim=0)
