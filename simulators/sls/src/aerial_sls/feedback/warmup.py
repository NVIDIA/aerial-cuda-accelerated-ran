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

"""Per-trial warmup feedback — CSI initialization using a ChannelDrop."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from ..channel.model import ChannelDrop, ChannelModel
    from ..sim_params import SimParams


# Callbacks receive parameters, a UE ID, range loss, its channel, and its serving cell.
type WarmupCallback[Result] = Callable[[SimParams, int, torch.Tensor, torch.Tensor, int], Result]


def warmup_all(
    p: SimParams,
    drop: ChannelDrop,
    *,
    feedback_fn: WarmupCallback[None],
) -> None:
    """Run per-UE warmup feedback using data from a completed ChannelDrop.

    ``feedback_fn`` is called for each UE as::

        feedback_fn(p, ue, range_loss_ue, H_ue, s_cell)

    where ``range_loss_ue`` is ``drop.range_loss[:, ue]``, ``H_ue`` is
    ``drop.H[ue]`` (or its temporary CPU warmup cache), and ``s_cell`` is
    ``int(drop.serving_cell[ue])``.

    Different simulation paths (DL, TDD, UL) pass different ``feedback_fn``
    implementations; the loop structure is identical.

    Args:
        p: Derived simulation parameters, including the number of UEs.
        drop: Attachment data and retained or temporary initial channels, each
            shaped ``(cells, frequency bins, rx ports, tx ports)`` in the runtime
            complex dtype on its device; range loss is in dB.
        feedback_fn: Callback receiving parameters, global UE index, per-cell
            range loss, UE channel, and zero-based serving-cell index.

    Returns:
        None; invokes the feedback callback once for every UE.
    """
    channels = drop.H or drop._warmup_channels
    for ue in range(p.num_ues):
        feedback_fn(
            p,
            ue,
            drop.range_loss[:, ue],
            channels[ue],
            int(drop.serving_cell[ue]),
        )


def warmup_all_chunked(
    p: SimParams,
    drop: ChannelDrop,
    h_chunks: Iterable[tuple[Sequence[int], torch.Tensor]],
    *,
    feedback_fn: WarmupCallback[None],
) -> None:
    """Run warmup feedback from ``(ue_ids, H_chunk)`` batches."""
    for ue_ids, h_chunk in h_chunks:
        for row, ue in enumerate(ue_ids):
            feedback_fn(
                p,
                ue,
                drop.range_loss[:, ue],
                h_chunk[row],
                int(drop.serving_cell[ue]),
            )


def warmup_channel(
    p: SimParams,
    drop: ChannelDrop,
    channel_model: ChannelModel,
    *,
    feedback_fn: WarmupCallback[None],
) -> None:
    """Warm up from retained, temporarily cached, or streamed initial channels.

    Args:
        p: Derived simulation parameters, including UE count and runtime.
        drop: Attachment data and per-link state for the current drop.
        channel_model: Channel backend used to regenerate slot-one channels
            when neither retained channels nor a temporary cache is available.
        feedback_fn: Callback receiving parameters, global UE index, per-cell
            range loss in dB, a complex UE channel shaped
            ``(cells, frequency bins, rx ports, tx ports)``, and serving-cell index.

    Returns:
        None; invokes the feedback callback once for every UE.
    """
    if drop.H or drop._warmup_channels:
        warmup_all(p, drop, feedback_fn=feedback_fn)
    else:
        warmup_all_chunked(
            p,
            drop,
            channel_model.gen_slot_chunks(drop.states, 1),
            feedback_fn=feedback_fn,
        )
