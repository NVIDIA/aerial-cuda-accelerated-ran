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

"""Band-edge padding helpers of the variable-PRB crop and of the per-PRB evaluation.

Pad modes of a band placed in a larger grid:
  replicate      repeat the edge sub-carrier (default)
  reflect        mirror the band
  edge_pair      repeat the edge PAIR of sub-carriers (keeps the +1/-1 FD-OCC pattern of a CDM layer across the padding)
  type_aware     (formerly ``edge_pair_cdm``, still accepted)  edge_pair for CDM samples (the batch key ``cdm_flag``, set from the
                 entry mode of the data), replicate for all others; the network never sees the flag

The edge-pair modes need the band to start on an even DMRS row (whole PRBs: ``random_freq_crop_align`` 6, the
``eval_prb.py`` placement) and to have an even width; ``check_pad_config`` rejects a configuration that cannot.
"""
import functools
from typing import Optional, Sequence, Union

import torch

PAD_MODES = ("replicate", "reflect", "edge_pair", "type_aware")
PAD_ALIASES = {"edge_pair_cdm": "type_aware"}   # old name of type_aware (checkpoints / configs written before the rename)


def normalize_pad_mode(pad_mode: str) -> str:
    """Map an old pad-mode name to the current one (``edge_pair_cdm`` -> ``type_aware``)."""
    return PAD_ALIASES.get(pad_mode, pad_mode)


def check_pad_config(pad_mode: str, align: int) -> str:
    """Validate a pad mode against the crop alignment and return its canonical name.

    Args:
        pad_mode: a name of ``PAD_MODES`` or an alias (``edge_pair_cdm``).
        align: DMRS sub-carriers per allocation step (``random_freq_crop_align``): band starts and widths are
            multiples of it.

    Raises:
        ValueError: unknown mode, or an edge-pair mode with an odd ``align`` (a band could start on an odd DMRS
            row, where the +1/-1 pattern of the padding would be out of phase).
    """
    mode = normalize_pad_mode(pad_mode)
    if mode not in PAD_MODES:
        raise ValueError(f"random_freq_crop_pad_mode must be one of {PAD_MODES} (or the alias edge_pair_cdm), "
                         f"got {pad_mode!r}")
    if mode in ("edge_pair", "type_aware") and int(align) % 2:
        raise ValueError(f"random_freq_crop_pad_mode {mode!r} needs the band start on an even DMRS row: "
                         f"random_freq_crop_align must be even (6 = whole PRBs), got {align}")
    return mode


def edge_pair_src_index(n_valid: int, start: int, grid: int,
                        device: Optional[Union[str, torch.device]] = None) -> torch.Tensor:
    """Source index (into the valid band) of every grid position, "edge-pair replicate" padding.

    The band occupies [start, start + n_valid) of a grid of `grid` DMRS subcarriers. Outside the band the edge
    PAIR of adjacent subcarriers is repeated periodically, so every padded position copies a band position of
    the same parity and the FD-OCC pattern (+1, -1, +1, -1, ...) of a CDM layer continues across the padding
    (a constant edge fill breaks it). Inside the band the index is the identity.

    Needs an even `n_valid` and an even `start` (whole PRBs: 6 DMRS subcarriers per PRB). The result is cached per
    (n_valid, start, grid, device) and shared between calls: do not modify it in place.
    """
    if n_valid < 2 or n_valid % 2 or start % 2:
        raise ValueError(f"edge_pair padding needs an even band width >= 2 and an even start, got "
                         f"n_valid={n_valid}, start={start}")
    return _edge_pair_src_index_cached(int(n_valid), int(start), int(grid), None if device is None else torch.device(device))


@functools.lru_cache(maxsize=4096)
def _edge_pair_src_index_cached(n_valid: int, start: int, grid: int, device: Optional[torch.device]) -> torch.Tensor:
    # The index depends only on (n_valid, start, grid, device) and the crops draw them from a small set, so it is
    # built once and reused on the per-batch path. The returned tensor is shared: callers must not modify it.
    rel = torch.arange(grid, device=device) - start
    last_pair = n_valid - 2
    return torch.where(rel < 0, rel.remainder(2),
                       torch.where(rel > last_pair + 1, last_pair + (rel - last_pair).remainder(2), rel))


def cdm_mask_from_flag(flag: Optional[Union[torch.Tensor, Sequence[float]]], batch_size: int,
                       device: Optional[Union[str, torch.device]] = None) -> torch.Tensor:
    """Per-sample bool [B]: True for a CDM sample, from the data's `cdm_flag`.

    `flag` is [B] (0/1 scalar) or [B, 2] (one-hot [FDM, CDM]); None (a data set without the flag, e.g. SIMO) gives
    all-False. Used only to choose the band-edge padding of a sample (see `type_aware`), not as a model input.
    """
    if flag is None:
        return torch.zeros(batch_size, dtype=torch.bool, device=device)
    if not torch.is_tensor(flag):
        flag = torch.tensor(flag)
    flag = flag.to(device) if device is not None else flag
    if flag.ndim == 2 and flag.shape[-1] == 2:
        return flag.argmax(dim=-1) == 1
    return flag.reshape(-1).round() == 1


def pad_row(row: torch.Tensor, band: torch.Tensor, start: int, pad_mode: str, is_cdm: bool = False) -> None:
    """Fill ``row`` [Fb, ...] in place: ``band`` [L, ...] at [start, start + L), padding on both sides by ``pad_mode``."""
    pad_mode = normalize_pad_mode(pad_mode)
    Fb, L = row.shape[0], band.shape[0]
    row[start:start + L] = band
    if pad_mode == "reflect" and L > 1:
        period = 2 * (L - 1)
        if start > 0:
            r = torch.arange(start, 0, -1, device=row.device) % period
            row[:start] = band[torch.where(r <= L - 1, r, period - r)]
        rp = Fb - (start + L)
        if rp > 0:
            r = torch.arange(1, rp + 1, device=row.device) % period
            row[start + L:] = band[(L - 1) - torch.where(r <= L - 1, r, period - r)]
    elif pad_mode == "edge_pair" or (pad_mode == "type_aware" and is_cdm):
        row[:] = band[edge_pair_src_index(L, start, Fb, row.device)]
    else:
        row[:start] = band[0:1]
        row[start + L:] = band[-1:]
