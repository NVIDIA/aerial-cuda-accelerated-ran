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

"""Batch transforms: complex LS estimates / targets -> real-valued network tensors."""
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class DMRSTransform:
    """Channel-stacked layout used by the network.

    ``transform_batch``  : clean_input [B, F, P, R, T] (complex) -> x [B*P, 2R, F, T]
                           (R real channels followed by R imaginary channels),
                           optionally normalised to unit average power per sample.
    ``target_transform`` : H_gt [B, P, R, 2F, T] (complex) -> y [B*P, 2R, 2F, T], divided
                           by the same per-sample norm as the input.

    ``target_freq_len`` (DMRS sub-carriers) center-crops / zero-pads the frequency axis;
    the caller may override it temporarily (e.g. for batch-padded grids).
    """

    def __init__(self, normalize_input: bool = True, target_freq_len: Optional[int] = None) -> None:
        """Keep the normalisation flag and the target frequency length."""
        self.normalize_input = normalize_input
        self.target_freq_len = target_freq_len

    def _center_crop_freq(self, x: torch.Tensor) -> torch.Tensor:
        """Centre-crop the frequency axis to target_freq_len (no-op if unset or equal)."""
        if self.target_freq_len is None or self.target_freq_len <= 0:
            return x
        freq_len = x.shape[2]
        if freq_len == self.target_freq_len:
            return x
        if freq_len > self.target_freq_len:
            start = (freq_len - self.target_freq_len) // 2
            return x[:, :, start:start + self.target_freq_len, :]
        pad_total = self.target_freq_len - freq_len
        return F.pad(x, (0, 0, pad_total // 2, pad_total - pad_total // 2))

    @staticmethod
    def _format_data(data: torch.Tensor) -> torch.Tensor:
        """complex64 for complex tensors, float32 otherwise."""
        return data.to(torch.complex64) if data.is_complex() else data.float()

    def transform_batch(self, clean_input: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """LS batch [B, F, P, R, T] -> real network input [B*P, 2R, F, T] and the normaliser."""
        B, Fq, P, R, T = clean_input.shape
        x = clean_input.permute(0, 2, 3, 1, 4).reshape(B * P, R, Fq, T)
        x = self._format_data(x) / np.sqrt(2)
        x = self._center_crop_freq(x)
        norm = None
        if self.normalize_input:
            power = torch.mean(torch.abs(x) ** 2, dim=(1, 2, 3), keepdim=True)
            norm = torch.sqrt(power) + 1e-12
            x = x / norm
        return torch.cat([x.real, x.imag], dim=1), norm

    def target_transform(self, H_gt: torch.Tensor, norm_factor: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Full-grid channel [B, P, R, 2F, T] -> real target [B*P, 2R, 2F, T], optionally normalised."""
        B, D1, D2, Fq, T = H_gt.shape
        H = self._format_data(H_gt.reshape(B * D1, D2, Fq, T))
        if self.target_freq_len is not None:
            # the target lives on the full grid (2x the DMRS sub-carriers)
            self.target_freq_len *= 2
            H = self._center_crop_freq(H)
            self.target_freq_len = int(self.target_freq_len // 2)
        if norm_factor is not None:
            H = H / norm_factor
        return torch.cat([H.real, H.imag], dim=1)
