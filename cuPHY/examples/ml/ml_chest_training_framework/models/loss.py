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

import torch
import torch.nn as nn


class PerSampleLogNMSELoss(nn.Module):
    """``log_weight * mean_i log(NMSE_i + nmse_add) + mse_weight * MSE``.

    NMSE_i = ||pred_i - y_i||^2 / ||y_i||^2 is computed per sample, so the log term
    directly optimises the mean-of-dB evaluation metric (every sample weighs the same
    regardless of SNR); the plain MSE term adds the aggregate (low-SNR dominated)
    objective. The per-sample NMSE is floored at ``nmse_floor`` and capped at 1e4
    (non-finite values from a rare fp16 overflow are mapped into that range so a bad
    batch cannot turn the loss into NaN).
    """

    def __init__(self, eps: float = 1e-8, nmse_floor: float = 1e-6, mse_weight: float = 0.0, nmse_add: float = 0.0,
                 log_weight: float = 1.0) -> None:
        """Loss weights from the train config."""
        super().__init__()
        self.eps = float(eps)
        self.nmse_floor = float(nmse_floor)
        self.mse_weight = float(mse_weight)
        self.nmse_add = float(nmse_add)
        self.log_weight = float(log_weight)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        p = pred.float(); t = target.float()
        dims = tuple(range(1, p.ndim))
        num = (p - t).pow(2).sum(dim=dims)
        den = t.pow(2).sum(dim=dims).clamp(min=self.eps)
        nmse = torch.nan_to_num(num / den, nan=1e4, posinf=1e4, neginf=self.nmse_floor)
        nmse = nmse.clamp(min=self.nmse_floor, max=1e4)
        loss = torch.log(nmse + self.nmse_add).mean()
        if self.log_weight != 1.0:
            loss = self.log_weight * loss
        if self.mse_weight > 0.0:
            loss = loss + self.mse_weight * (p - t).pow(2).mean()
        return loss.to(pred.dtype)


def create_loss(loss_name: str = "lognmse", eps: float = 1e-8, omega: float = 0.0, nmse_add: float = 0.0,
                log_weight: float = 1.0) -> nn.Module:
    """Loss module named by the train config."""
    name = loss_name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "lognmse":
        return PerSampleLogNMSELoss(eps=eps, mse_weight=omega, nmse_add=nmse_add, log_weight=log_weight)
    raise ValueError(f"Unsupported loss_name: {loss_name!r} (expected 'lognmse' or 'mse')")
