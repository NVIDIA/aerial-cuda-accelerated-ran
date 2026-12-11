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

"""Exponential moving average of the model weights (Lightning callback)."""
from copy import deepcopy
from typing import Any, Dict, Iterable, Optional, Union

import pytorch_lightning as pl
import torch
import torch.nn as nn
from pytorch_lightning.callbacks import Callback


class EMAModel(nn.Module):
    """EMA copy of a model with decay warmup ``1 - (1 + step)^(-2/3)`` capped at ``decay``.

    Floating-point parameters *and* buffers are averaged; integer buffers are copied.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, min_decay: float = 0.0, warmup_gamma: float = 1.0,
                 warmup_power: float = 2 / 3, device: Optional[Union[str, torch.device]] = None) -> None:
        """Shadow copy of the model parameters for an exponential moving average."""
        super().__init__()
        self.module = deepcopy(model)
        self.module.eval()
        self.decay = decay
        self.min_decay = min_decay
        self.warmup_gamma = warmup_gamma
        self.warmup_power = warmup_power
        self.collected_params = []
        if device is not None:
            self.module.to(device=device)

    def get_decay(self, step: int) -> float:
        """EMA decay at the current update (with optional warm-up)."""
        step = max(0, step - 1)
        if step <= 0:
            return 0.0
        decay = 1 - (1 + step / self.warmup_gamma) ** -self.warmup_power
        return max(min(decay, self.decay), self.min_decay)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        """EMA update of the shadow weights from the model."""
        decay = self.get_decay(step)
        ema_vals, model_vals = [], []
        for ema_v, model_v in zip(self.module.state_dict().values(), model.state_dict().values()):
            if ema_v.is_floating_point():
                ema_vals.append(ema_v)
                model_vals.append(model_v)
            else:
                ema_v.copy_(model_v)
        torch._foreach_lerp_(ema_vals, model_vals, weight=1. - decay)

    def store(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Save the current model weights."""
        self.collected_params = [p.clone() for p in parameters]

    def restore(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Restore the weights saved by store()."""
        for c, p in zip(self.collected_params, parameters):
            p.data.copy_(c.data)
        self.collected_params = []

    def copy_to(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Copy the EMA weights into the model."""
        for ema_p, p in zip(self.module.parameters(), parameters):
            p.data.copy_(ema_p.data)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Forward pass (see the class docstring)."""
        return self.module(*args, **kwargs)


class EMACallback(Callback):
    """Maintains the EMA, swaps the EMA weights in for validation and saves them in
    the checkpoint under ``state_dict_ema`` (used by ``init_from_ckpt(use_ema=True)``)."""

    def __init__(self, decay: float = 0.999) -> None:
        """EMA settings from the train config."""
        super().__init__()
        self.decay = decay
        self.ema_model = None

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Create the EMA copy of the model."""
        if self.ema_model is None:
            self.ema_model = EMAModel(pl_module.model, decay=self.decay, device=pl_module.device)
            print(f"[EMA] initialized with decay {self.decay}")
        pl_module.ema_model = self.ema_model.module

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs: Any, batch: Any,
                           batch_idx: int) -> None:
        """Update the EMA after every training batch."""
        self.ema_model.update(pl_module.model, step=trainer.global_step)

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Validate with the EMA weights."""
        if self.ema_model:
            self.ema_model.store(pl_module.model.parameters())
            self.ema_model.copy_to(pl_module.model.parameters())

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Restore the raw weights after validation."""
        if self.ema_model:
            self.ema_model.restore(pl_module.model.parameters())

    def on_save_checkpoint(self, trainer: pl.Trainer, pl_module: pl.LightningModule,
                           checkpoint: Dict[str, Any]) -> None:
        """Store the EMA weights in the checkpoint (state_dict_ema)."""
        if self.ema_model:
            checkpoint["state_dict_ema"] = self.ema_model.module.state_dict()
