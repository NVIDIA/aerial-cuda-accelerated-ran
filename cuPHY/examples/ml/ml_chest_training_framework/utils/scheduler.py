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

import math
from typing import Any, Callable

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, LRScheduler, SequentialLR


def create_scheduler(cfg: Any, optimizer: Optimizer, total_steps: int, epochs: int) -> LRScheduler:
    """Linear warmup (``cfg.warmup_epochs``) followed by cosine decay to ``cfg.min_lr``.

    Stepped once per optimizer step. When the optimizer carries per-group warmups
    (fresh-parameter groups, see ``create_optimizer``) every group warms up over its
    own number of epochs from ``base_lr * warmup_lr / lr`` and then decays to min_lr.
    """
    if cfg.sched != "cosine":
        raise ValueError(f"Unsupported scheduler: {cfg.sched!r} (expected 'cosine')")
    steps_per_epoch = total_steps / float(epochs)
    per_group = getattr(optimizer, "_per_group_warmup_epochs", None)
    if per_group is not None:
        warm_ratio = float(cfg.warmup_lr) / float(cfg.lr)

        def make(base_lr: float, warmup_epochs: float) -> Callable[[int], float]:
            """LR multiplier for one parameter group: linear warm-up then the main schedule."""
            ws = int(warmup_epochs * steps_per_epoch)
            main = max(1, total_steps - ws)
            eta = float(cfg.min_lr) / float(base_lr)

            def fn(step: int) -> float:
                """LR multiplier at optimizer step `step`."""
                if ws > 0 and step < ws:
                    return warm_ratio + (1.0 - warm_ratio) * (step / ws)
                prog = min(1.0, (step - ws) / main)
                return eta + (1.0 - eta) * 0.5 * (1.0 + math.cos(math.pi * prog))
            return fn
        return LambdaLR(optimizer, lr_lambda=[make(g["lr"], per_group[i]) for i, g in enumerate(optimizer.param_groups)])

    if cfg.warmup_epochs > 0:
        warmup_steps = int(cfg.warmup_epochs * steps_per_epoch)
        warmup = LinearLR(optimizer, start_factor=cfg.warmup_lr / cfg.lr, end_factor=1.0, total_iters=warmup_steps)
        main = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=cfg.min_lr)
        return SequentialLR(optimizer, schedulers=[warmup, main], milestones=[warmup_steps])
    return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=cfg.min_lr)
