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

"""Muon (+ auxiliary AdamW) and AdamW optimizers.

Muon reference: https://kellerjordan.github.io/posts/muon/. The optimizer itself, ``SingleDeviceMuonWithAuxAdam``, comes
from the ``muon`` package (https://github.com/KellerJordan/Muon, MIT License), installed from the pinned commit in
requirements.txt; this module only decides which parameters Muon optimises and builds the parameter groups.
"""
import inspect
from typing import Any, Iterable, List, Tuple

import torch
import torch.optim as optim
from muon import SingleDeviceMuonWithAuxAdam


MUON_NDIM = (2, 4)      # tensor ranks optimised by Muon: matrices and convolution filters
MUON_PIN = "git+https://github.com/KellerJordan/Muon@f98f1cacc0263b04290753e32be8d498c1efc806"


def check_muon_package() -> None:
    """Fail early on the PyPI release muon-optimizer 0.1.0, which has the same version as the pinned commit.

    That release has no ``closure`` argument in ``step()`` (Lightning passes one) and breaks on convolution
    filters; pip keeps it in an existing environment because the version numbers match.
    """
    if "closure" not in inspect.signature(SingleDeviceMuonWithAuxAdam.step).parameters:
        raise ImportError("the installed muon package is the PyPI release muon-optimizer 0.1.0, which this framework "
                          "cannot use; reinstall the pinned commit: python -m pip install --no-deps --force-reinstall "
                          f"'muon-optimizer @ {MUON_PIN}'")


def muon_param_split(model: torch.nn.Module) -> Tuple[List[Tuple[str, torch.nn.Parameter]],
                                                      List[Tuple[str, torch.nn.Parameter]]]:
    """(muon, adamw) lists of (name, param).

    Matrices (2-D) and convolution filters (4-D) of the encoder / decoder / bottleneck stages go to
    Muon. Everything else goes to AdamW: embedding, head, norms, biases and the 3-D relative-position
    bias tables of the window attention (an N x 1 "matrix" is a bias, which Muon's orthogonalisation
    would reduce to a fixed-length direction).
    """
    hidden_names = ("enc_stage", "dec_stage", "bottleneck")
    muon, other = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim in MUON_NDIM and any(h in name for h in hidden_names):
            muon.append((name, p))
        else:
            other.append((name, p))
    return muon, other


def create_optimizer(cfg: Any, model: torch.nn.Module) -> torch.optim.Optimizer:
    """Build the optimizer.

    cfg: OptimizerConfig fields + ``lr``, ``warmup_epochs``, ``fresh_param_lr_mult``,
    ``fresh_param_warmup_epochs``. With ``fresh_param_lr_mult != 1`` the parameters
    listed in ``model._fresh_param_names`` (not transferred by the warm start) get
    separate groups with ``lr * mult`` and their own warmup; the per-group warmups are
    stored on ``optimizer._per_group_warmup_epochs`` for the scheduler.
    """
    name = cfg.opt.lower()
    wd = cfg.weight_decay
    if name == "muon":
        check_muon_package()
        muon_params, other_params = muon_param_split(model)
        mult = float(getattr(cfg, "fresh_param_lr_mult", 1.0) or 1.0)
        fresh = getattr(model, "_fresh_param_names", None) or set()
        if mult != 1.0 and len(fresh) > 0:
            def split(named: Iterable[Tuple[str, torch.nn.Parameter]]) -> Tuple[List[torch.nn.Parameter],
                                                                                List[torch.nn.Parameter]]:
                """Split (name, param) pairs into (warm-started, fresh) parameter lists."""
                return [p for n, p in named if n not in fresh], [p for n, p in named if n in fresh]
            mw, mf = split(muon_params)
            aw, af = split(other_params)
            fwu = float(getattr(cfg, "fresh_param_warmup_epochs", cfg.warmup_epochs) or cfg.warmup_epochs)
            nwu = float(cfg.warmup_epochs)
            groups, warmups = [], []
            if mw:
                groups.append({"params": mw, "use_muon": True, "lr": cfg.lr, "weight_decay": wd}); warmups.append(nwu)
            if aw:
                groups.append({"params": aw, "use_muon": False, "lr": cfg.lr * 0.45, "betas": tuple(cfg.betas),
                               "weight_decay": wd}); warmups.append(nwu)
            if mf:
                groups.append({"params": mf, "use_muon": True, "lr": cfg.lr * mult, "weight_decay": wd}); warmups.append(fwu)
            if af:
                groups.append({"params": af, "use_muon": False, "lr": cfg.lr * 0.45 * mult, "betas": tuple(cfg.betas),
                               "weight_decay": wd}); warmups.append(fwu)
            optimizer = SingleDeviceMuonWithAuxAdam(groups)
            optimizer._per_group_warmup_epochs = warmups
            print(f"[optim] fresh-param LR groups: mult={mult} warmup={fwu}ep | fresh muon={len(mf)} "
                  f"adamw={len(af)} | group LRs={[g['lr'] for g in groups]}")
            return optimizer
        return SingleDeviceMuonWithAuxAdam([
            {"params": [p for _, p in muon_params], "use_muon": True, "lr": cfg.lr, "weight_decay": wd},
            {"params": [p for _, p in other_params], "use_muon": False, "lr": cfg.lr * 0.45,
             "betas": tuple(cfg.betas), "weight_decay": wd},
        ])
    if name == "adamw":
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "bias" in n or "norm" in n or "embed" in n:
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
        return optim.AdamW(groups, lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.opt_eps)
    raise ValueError(f"Unsupported optimizer: {cfg.opt!r} (expected 'muon' or 'adamw')")
