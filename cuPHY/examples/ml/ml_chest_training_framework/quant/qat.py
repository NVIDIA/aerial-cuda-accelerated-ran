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


"""Quantisation-aware fine-tuning of the deployed network (docs/QAT.md).

``QuantizedNetwork`` wraps the differentiable fake-quantised chain (``quant.chain``) as an ``nn.Module`` whose
parameters are the calibrated parameters of a deploy bundle. ``QATLightningModule`` is the training module of the
framework (variable-PRB cropping, loss, EMA-aware validation, scheduler) with that network in place of the
floating-point one.
The activation scales and the boundary scales stay at their calibrated values; the accumulator headroom is recomputed
after the fine-tuning (``finalize_bundle``).
"""
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from pytorch_lightning.utilities.types import OptimizerLRScheduler
from torch import nn

from models.lightning_module import ChestLightningModule
from models.pad import check_pad_config
from quant.boundary import make_boundary_specs
from quant.calibrate import CalibrationBatch, CalibrationConfig, CalibrationResult, search_headroom
from quant.bundle import write_bundle
from quant.chain import GRID_ALIGN, QuantizedChain, prepare_input
from quant.clamp import ClampConfig, all_sites, site_family

_FROZEN_SUFFIXES = (".running_sqmean", "._pn_init")


def _unused_keys(params: Mapping[str, torch.Tensor], clamp: ClampConfig) -> List[str]:
    """Names of the parameters that no clamp site of ``clamp`` reads (the smooth-clamp parameters of hard sites)."""
    unused: List[str] = []
    guard_modes: Dict[str, List[str]] = {}
    for site in all_sites():
        family = site_family(site)
        mode = clamp.mode_of(family, site)
        if family == "pn":
            if mode == "hard":
                unused += [site + suffix for suffix in (".clamp_a", ".clamp_b", ".clamp_ta", ".clamp_tb")]
        elif family == "guard":
            guard_modes.setdefault(site.split("#")[0], []).append(mode)
        elif mode == "hard":
            unused.append(site + ".gmc_log_tau")
    for block, modes in guard_modes.items():
        if all(m == "hard" for m in modes):
            unused += [block + suffix for suffix in (".clamp_a", ".clamp_gap", ".clamp_ta", ".clamp_tb")]
    return [key for key in unused if key in params]


class QuantizedNetwork(nn.Module):
    """Trainable fake-quantised network.

    Floating-point parameters are ``nn.Parameter`` (names with ``.`` replaced by ``__``) except the normalisation
    statistics, the unused smooth-clamp parameters and, with ``learn_bounds=False``, the calibrated clamp bounds, which
    are buffers.

    Args:
        params: Calibrated parameters ``{name: tensor}`` (``CalibrationResult.params``), on the training device.
        clamp: Clamp configuration of ``params``.
        act_scales: Frozen activation scales.
        headroom: Frozen accumulator headroom used for the weight scales during the fine-tuning.
        boundary_scales: Frozen boundary scales.
        boundary_modes: Boundary modes string.
        fp16_ops: Operators that stay unquantised.
        learn_bounds: Train the calibrated clamp bounds (``hc_*``).
        p2_fold: Recorded in the bundle.
    """

    single_symbol = True

    def __init__(self, params: Mapping[str, torch.Tensor], clamp: ClampConfig, act_scales: Mapping[str, float],
                 headroom: Mapping[str, torch.Tensor], boundary_scales: Mapping[str, Mapping],
                 boundary_modes: str, fp16_ops: Sequence[str], learn_bounds: bool = True,
                 p2_fold: bool = True) -> None:
        super().__init__()
        self.clamp = clamp
        self.act_scales = dict(act_scales)
        self.boundary_scales = boundary_scales
        self.boundary_modes = boundary_modes
        self.fp16_ops = list(fp16_ops)
        self.p2_fold = p2_fold
        self.headroom = {k: v.detach().clone() for k, v in headroom.items()}
        unused = set(_unused_keys(params, clamp))
        self._names: Dict[str, str] = {}
        self.bound_keys: List[str] = []
        for key, value in params.items():
            attr = key.replace(".", "__")
            self._names[key] = attr
            trainable = (value.is_floating_point() and not key.endswith(_FROZEN_SUFFIXES) and key not in unused
                         and (learn_bounds or ".hc_" not in key))
            if trainable:
                self.register_parameter(attr, nn.Parameter(value.detach().clone().float()))
                if ".hc_" in key:
                    self.bound_keys.append(attr)
            else:
                self.register_buffer(attr, value.detach().clone())
        self._chain = QuantizedChain(self._live(), clamp, act_scales, headroom, {}, fp16_ops, differentiable=True)

    def _live(self) -> Dict[str, torch.Tensor]:
        """The current parameters and buffers under their original names."""
        return {key: getattr(self, attr) for key, attr in self._names.items()}

    def freq_alignment(self) -> int:
        """Input heights are padded to a multiple of this."""
        return GRID_ALIGN

    def bound_parameters(self) -> List[nn.Parameter]:
        """The clamp-bound parameters (trained in their own optimizer group)."""
        return [getattr(self, attr) for attr in self.bound_keys]

    def forward(self, x: torch.Tensor, snr_db: Optional[torch.Tensor] = None,
                reliability_mask: Optional[torch.Tensor] = None,
                allocation_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Network core on the normalised input ``[B, 8, F, T]`` (``snr_db`` is accepted and ignored)."""
        live = self._live()
        with torch.no_grad():
            specs = make_boundary_specs(self.boundary_modes, self.boundary_scales, live, self.act_scales,
                                        self.clamp, self.p2_fold)
        self._chain.params = live
        self._chain.boundaries = specs
        return self._chain.forward_core(x, reliability_mask, allocation_mask)

    def export_params(self) -> Dict[str, torch.Tensor]:
        """Detached parameters and buffers under their original names (fp32 for the floating-point ones)."""
        return {k: (v.detach().float() if v.is_floating_point() else v.detach()).clone()
                for k, v in self._live().items()}


class QATLightningModule(ChestLightningModule):
    """Training module of the framework with a ``QuantizedNetwork`` as the network.

    Build it like ``ChestLightningModule`` (the constructor loads the floating-point checkpoint of ``model_cfg``), take
    ``system.model`` through ``quant.fold.folded_parameters``, calibrate, and attach the network with ``attach``.
    """

    def __init__(self, *args: Any, bounds_lr_mult: float = 1.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.bounds_lr_mult = float(bounds_lr_mult)

    def attach(self, network: QuantizedNetwork) -> None:
        """Replace the floating-point network by the quantised one."""
        self.model = network

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Optimizer of the weights as in the base module, plus an AdamW group without weight decay for the bounds."""
        from utils.optimizer import create_optimizer
        from utils.scheduler import create_scheduler
        network: QuantizedNetwork = self.model
        oc = self.opt_cfg
        oc.lr = self.sched_cfg.lr
        oc.warmup_epochs = self.sched_cfg.warmup_epochs
        oc.fresh_param_lr_mult = 1.0
        oc.fresh_param_warmup_epochs = float(self.sched_cfg.warmup_epochs)
        bounds = network.bound_parameters()
        for p in bounds:
            p.requires_grad_(False)                      # the group is added below
        optimizer = create_optimizer(oc, network)
        for p in bounds:
            p.requires_grad_(True)
        if bounds:
            group = {"params": bounds, "weight_decay": 0.0, "lr": oc.lr * self.bounds_lr_mult}
            if oc.opt.lower() == "muon":
                group.update(use_muon=False, betas=tuple(oc.betas), eps=1e-10)
            optimizer.add_param_group(group)
        total_steps = self.trainer.estimated_stepping_batches
        scheduler = create_scheduler(self.sched_cfg, optimizer, total_steps, epochs=self.train_cfg.epochs)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def build_calibration_batches(system: ChestLightningModule, batches: Iterable[dict], count: int,
                              pad_mode: Optional[str] = None) -> List[CalibrationBatch]:
    """Calibration batches from data batches, cropped and normalised like validation batches.

    Args:
        system: Training module (provides the variable-PRB cropping and the input normalisation); put in eval mode.
        batches: Iterable of data batches (e.g. the validation loader).
        count: Number of batches to use.
        pad_mode: Band-edge padding of the calibration crops (``models/pad.py``); ``None`` keeps the training
            module's ``random_freq_crop_pad_mode``. The module's setting is restored afterwards.
    """
    system.eval()
    out: List[CalibrationBatch] = []
    train_pad = system.train_cfg.random_freq_crop_pad_mode
    if pad_mode is not None:
        system.train_cfg.random_freq_crop_pad_mode = check_pad_config(pad_mode, system.train_cfg.random_freq_crop_align)
    try:
        out = _calibration_batches(system, batches, count)
    finally:
        system.train_cfg.random_freq_crop_pad_mode = train_pad
    return out


def _calibration_batches(system: ChestLightningModule, batches: Iterable[dict], count: int) -> List[CalibrationBatch]:
    """Body of ``build_calibration_batches`` (crop, normalise, prepare the network input)."""
    out: List[CalibrationBatch] = []
    with torch.no_grad():
        for index, batch in enumerate(batches):
            if index >= count:
                break
            batch = {k: (v.to(system.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            x, _, _, _ = system._common_step(batch, index)
            mask = system._prb_freq_mask
            x0, keys, _, _ = prepare_input(x.float(), mask)
            out.append(CalibrationBatch(x0.cpu(), None if keys is None else (keys[0].cpu(), keys[1].cpu())))
    return out


def network_from_calibration(result: CalibrationResult, cfg: CalibrationConfig, learn_bounds: bool,
                             p2_fold: bool = True) -> QuantizedNetwork:
    """Quantised network from a calibration result."""
    return QuantizedNetwork(result.params, result.clamp, result.act_scales, result.headroom, result.boundary_scales,
                            cfg.boundary_modes, cfg.fp16_ops, learn_bounds, p2_fold)


def finalize_bundle(directory: str, network: QuantizedNetwork, batches: Sequence[CalibrationBatch],
                    cfg: CalibrationConfig, device: str = "cuda"
                    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Write the deploy bundle of a fine-tuned network.

    The accumulator headroom is searched again for the fine-tuned weights (the activation and boundary scales stay at
    their calibrated values).

    Args:
        directory: Bundle directory.
        network: The fine-tuned network (typically the EMA copy).
        batches: Calibration batches for the headroom search.
        cfg: Calibration settings (``fp16_ops``, accumulator target, iterations).
        device: Device of the headroom search (the network may have been moved to the cpu after the training).

    Returns:
        ``(params, headroom)`` of the written bundle.
    """
    params = {k: v.to(device) for k, v in network.export_params().items()}
    headroom = search_headroom(params, batches, network.clamp, network.act_scales, cfg)
    write_bundle(directory, params, network.clamp, network.act_scales, headroom, network.boundary_scales,
                 network.fp16_ops, network.boundary_modes, network.p2_fold)
    return params, headroom
