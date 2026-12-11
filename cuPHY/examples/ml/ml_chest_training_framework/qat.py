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

"""Quantisation-aware fine-tuning (docs/QAT.md).

    python qat.py --config configs/examples/qat_released.json --model.pretrain_path <checkpoint> \
        --model.pretrain_use_ema true

Steps: load the floating-point checkpoint, fold it, calibrate the clamp bounds, the FP8 scales and the boundary
scales on validation batches, report the post-training-quantised validation NMSE, fine-tune the quantised network (the
framework's loss, optimizer, schedule and EMA; the activation and boundary scales are frozen), recompute the
accumulator headroom, write the deploy bundle (``<run>/bundle``) and the runtime weight set (``<run>/weights``).
"""
import argparse
import os
from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint

from configs import (ModelConfig, OptimizerConfig, QuantConfig, SchedulerConfig, TrainConfig, add_section_args,
                     apply_section_args, get_data_registration, load_config_file, save_all_configs,
                     update_dataclass_from_dict)
from dataset import DMRSTransform, MLWirelessDataModule
from quant import export_runtime_weights, load_bundle, write_bundle
from quant.calibrate import CalibrationConfig, CalibrationResult, calibrate_network
from quant.fold import folded_parameters
from quant.qat import (QATLightningModule, build_calibration_batches, finalize_bundle, network_from_calibration)
from utils.ema import EMACallback
from utils.logger import CSVLogger

SECTIONS = (("train", TrainConfig), ("model", ModelConfig), ("opt", OptimizerConfig), ("sched", SchedulerConfig),
            ("quant", QuantConfig))


class EpochMemCleanup(Callback):
    """Free the CUDA cache after every epoch (variable grid sizes)."""

    def on_train_epoch_end(self, *args: Any, **kwargs: Any) -> None:
        """Free Python garbage and the CUDA cache."""
        import gc
        gc.collect()
        torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    """Command-line arguments: config file, a few short options and ``--section.field`` overrides."""
    parser = argparse.ArgumentParser(description="ML ChEst quantisation-aware fine-tuning")
    parser.add_argument("--config", required=True, help="JSON config file")
    parser.add_argument("--limit_train_batches", type=int, default=None, help="batches per training epoch (debug)")
    parser.add_argument("--limit_val_batches", type=int, default=None, help="batches per validation (debug)")
    parser.add_argument("--calibrate_only", action="store_true", help="stop after the calibration (PTQ bundle)")
    for section, cls in SECTIONS:
        add_section_args(parser, section, cls)
    return parser.parse_args()


def resolve_configs(args: argparse.Namespace) -> Tuple[TrainConfig, ModelConfig, OptimizerConfig, SchedulerConfig,
                                                       QuantConfig]:
    """Config sections: dataclass defaults < JSON file < ``--section.field`` overrides."""
    configs = tuple(cls() for _, cls in SECTIONS)
    file_cfg = load_config_file(args.config)
    for (section, _), dc in zip(SECTIONS, configs):
        update_dataclass_from_dict(dc, file_cfg.get(section, {}), section)
        for name, value in apply_section_args(dc, args, section).items():
            print(f"[config] override {section}.{name} = {value!r}")
    return configs


def build_system(train_cfg: TrainConfig, model_cfg: ModelConfig, opt_cfg: OptimizerConfig,
                 sched_cfg: SchedulerConfig, quant_cfg: QuantConfig) -> Tuple[QATLightningModule, MLWirelessDataModule]:
    """Training module (floating-point checkpoint loaded) and data module of a run."""
    registration = get_data_registration(train_cfg.data_version, train_cfg.data_root, train_cfg.data_registry)
    data = MLWirelessDataModule(registration, batch_size=train_cfg.batch_size, num_workers=train_cfg.num_workers)
    transform = DMRSTransform(normalize_input=train_cfg.normalize_input,
                              target_freq_len=train_cfg.model_input_freq_len)
    system = QATLightningModule(model_cfg=asdict(model_cfg), train_cfg=asdict(train_cfg), opt_cfg=asdict(opt_cfg),
                                sched_cfg=asdict(sched_cfg), transform=transform,
                                logger=CSVLogger(save_dir=train_cfg.output_dir, name=train_cfg.log_name),
                                bounds_lr_mult=quant_cfg.bounds_lr_mult)
    return system, data


def calibration_config(quant_cfg: QuantConfig) -> CalibrationConfig:
    """Calibration settings of a run."""
    return CalibrationConfig(fp16_ops=[s for s in quant_cfg.fp16_ops.split(",") if s],
                             boundary_modes=quant_cfg.boundary_modes, clamp_fit_steps=quant_cfg.clamp_fit_steps,
                             seed=quant_cfg.calibration_seed, limit_smooth_bounds=quant_cfg.limit_smooth_bounds)


def calibrate_system(system: QATLightningModule, data: MLWirelessDataModule, quant_cfg: QuantConfig, device: int
                     ) -> Tuple[CalibrationResult, List, CalibrationConfig]:
    """Fold the loaded checkpoint and calibrate it on validation batches.

    Returns:
        ``(result, calibration batches, calibration config)``.
    """
    data.setup("fit")
    system.to(f"cuda:{device}")
    batches = build_calibration_batches(system, data.val_dataloader(), quant_cfg.calibration_batches,
                                        quant_cfg.calibration_pad_mode)
    print(f"[calibration] {len(batches)} batches, {sum(b.x0.shape[0] for b in batches)} rows")
    params: Dict[str, torch.Tensor] = {k: v.to(f"cuda:{device}") for k, v in folded_parameters(system.model).items()}
    cfg = calibration_config(quant_cfg)
    return calibrate_network(params, batches, cfg), batches, cfg


def make_trainer(train_cfg: TrainConfig, args: argparse.Namespace, output_dir: str, callbacks: list) -> pl.Trainer:
    """Trainer of a run: fp32 (the quantised network runs outside autocast) on one GPU."""
    kwargs = {k: getattr(args, k) for k in ("limit_train_batches", "limit_val_batches") if getattr(args, k) is not None}
    return pl.Trainer(accelerator="gpu", devices=[train_cfg.device_index], max_epochs=train_cfg.epochs,
                      gradient_clip_val=train_cfg.clip_grad,
                      accumulate_grad_batches=int(train_cfg.accumulate_grad_batches),
                      log_every_n_steps=train_cfg.log_interval, default_root_dir=output_dir, callbacks=callbacks,
                      precision=32, benchmark=False, deterministic=False,
                      reload_dataloaders_every_n_epochs=int(train_cfg.reload_dataloaders_every_n_epochs), **kwargs)


class _NullLogger:
    """Logger that writes nothing (standalone validations must not touch the training logs)."""

    def setup(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def teardown(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def log_val_epoch(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def log_train_step(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""


def validate(trainer: pl.Trainer, system: QATLightningModule, data: MLWirelessDataModule) -> Dict[str, float]:
    """Validation metrics of the current weights (without writing the CSV logs)."""
    logger = system.internal_logger
    system.internal_logger = _NullLogger()
    try:
        return trainer.validate(system, datamodule=data)[0]
    finally:
        system.internal_logger = logger


def main() -> None:
    """Calibrate, fine-tune and export."""
    args = parse_args()
    train_cfg, model_cfg, opt_cfg, sched_cfg, quant_cfg = resolve_configs(args)
    # the calibration allocates on the current device (bare .cuda() / device="cuda"): make it the selected one
    torch.cuda.set_device(train_cfg.device_index)
    output_dir = os.path.join(train_cfg.output_dir, train_cfg.log_name)
    os.makedirs(output_dir, exist_ok=True)
    save_all_configs(output_dir, train=train_cfg, model=model_cfg, opt=opt_cfg, sched=sched_cfg, quant=quant_cfg)
    pl.seed_everything(train_cfg.seed)
    bundle_dir = quant_cfg.bundle_dir or os.path.join(output_dir, "bundle")

    system, data = build_system(train_cfg, model_cfg, opt_cfg, sched_cfg, quant_cfg)
    result, batches, cal_cfg = calibrate_system(system, data, quant_cfg, train_cfg.device_index)
    system.attach(network_from_calibration(result, cal_cfg, quant_cfg.learn_bounds, quant_cfg.p2_fold))
    if args.calibrate_only:
        write_bundle(bundle_dir, result.params, result.clamp, result.act_scales, result.headroom,
                     result.boundary_scales, cal_cfg.fp16_ops, cal_cfg.boundary_modes, quant_cfg.p2_fold)
        print(f"[calibration] post-training-quantised bundle written to {bundle_dir}")
        return

    validator = make_trainer(train_cfg, args, output_dir, [])
    ptq = validate(validator, system, data)
    print(f"[qat] post-training-quantised validation: {ptq}")

    ckpt_dir = os.path.join(output_dir, "checkpoints")
    ema = EMACallback(decay=train_cfg.ema_decay)
    callbacks = [LearningRateMonitor(logging_interval="step"), EpochMemCleanup(), ema,
                 ModelCheckpoint(dirpath=ckpt_dir, filename="latest_epoch", monitor=None, save_top_k=1,
                                 save_on_train_epoch_end=True),
                 EarlyStopping(monitor="val_nmse_db_persample", patience=train_cfg.patience_epochs, mode="min",
                               min_delta=train_cfg.early_stop_min_delta)]
    trainer = make_trainer(train_cfg, args, output_dir, callbacks)
    trainer.fit(system, datamodule=data)
    qat = validate(trainer, system, data)
    print(f"[qat] after fine-tuning (EMA weights): {qat}")
    print(f"[qat] val_nmse_db_persample: PTQ {ptq.get('val_nmse_db_persample'):.4f} dB -> "
          f"QAT {qat.get('val_nmse_db_persample'):.4f} dB")

    finalize_bundle(bundle_dir, ema.ema_model.module, batches, cal_cfg, f"cuda:{train_cfg.device_index}")
    print(f"[qat] deploy bundle written to {bundle_dir}")
    if quant_cfg.export:
        weights_dir = os.path.join(output_dir, "weights")
        export_runtime_weights(load_bundle(bundle_dir, device=f"cuda:{train_cfg.device_index}",
                                           hc_hi_clip=quant_cfg.hc_hi_clip), weights_dir)
        print(f"[qat] runtime weights written to {weights_dir}")


if __name__ == "__main__":
    main()
