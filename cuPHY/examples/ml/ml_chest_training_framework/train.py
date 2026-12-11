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

"""Train the ML ChEst PUSCH DMRS channel estimator.

    python train.py --config configs/examples/strat4_exact.json [--log_name NAME] [...]
    python train.py --config cfg.json --train.epochs 10 --sched.lr 5e-4 \
        --train.random_freq_crop_strat4_exact_k 0.6,0.4,0.2,0.2 --model.pretrain_path ckpt.ckpt

The JSON config has the sections "train", "model", "opt" and "sched" (see configs/).
Every field of every section can be overridden as --<section>.<field> VALUE
(TrainConfig -> train, ModelConfig -> model, OptimizerConfig -> opt, SchedulerConfig -> sched;
`python train.py --help` lists them with types and defaults). Precedence:
dataclass default < JSON < short options (--epochs, --lr, ...) < --<section>.<field>.
Values are parsed by field type: bools true/false, Optional fields accept none, lists/tuples
accept JSON ([0.6,0.4]) or comma-separated (0.6,0.4).
"""
import argparse
import gc
import os
from dataclasses import asdict
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint

from configs import (ModelConfig, OptimizerConfig, SchedulerConfig, TrainConfig, add_section_args,
                     apply_section_args, get_data_registration, load_config_file, save_all_configs,
                     update_dataclass_from_args, update_dataclass_from_dict)
from dataset import DMRSTransform, MLWirelessDataModule
from models.layers import set_fp16_islands
from models.lightning_module import ChestLightningModule
from utils.ema import EMACallback
from utils.logger import CSVLogger
from utils.precision import enable_full_fp16_accumulation


def parse_args() -> argparse.Namespace:
    """Command-line arguments: config file, short options and --section.field overrides."""
    p = argparse.ArgumentParser(description="ML ChEst training")
    p.add_argument("--config", type=str, required=True, help="JSON config file")
    g = p.add_argument_group("overrides")
    for name, typ in [("log_name", str), ("output_dir", str), ("seed", int), ("device_index", int),
                      ("data_version", str), ("data_root", str), ("data_registry", str), ("num_workers", int),
                      ("batch_size", int), ("accumulate_grad_batches", int), ("epochs", int),
                      ("random_freq_crop_batch_pad_mode", str), ("pretrain_path", str),
                      ("lr", float), ("warmup_epochs", int)]:
        g.add_argument(f"--{name}", type=typ, default=None)
    g.add_argument("--limit_train_batches", type=int, default=None, help="batches per training epoch (debug)")
    g.add_argument("--limit_val_batches", type=int, default=None, help="batches per validation (debug)")
    for section, cls in SECTIONS:
        add_section_args(p, section, cls)
    return p.parse_args()


SECTIONS = (("train", TrainConfig), ("model", ModelConfig), ("opt", OptimizerConfig), ("sched", SchedulerConfig))


class EpochMemCleanup(Callback):
    """Free Python garbage and the CUDA cache after every epoch (variable grid sizes)."""

    def on_train_epoch_end(self, *args: Any, **kwargs: Any) -> None:
        """Free Python garbage and the CUDA cache."""
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    """Resolve the config, build data / model / trainer and train."""
    args = parse_args()
    # Deploy-faithful numerics: FP16 GEMMs accumulate in FP16, and the eval-mode
    # attention/normalisation islands run in FP16 (validation matches inference).
    enable_full_fp16_accumulation()
    set_fp16_islands(True)

    train_cfg, model_cfg, opt_cfg, sched_cfg = TrainConfig(), ModelConfig(), OptimizerConfig(), SchedulerConfig()
    cfg = load_config_file(args.config)
    for section, dc in (("train", train_cfg), ("model", model_cfg), ("opt", opt_cfg), ("sched", sched_cfg)):
        update_dataclass_from_dict(dc, cfg.get(section, {}), section)
    for dc in (train_cfg, model_cfg, opt_cfg, sched_cfg):
        update_dataclass_from_args(dc, args)
    for (section, _), dc in zip(SECTIONS, (train_cfg, model_cfg, opt_cfg, sched_cfg)):
        for name, value in apply_section_args(dc, args, section).items():
            print(f"[config] override {section}.{name} = {value!r}")

    output_dir = os.path.join(train_cfg.output_dir, train_cfg.log_name)
    os.makedirs(output_dir, exist_ok=True)
    save_all_configs(output_dir, train=train_cfg, model=model_cfg, opt=opt_cfg, sched=sched_cfg)
    pl.seed_everything(train_cfg.seed)

    data_reg = get_data_registration(train_cfg.data_version, train_cfg.data_root, train_cfg.data_registry)
    _tr = data_reg["train"] if isinstance(data_reg["train"], list) else [data_reg["train"]]
    print(f"[data] version={train_cfg.data_version} train={[(e['path'], e['mode']) for e in _tr]}")
    dm = MLWirelessDataModule(data_reg, batch_size=train_cfg.batch_size, num_workers=train_cfg.num_workers)
    transform = DMRSTransform(normalize_input=train_cfg.normalize_input,
                              target_freq_len=train_cfg.model_input_freq_len)
    system = ChestLightningModule(model_cfg=asdict(model_cfg), train_cfg=asdict(train_cfg),
                                 opt_cfg=asdict(opt_cfg), sched_cfg=asdict(sched_cfg),
                                 transform=transform,
                                 logger=CSVLogger(save_dir=train_cfg.output_dir, name=train_cfg.log_name))

    ckpt_dir = os.path.join(output_dir, "checkpoints")
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        EpochMemCleanup(),
        # best.ckpt tracks the full-band style aggregate metric; last.ckpt is written with it
        ModelCheckpoint(dirpath=ckpt_dir, filename="best", monitor="val_nmse_db", mode="min",
                        save_top_k=1, save_last=True),
        # latest_epoch.ckpt is rewritten at the end of EVERY epoch (for variable-PRB runs the
        # aggregate val metric can peak early while the model keeps improving)
        ModelCheckpoint(dirpath=ckpt_dir, filename="latest_epoch", monitor=None, save_top_k=1,
                        save_on_train_epoch_end=True),
        # early stopping on the mean-of-dB metric (the aggregate can peak at epoch 0)
        EarlyStopping(monitor="val_nmse_db_persample", patience=train_cfg.patience_epochs, mode="min",
                      min_delta=train_cfg.early_stop_min_delta),
    ]
    if train_cfg.use_ema:
        callbacks.append(EMACallback(decay=train_cfg.ema_decay))

    trainer_kwargs = {k: getattr(args, k) for k in ("limit_train_batches", "limit_val_batches")
                      if getattr(args, k) is not None}
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=[train_cfg.device_index],
        max_epochs=train_cfg.epochs,
        gradient_clip_val=train_cfg.clip_grad,
        accumulate_grad_batches=int(train_cfg.accumulate_grad_batches),
        log_every_n_steps=train_cfg.log_interval,
        default_root_dir=output_dir,
        callbacks=callbacks,
        precision=16,
        # the input grid size changes from batch to batch with batch padding:
        # cudnn autotuning would re-run for every new shape
        benchmark=not train_cfg.random_freq_crop_batch_pad,
        deterministic=False,
        reload_dataloaders_every_n_epochs=int(train_cfg.reload_dataloaders_every_n_epochs),
        **trainer_kwargs,
    )
    trainer.fit(system, datamodule=dm)


if __name__ == "__main__":
    main()
