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

"""Training-side configuration (``"train"``, ``"opt"`` and ``"sched"`` sections of a JSON config).

Defaults equal those of the original code base so that older config files that omit
a field behave identically. The released recipes are in ``configs/examples/*.json``.
"""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class OptimizerConfig:
    opt: str = "muon"                 # "muon" (Muon for >=2-D backbone weights + AdamW for the rest) | "adamw"
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    opt_eps: float = 1e-8             # AdamW epsilon (the AdamW side of Muon uses 1e-10)


@dataclass
class SchedulerConfig:
    sched: str = "cosine"             # linear warmup (optional) + cosine decay, stepped per optimizer step
    lr: float = 0.015                 # peak LR (Muon group); the AdamW group of Muon uses 0.45 * lr
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    warmup_lr: float = 1e-5           # LR at the start of the warmup


@dataclass
class TrainConfig:
    # --- run ---
    log_name: str = "ml_chest_default"    # run directory = <output_dir>/<log_name>
    output_dir: str = "experiments"
    seed: int = 1234
    device_index: int = 0

    # --- data ---
    data_version: Optional[str] = None  # key of configs/data.py:DATA_VERSIONS (required)
    data_root: Optional[str] = None   # dataset root; default: $ML_CHEST_DATA_ROOT or ./data
    data_registry: Optional[str] = None  # JSON file of extra data versions; default: $ML_CHEST_DATA_REGISTRY
    num_workers: int = 8
    model_input_freq_len: int = 1638  # DMRS sub-carriers of the full band (273 PRB x 6)
    normalize_input: bool = True      # per-sample unit-power input normalisation (target uses the same factor)

    # --- optimisation loop ---
    batch_size: int = 128
    accumulate_grad_batches: int = 1
    epochs: int = 25
    patience_epochs: int = 10         # early stopping on val_nmse_db_persample
    early_stop_min_delta: float = 1e-4
    clip_grad: float = 1.0
    log_interval: int = 50
    reload_dataloaders_every_n_epochs: int = 1
    use_ema: bool = True
    ema_decay: float = 0.999

    # --- loss: L = log_weight * mean_i log(NMSE_i + nmse_add) + omega * MSE ---
    loss_name: str = "mse"            # "lognmse" | "mse"
    loss_eps: float = 1e-8
    loss_omega: float = 0.2           # weight of the plain MSE term
    loss_nmse_add: float = 0.0        # floor inside the log (damps chasing tiny high-SNR NMSE)
    loss_log_weight: float = 1.0      # weight of the per-sample log-NMSE term

    # --- warm start: params NOT found in model.pretrain_path get their own LR group ---
    fresh_param_lr_mult: float = 1.0
    fresh_param_warmup_epochs: float = 0.0

    # --- variable-PRB training (random allocation width + position) ---
    # Every sample gets its own PRB width in [min_prb, max_prb] placed at a random
    # position; the rest of the grid is padded with `pad_mode` and excluded from loss
    # and input normalisation. Set both min/max to None to train on the full band.
    random_freq_crop_min_prb: Optional[int] = None
    random_freq_crop_max_prb: Optional[int] = None
    random_freq_crop_align: int = 6               # DMRS sub-carriers per PRB
    random_freq_crop_dist: str = "uniform"        # "uniform" | "log_uniform" (per-sample widths)
    random_freq_crop_full_prob: float = 0.0       # prob. of forcing a full-band sample/frame
    random_freq_crop_pad_mode: str = "replicate"  # "replicate" | "reflect" | "edge_pair" | "type_aware" (models/pad.py); "edge_pair_cdm" = alias of "type_aware"
    # Batch padding: pad each batch only to a per-batch grid instead of the full band.
    #   batchmax     : grid = batch-max width aligned to the model's freq stride
    #   deployh_re   : log-uniform deploy frame (multiples of the freq stride); widths fill it
    #   strat4       : cycle 4 buckets per step: PRB [1,32]/[33,64]/[65,128]/[129,273]
    #                  on grids 192/384/768/1664 SC (use with accumulate_grad_batches=4)
    #   strat4_exact : strat4, but a bucket-dependent fraction (random_freq_crop_strat4_exact_k)
    #                  of samples use the bucket's maximum width (band fills the grid)
    random_freq_crop_batch_pad: bool = False
    random_freq_crop_batch_pad_mode: str = "batchmax"
    # strat4_exact: per-bucket fraction of samples at the bucket's maximum width
    random_freq_crop_strat4_exact_k: Tuple[float, float, float, float] = (0.4, 0.3, 0.2, 0.1)
    # strat4_exact only (None / "uniform" = the plain 0, 1, 2, 3 bucket cycle with uniform widths):
    random_freq_crop_strat4_cycle: Optional[Tuple[int, ...]] = None  # bucket visiting order, e.g. (0, 3, 0, 1, 3, 0, 3, 2)
    random_freq_crop_strat4_b0_dist: str = "uniform"  # widths of bucket 0: "uniform" | "log_uniform"
    edge_ramp_tau: float = 8.0       # reliability mask: edge ramp width (sub-carriers)
    val_masked_crop: bool = False    # validate on the same (seeded) variable-PRB crops
