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

"""Plain CSV logs: <save_dir>/<name>/csv_logs/{train_log,val_log}.csv."""
import csv
import os
from typing import Any, Dict, Optional, Sequence, Union

import torch


class CSVLogger:
    """Minimal CSV logger for training steps and validation epochs (rank 0 only)."""
    def __init__(self, save_dir: str, name: str, version: str = "csv_logs") -> None:
        """Logs go to <save_dir>/<name>/csv_logs."""
        self.save_dir = os.path.join(save_dir, name, version)
        self.train_log_path = os.path.join(self.save_dir, "train_log.csv")
        self.val_log_path = os.path.join(self.save_dir, "val_log.csv")
        self.train_file = self.val_file = None
        self.train_writer = self.val_writer = None

    def __getstate__(self) -> Dict[str, Any]:  # file handles are not picklable (checkpoint hparams)
        """Drop the open file handles when pickled."""
        state = self.__dict__.copy()
        state.update(train_file=None, val_file=None, train_writer=None, val_writer=None)
        return state

    def setup(self, global_rank: int, num_lr_groups: int = 1) -> None:
        """Open train_log.csv / val_log.csv in the run directory."""
        if global_rank != 0:
            return
        os.makedirs(self.save_dir, exist_ok=True)
        self.train_file = open(self.train_log_path, "w", newline="")
        self.train_writer = csv.writer(self.train_file)
        self.train_writer.writerow(["epoch", "step", "train_loss"] + [f"lr_{i}" for i in range(num_lr_groups)])
        self.train_file.flush()
        self.val_file = open(self.val_log_path, "w", newline="")
        self.val_writer = csv.writer(self.val_file)
        self.val_writer.writerow(["epoch", "step", "val_loss", "val_nmse_db", "val_nmse_db_persample"])
        self.val_file.flush()

    def log_train_step(self, global_rank: int, epoch: int, step: int, loss: Optional[Union[torch.Tensor, float]],
                       lrs: Sequence[float]) -> None:
        """Append one training-step row."""
        if global_rank != 0 or not self.train_writer:
            return
        loss = loss.item() if isinstance(loss, torch.Tensor) else loss
        loss_str = f"{loss:.6f}" if loss is not None else "N/A"
        self.train_writer.writerow([epoch, step, loss_str] + [f"{lr:.6e}" for lr in lrs])
        self.train_file.flush()

    def log_val_epoch(self, global_rank: int, epoch: int, step: int, val_loss: Optional[float],
                      val_nmse_db: Optional[float], val_nmse_db_persample: Optional[float]) -> None:
        """Append one validation-epoch row."""
        if global_rank != 0 or not self.val_writer:
            return
        fmt = lambda v, p=4: f"{v:.{p}f}" if v is not None else "N/A"  # noqa: E731
        self.val_writer.writerow([epoch, step, fmt(val_loss, 6), fmt(val_nmse_db), fmt(val_nmse_db_persample)])
        self.val_file.flush()

    def teardown(self, global_rank: int) -> None:
        """Close the log files."""
        if global_rank != 0:
            return
        for f in (self.train_file, self.val_file):
            if f:
                f.close()
        self.train_file = self.val_file = None
