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

"""LightningModule: variable-PRB sampling, loss, validation metrics and optimizer setup."""
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.utilities.types import OptimizerLRScheduler

from models.checkpoint import init_from_ckpt
from models.chest_net import ChestEstimator
from models.loss import create_loss
from models.pad import cdm_mask_from_flag, check_pad_config, pad_row
from utils.optimizer import create_optimizer
from utils.scheduler import create_scheduler

if TYPE_CHECKING:
    from dataset.transform import DMRSTransform

# strat4 / strat4_exact buckets: grid (DMRS sub-carriers) and PRB range per bucket
_STRAT_GRIDS = [192, 384, 768, 1664]
_STRAT_LO = [1, 33, 65, 129]
_STRAT_HI = [32, 64, 128, 273]
_STRAT_EXACT_FRAC = (0.4, 0.3, 0.2, 0.1)   # default random_freq_crop_strat4_exact_k
_DEPLOY_FRAME_MAX = 1664          # largest deploy grid (1638 rounded up to a multiple of 64)
_DEPLOYH_RE_EXACT_PROB = 0.3      # deployh_re: prob. that a sample fills its frame exactly


def reliability_ramp(pos: torch.Tensor, lo: float, hi: float, tau: float) -> torch.Tensor:
    """Edge-ramp reliability of the band [lo, hi]: inside the band, the fraction of the
    +-tau neighbourhood that lies in the band (1 in the interior, ~0.5 at the edges);
    -1 outside the band. This is the ``reliability_mask`` consumed by the model."""
    a = torch.clamp(pos - tau, min=lo)
    b = torch.clamp(pos + tau, max=hi)
    m = (b - a).clamp(min=0.0, max=2.0 * tau) / (2.0 * tau)
    return torch.where((pos >= lo) & (pos <= hi), m, torch.full_like(pos, -1.0))


class ChestLightningModule(pl.LightningModule):
    """Lightning module: variable-PRB cropping, loss, EMA-aware validation, optimizers."""
    def __init__(self, model_cfg: dict, train_cfg: dict, opt_cfg: dict, sched_cfg: dict,
                 logger: object, transform: Optional['DMRSTransform'] = None) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.save_hyperparameters(ignore=["transform", "logger"])   # keep checkpoints weights-only loadable
        self.internal_logger = logger
        self.train_cfg = SimpleNamespace(**train_cfg)
        self.opt_cfg = SimpleNamespace(**opt_cfg)
        self.sched_cfg = SimpleNamespace(**sched_cfg)
        self.transform = transform
        tc = self.train_cfg
        if tc.random_freq_crop_dist not in ("uniform", "log_uniform"):
            raise ValueError(f"random_freq_crop_dist must be 'uniform' or 'log_uniform', got {tc.random_freq_crop_dist!r}")
        if tc.random_freq_crop_batch_pad and tc.random_freq_crop_batch_pad_mode not in (
                "batchmax", "deployh_re", "strat4", "strat4_exact"):
            raise ValueError(f"unsupported random_freq_crop_batch_pad_mode {tc.random_freq_crop_batch_pad_mode!r}")
        tc.random_freq_crop_pad_mode = check_pad_config(tc.random_freq_crop_pad_mode, tc.random_freq_crop_align)
        self.criterion = create_loss(tc.loss_name, eps=tc.loss_eps, omega=tc.loss_omega,
                                     nmse_add=tc.loss_nmse_add, log_weight=tc.loss_log_weight)

        model_cfg = dict(model_cfg)
        pretrain_path = model_cfg.pop("pretrain_path", None)
        pretrain_reinit = model_cfg.pop("pretrain_reinit", None)
        pretrain_use_ema = bool(model_cfg.pop("pretrain_use_ema", False))
        self.model = ChestEstimator(**model_cfg)
        if pretrain_path:
            print(f"[warm start] warm start from {pretrain_path}")
            reinit = [s.strip() for s in str(pretrain_reinit).split(",") if s.strip()] if pretrain_reinit else None
            if reinit:
                print(f"[warm start] kept at init (not loaded): {reinit}")
            init_from_ckpt(self.model, pretrain_path, ignore_keys=reinit, use_ema=pretrain_use_ema)

        self._prb_freq_mask = None    # [B, F] 1 inside the allocated band (loss / normalisation mask)
        self._prb_width = None        # [B] allocation width (PRB)
        self._reliability_mask = None  # [B, 1, F] edge-ramp reliability, -1 outside the band
        self._strat_ctr = 0

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor, snr_db: Optional[torch.Tensor] = None, **kwargs: Any) -> torch.Tensor:
        """Forward pass (see the class docstring)."""
        if not self.training and getattr(self, "ema_model", None) is not None:
            return self.ema_model(x, snr_db=snr_db, **kwargs)
        return self.model(x, snr_db=snr_db, **kwargs)

    def _apply_prb_mask(self, pred: torch.Tensor) -> torch.Tensor:
        """Zero the prediction outside the allocated band (the target is already zero there)."""
        mask = self._prb_freq_mask
        if mask is None:
            return pred
        if pred.dim() == 4 and pred.shape[0] == mask.shape[0] and pred.shape[2] == mask.shape[1]:
            return pred * mask.to(pred.dtype).view(mask.shape[0], 1, mask.shape[1], 1)
        return pred

    # ------------------------------------------------------------------ variable-PRB sampling
    def _freq_align(self) -> int:
        """Grid alignment (DMRS sub-carriers) = the model's total frequency down-sampling."""
        return self.model.freq_alignment()

    def _sample_width(self, lo: int, hi: int) -> int:
        """Allocation width in [lo, hi] PRB (uniform or log-uniform per the config)."""
        u = float(torch.rand(()).item())
        if self.train_cfg.random_freq_crop_dist == "log_uniform":
            la, lb = math.log(max(lo, 1)), math.log(max(hi, lo))
            return int(round(math.exp(la + (lb - la) * u)))
        return int(torch.randint(lo, hi + 1, ()).item())

    def _persample_fixed_pad_crop(self, ls_input: torch.Tensor,
                                  batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Full-band grid: every sample gets its own PRB width at a random position;
        outside the band the input is replicate-padded and the target zeroed."""
        cfg = self.train_cfg
        dev = ls_input.device
        B, F_dmrs = ls_input.shape[0], ls_input.shape[1]
        align = int(cfg.random_freq_crop_align)
        n_prb_total = F_dmrs // align
        gt = batch["H_gt"]
        ratio = gt.shape[3] // F_dmrs
        prb_lo = max(1, int(cfg.random_freq_crop_min_prb or 1))
        prb_hi = min(n_prb_total, int(cfg.random_freq_crop_max_prb or n_prb_total))
        full_prob = float(cfg.random_freq_crop_full_prob or 0.0)
        tau = float(cfg.edge_ramp_tau)

        def sample_one() -> int:
            """Width of one sample (full band with probability full_prob)."""
            if full_prob > 0.0 and float(torch.rand((1,)).item()) < full_prob:
                return n_prb_total
            if cfg.random_freq_crop_dist == "log_uniform":
                u = float(torch.rand((1,)).item())
                la, lb = math.log(max(prb_lo, 1)), math.log(prb_hi)
                return int(round(math.exp(la + (lb - la) * u)))
            return int(torch.randint(prb_lo, prb_hi + 1, (1,)).item())

        pad_mode = cfg.random_freq_crop_pad_mode
        # the full-grid crop replicate-pads (also for "reflect"); only the edge-pair modes change the padding
        fixed_pad_mode = pad_mode if pad_mode in ("edge_pair", "type_aware") else "replicate"
        cdm_rows = cdm_mask_from_flag(batch.get("cdm_flag"), B).cpu() if pad_mode == "type_aware" else None
        ls_new = torch.empty_like(ls_input)
        gt_new = torch.zeros_like(gt)
        mask = torch.zeros(B, F_dmrs, device=dev, dtype=torch.float32)
        rel = torch.full((B, 1, F_dmrs), -1.0, device=dev, dtype=torch.float32)
        widths = torch.empty(B, device=dev, dtype=torch.float32)
        pos = torch.arange(F_dmrs, device=dev, dtype=torch.float32)
        for i in range(B):
            prb = max(prb_lo, min(prb_hi, sample_one()))
            Fc = prb * align
            max_start = n_prb_total - prb
            sp = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
            sd = sp * align; sf = sd * ratio; Fcf = Fc * ratio
            band = ls_input[i, sd:sd + Fc]
            pad_row(ls_new[i], band, sd, fixed_pad_mode, cdm_rows is not None and bool(cdm_rows[i]))
            gt_new[i, :, :, sf:sf + Fcf] = gt[i, :, :, sf:sf + Fcf]
            mask[i, sd:sd + Fc] = 1.0
            widths[i] = float(prb)
            rel[i, 0] = reliability_ramp(pos, float(sd), float(sd + Fc - 1), tau).to(rel.dtype)
        self._prb_freq_mask, self._prb_width, self._reliability_mask = mask, widths, rel
        batch = dict(batch, clean_input=ls_new, H_gt=gt_new)
        return ls_new, batch

    def _persample_batchpad_crop(self, ls_input: torch.Tensor,
                                 batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], int]:
        """Per-sample widths / positions on a per-batch grid Fb (see TrainConfig for the
        modes). Returns (ls_new [B, Fb, ...], batch, Fb)."""
        cfg = self.train_cfg
        dev = ls_input.device
        B, F_dmrs = ls_input.shape[0], ls_input.shape[1]
        align = int(cfg.random_freq_crop_align)
        n_prb_total = F_dmrs // align
        gt = batch["H_gt"]
        ratio = gt.shape[3] // F_dmrs
        prb_lo = max(1, int(cfg.random_freq_crop_min_prb or 1))
        prb_hi = min(n_prb_total, int(cfg.random_freq_crop_max_prb or n_prb_total))
        tau = float(cfg.edge_ramp_tau)
        pad_mode = cfg.random_freq_crop_pad_mode
        mode = cfg.random_freq_crop_batch_pad_mode
        full_prob = float(cfg.random_freq_crop_full_prob or 0.0)
        align_sc = self._freq_align()
        fb_override = None

        if mode in ("strat4", "strat4_exact"):
            exact = mode == "strat4_exact"
            # bucket visiting order: the plain 0, 1, 2, 3 cycle unless strat4_exact sets random_freq_crop_strat4_cycle
            cyc = [int(v) for v in ((getattr(cfg, "random_freq_crop_strat4_cycle", None) if exact else None)
                                    or (0, 1, 2, 3))]
            bad = [v for v in cyc if not 0 <= v < len(_STRAT_LO)]
            if bad:
                raise ValueError(f"random_freq_crop_strat4_cycle entries must be bucket indices 0..{len(_STRAT_LO) - 1}, "
                                 f"got {bad} in {tuple(cyc)}")
            b0_dist = getattr(cfg, "random_freq_crop_strat4_b0_dist", "uniform")
            if exact and b0_dist not in ("uniform", "log_uniform"):
                raise ValueError(f"random_freq_crop_strat4_b0_dist must be 'uniform' or 'log_uniform', got {b0_dist!r}")
            ci = self._strat_ctr % len(cyc)
            self._strat_ctr = ci + 1
            b = cyc[ci]
            lo_b = max(prb_lo, _STRAT_LO[b]); hi_b = min(prb_hi, _STRAT_HI[b])
            lo_b = min(lo_b, hi_b)
            b0_log = exact and b == 0 and b0_dist == "log_uniform"

            def w_rand() -> int:
                """Width in [lo_b, hi_b]: uniform (log-uniform in bucket 0 with strat4_b0_dist)."""
                if b0_log and hi_b > lo_b:
                    la, lb = math.log(lo_b), math.log(hi_b + 1)
                    return max(lo_b, min(hi_b, int(math.exp(la + (lb - la) * float(torch.rand(()).item())))))
                return int(torch.randint(lo_b, hi_b + 1, ()).item())

            if not exact:
                widths = [int(torch.randint(lo_b, hi_b + 1, ()).item()) for _ in range(B)]
            else:
                k = [float(v) for v in (getattr(cfg, "random_freq_crop_strat4_exact_k", None)
                                        or _STRAT_EXACT_FRAC)][b]
                widths = [(hi_b if float(torch.rand(()).item()) < k else w_rand()) for _ in range(B)]
            fb_override = int(min(_STRAT_GRIDS[b], F_dmrs if _STRAT_GRIDS[b] <= 1638 else _DEPLOY_FRAME_MAX))
        elif mode == "deployh_re":
            # Draw the deploy frame log-uniformly from the multiples of align_sc; every
            # width maps to this frame under align_sc rounding.
            h_cap = min(_DEPLOY_FRAME_MAX, int(math.ceil(prb_hi * align / align_sc) * align_sc))
            h_lo_frame = min(align_sc, h_cap)
            if full_prob > 0.0 and float(torch.rand(()).item()) < full_prob:
                h_padded = h_cap
            else:
                la, lb = math.log(h_lo_frame), math.log(h_cap)
                hf = math.exp(la + (lb - la) * float(torch.rand(()).item()))
                h_padded = max(h_lo_frame, min(h_cap, int(round(hf / align_sc)) * align_sc))
            w_hi = min(prb_hi, h_padded // align)
            w_lo = prb_lo if h_padded <= h_lo_frame else max(prb_lo, (h_padded - align_sc) // align + 1)
            w_lo = min(w_lo, w_hi)
            widths = [w_hi if float(torch.rand(()).item()) < _DEPLOYH_RE_EXACT_PROB
                      else int(torch.randint(w_lo, w_hi + 1, ()).item()) for _ in range(B)]
            fb_override = int(max(h_lo_frame, min(h_padded, _DEPLOY_FRAME_MAX)))
        elif mode == "batchmax":
            widths = [max(prb_lo, min(prb_hi, self._sample_width(prb_lo, prb_hi))) for _ in range(B)]
        else:
            raise ValueError(f"unknown random_freq_crop_batch_pad_mode {mode!r}")

        if fb_override is not None:
            Fb = fb_override   # may exceed F_dmrs (1664 frame); the extra rows are padding
        else:
            p_batch = max(widths)
            Fb = int(math.ceil(p_batch * align / align_sc) * align_sc)
            Fb = min(max(Fb, p_batch * align), F_dmrs)
        n_prb_grid = Fb // align

        ls_new = torch.empty(B, Fb, *ls_input.shape[2:], device=dev, dtype=ls_input.dtype)
        gt_shape = list(gt.shape); gt_shape[3] = Fb * ratio
        gt_new = torch.zeros(gt_shape, device=dev, dtype=gt.dtype)
        mask = torch.zeros(B, Fb, device=dev, dtype=torch.float32)
        rel = torch.full((B, 1, Fb), -1.0, device=dev, dtype=torch.float32)
        widths_t = torch.empty(B, device=dev, dtype=torch.float32)
        pos = torch.arange(Fb, device=dev, dtype=torch.float32)
        cdm_rows = cdm_mask_from_flag(batch.get("cdm_flag"), B).cpu() if pad_mode == "type_aware" else None
        for i in range(B):
            prb = widths[i]; Fc = prb * align; Fcf = Fc * ratio
            mso = n_prb_total - prb   # source position in the original band
            sdo = (int(torch.randint(0, mso + 1, ()).item()) if mso > 0 else 0) * align
            band = ls_input[i, sdo:sdo + Fc]; sfo = sdo * ratio
            msn = n_prb_grid - prb    # target position in the Fb grid
            sdn = (int(torch.randint(0, msn + 1, ()).item()) if msn > 0 else 0) * align
            sfn = sdn * ratio
            pad_row(ls_new[i], band, sdn, pad_mode, cdm_rows is not None and bool(cdm_rows[i]))
            gt_new[i, :, :, sfn:sfn + Fcf] = gt[i, :, :, sfo:sfo + Fcf]
            mask[i, sdn:sdn + Fc] = 1.0; widths_t[i] = float(prb)
            rel[i, 0] = reliability_ramp(pos, float(sdn), float(sdn + Fc - 1), tau).to(rel.dtype)
        self._prb_freq_mask, self._prb_width, self._reliability_mask = mask, widths_t, rel
        batch = dict(batch, clean_input=ls_new, H_gt=gt_new)
        return ls_new, batch, Fb

    def _crop(self, ls_input: torch.Tensor,
              batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[int]]:
        """Variable-PRB crop of a training / validation batch (mode from the config)."""
        if self.train_cfg.random_freq_crop_batch_pad:
            return self._persample_batchpad_crop(ls_input, batch)
        ls_input, batch = self._persample_fixed_pad_crop(ls_input, batch)
        return ls_input, batch, None

    # ------------------------------------------------------------------ batch preparation
    def _common_step(self, batch: Dict[str, torch.Tensor],
                     batch_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Crop (variable PRB), transform and normalise one batch.

        Returns (x [B', 2R, F, T], y [B', 2R, F, T], snr [B], B) where the target y is the
        DMRS-comb half of the full-grid channel (even or odd sub-carriers per sample).
        """
        cfg = self.train_cfg
        self._prb_freq_mask = self._prb_width = self._reliability_mask = None
        ls_input = batch["clean_input"]
        batch_size = ls_input.shape[0]
        crop_on = cfg.random_freq_crop_min_prb is not None or cfg.random_freq_crop_max_prb is not None
        crop_target_F = None
        if crop_on and not self.training and cfg.val_masked_crop:
            # validation sees the same kind of crops as training, seeded per batch
            # (own bucket index for strat4 modes: batch_idx, so the training cycle is not advanced
            # and every validation epoch scores the same widths)
            rng_state, strat_ctr = torch.get_rng_state(), self._strat_ctr
            torch.manual_seed(12345 + int(batch_idx))
            self._strat_ctr = int(batch_idx)
            try:
                ls_input, batch, crop_target_F = self._crop(ls_input, batch)
            finally:
                torch.set_rng_state(rng_state)
                self._strat_ctr = strat_ctr
        elif crop_on and self.training:
            ls_input, batch, crop_target_F = self._crop(ls_input, batch)

        # With a band mask the input is normalised over the band only (below), so the
        # transform's own normalisation is deferred.
        defer_normalize = self._prb_freq_mask is not None
        tf = self.transform
        orig_len, orig_norm = tf.target_freq_len, tf.normalize_input
        if crop_target_F is not None:
            tf.target_freq_len = crop_target_F
        if defer_normalize:
            tf.normalize_input = False
        try:
            noisy_x, norm_val = tf.transform_batch(ls_input)
            noisy_x = noisy_x.to(self.device)
            clean_y = tf.target_transform(batch["H_gt"], None if defer_normalize else norm_val)
        finally:
            tf.target_freq_len, tf.normalize_input = orig_len, orig_norm

        # pick the DMRS comb (even/odd sub-carriers) of every sample from the full grid
        parity = batch.get("pilot_sc_parity")
        if parity is None or torch.all(parity == 0):
            clean_y = clean_y[:, :, ::2, :]
        elif torch.all(parity == 1):
            clean_y = clean_y[:, :, 1::2, :]
        else:
            parity = parity.to(clean_y.device)
            B, C, F_full, T = clean_y.shape
            idx = torch.arange(F_full // 2, device=clean_y.device) * 2
            idx = (idx.unsqueeze(0) + parity.view(-1, 1)).view(B, 1, F_full // 2, 1).expand(B, C, F_full // 2, T)
            clean_y = torch.gather(clean_y, 2, idx)
        clean_y = clean_y.to(self.device)
        snr = batch["snr"].to(self.device)

        if defer_normalize and orig_norm:
            # unit power over the allocated band only (padding excluded)
            fmask = self._prb_freq_mask
            if fmask.shape[-1] == noisy_x.shape[2]:
                mv = fmask.to(torch.float32).view(fmask.shape[0], 1, fmask.shape[1], 1)
                num = (noisy_x.float() ** 2 * mv).sum(dim=(1, 2, 3), keepdim=True)
                cnt = mv.expand_as(noisy_x).sum(dim=(1, 2, 3), keepdim=True).clamp(min=1.0)
                power = num / cnt
            else:
                power = (noisy_x.float() ** 2).mean(dim=(1, 2, 3), keepdim=True)
            norm = torch.sqrt(2.0 * power).clamp(min=1e-12)
            noisy_x = (noisy_x.float() / norm).to(noisy_x.dtype)
            clean_y = (clean_y.float() / norm).to(clean_y.dtype)
        return noisy_x, clean_y, snr, batch_size

    # ------------------------------------------------------------------ training
    def on_fit_start(self) -> None:
        """Open the CSV logs."""
        n_groups = len(self.trainer.optimizers[0].param_groups) if self.trainer.optimizers else 1
        self.internal_logger.setup(self.global_rank, num_lr_groups=n_groups)

    def on_fit_end(self) -> None:
        """Close the CSV logs."""
        self.internal_logger.teardown(self.global_rank)

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Optional[torch.Tensor]:
        """One optimisation step: crop, forward, loss."""
        noisy_x, clean_y, snr, batch_size = self._common_step(batch, batch_idx)
        pred = self.model(noisy_x, snr_db=snr, reliability_mask=self._reliability_mask,
                          allocation_mask=self._prb_freq_mask)
        pred = self._apply_prb_mask(pred)
        loss = self.criterion(pred, clean_y)
        # Skip a batch whose loss is non-finite (rare fp16 overflow): returning None makes
        # Lightning skip backward + step, so the optimizer state stays finite.
        if not torch.isfinite(loss):
            self._nonfinite_loss_skips = getattr(self, "_nonfinite_loss_skips", 0) + 1
            n = self._nonfinite_loss_skips
            if n <= 10 or n % 50 == 0:
                print(f"[loss-guard] skipped non-finite loss batch (count={n}) "
                      f"@epoch={self.current_epoch} step={self.global_step}", flush=True)
            return None
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        return loss

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Gradient guard: skip steps with non-finite gradients."""
        # Zero all gradients of a step that contains a non-finite gradient, so the
        # (Muon) momentum buffers never absorb a NaN.
        bad = any(p.grad is not None and not torch.isfinite(p.grad).all()
                  for g in optimizer.param_groups for p in g["params"])
        if bad:
            self._nonfinite_grad_skips = getattr(self, "_nonfinite_grad_skips", 0) + 1
            for g in optimizer.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        p.grad.zero_()
            n = self._nonfinite_grad_skips
            if n <= 10 or n % 50 == 0:
                print(f"[grad-guard] skipped non-finite grad step (count={n}) "
                      f"@epoch={self.current_epoch} step={self.global_step}", flush=True)

    def on_train_batch_end(self, outputs: Any, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        """Log the training loss and learning rates."""
        lrs = [g["lr"] for g in self.trainer.optimizers[0].param_groups] if self.trainer.optimizers else [0.0]
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        self.internal_logger.log_train_step(self.global_rank, self.current_epoch, self.global_step, loss, lrs)

    # ------------------------------------------------------------------ validation
    def on_validation_epoch_start(self) -> None:
        """Reset the validation accumulators."""
        self.accum_nmse = 0.0
        self.accum_nmse_db = 0.0
        self.total_samples = 0

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        """Accumulate the NMSE of one validation batch."""
        noisy_x, clean_y, snr, batch_size = self._common_step(batch, batch_idx)
        am = self._prb_freq_mask
        if self.model.single_symbol and noisy_x.shape[-1] > 1:
            # single-symbol model: run every DMRS symbol separately, score the full sample
            B0, C, Fd, T = noisy_x.shape
            x_s = noisy_x.permute(0, 3, 1, 2).contiguous().reshape(B0 * T, C, Fd, 1)
            snr_s = snr.repeat_interleave(T, dim=0)
            am_s = am.repeat_interleave(T, dim=0) if am is not None else None
            pred_s = self(x_s, snr_db=snr_s, allocation_mask=am_s)
            pred = pred_s.reshape(B0, T, pred_s.shape[1], pred_s.shape[2]).permute(0, 2, 3, 1).contiguous()
        else:
            pred = self(noisy_x, snr_db=snr, allocation_mask=am)
        pred = self._apply_prb_mask(pred)
        loss = self.criterion(pred, clean_y)
        err = pred - clean_y
        nmse = torch.mean(err ** 2, dim=(1, 2, 3)) / (torch.mean(clean_y ** 2, dim=(1, 2, 3)) + 1e-12)
        self.accum_nmse += torch.sum(nmse).item()
        self.accum_nmse_db += torch.sum(10.0 * torch.log10(nmse + 1e-10)).item()
        self.total_samples += batch_size
        self.log("val_loss", loss.detach(), on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)

    def on_validation_epoch_end(self) -> None:
        """Log the epoch's validation NMSE (aggregate and per sample)."""
        val_loss = self.trainer.callback_metrics.get("val_loss")
        if self.total_samples > 0:
            val_nmse_db = 10 * np.log10(self.accum_nmse / self.total_samples)          # NMSE of the mean
            val_nmse_db_persample = self.accum_nmse_db / self.total_samples           # mean of per-sample dB
        else:
            val_nmse_db = val_nmse_db_persample = -100.0
        self.log("val_nmse_db", val_nmse_db, prog_bar=True)
        self.log("val_nmse_db_persample", val_nmse_db_persample, prog_bar=True)
        self.internal_logger.log_val_epoch(
            self.global_rank, self.current_epoch, self.global_step,
            val_loss.item() if val_loss is not None else None, val_nmse_db, val_nmse_db_persample)

    # ------------------------------------------------------------------ checkpoints / optim
    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Write the network weights (and EMA weights) in the checkpoint format of models/checkpoint.py."""
        # store the network weights without the "model." prefix; the EMA weights are saved
        # separately as "state_dict_ema" (EMACallback), so their "ema_model.*" copy is dropped
        checkpoint["state_dict"] = {(k[len("model."):] if k.startswith("model.") else k): v
                                    for k, v in checkpoint["state_dict"].items()
                                    if not k.startswith("ema_model.")}

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Map checkpoint keys back to the Lightning module names."""
        # inverse of on_save_checkpoint; "ema_model.*" keys (older checkpoints) are not network weights
        checkpoint["state_dict"] = {(k if k.startswith("model.") else f"model.{k}"): v
                                    for k, v in checkpoint["state_dict"].items()
                                    if not k.startswith("ema_model.")}

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Optimizer and LR schedule from the opt / sched configs."""
        oc = self.opt_cfg
        oc.lr = self.sched_cfg.lr
        oc.warmup_epochs = self.sched_cfg.warmup_epochs
        oc.fresh_param_lr_mult = float(self.train_cfg.fresh_param_lr_mult or 1.0)
        oc.fresh_param_warmup_epochs = float(self.train_cfg.fresh_param_warmup_epochs or self.sched_cfg.warmup_epochs)
        optimizer = create_optimizer(oc, self.model)
        total_steps = self.trainer.estimated_stepping_batches
        scheduler = create_scheduler(self.sched_cfg, optimizer, total_steps, epochs=self.train_cfg.epochs)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
