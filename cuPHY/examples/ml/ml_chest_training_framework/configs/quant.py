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

"""Configuration of the quantisation stage (``"quant"`` section of a JSON config, see docs/QAT.md)."""
from dataclasses import dataclass
from typing import Optional

# The mixed split of the released model: operators that stay in fp16 (the others run in FP8).
MIXED_SPLIT = (
    "enc_stages.0.swin.block.window_attention.to_qkv,enc_stages.0.swin.block.window_attention.to_out,"
    "enc_stages.0.swin.block.feed_forward.net.0,enc_stages.0.swin.block.feed_forward.net.2,"
    "dec_stages.2.up.cg_reduce,dec_stages.2.up.cg_pw,dec_stages.2.up.cg_expand,"
    "dec_stages.2.swin.block.feed_forward.value_proj,dec_stages.2.swin.block.feed_forward.gate_proj,"
    "dec_stages.2.up.linear,dec_stages.1.up.cg_reduce,dec_stages.1.up.cg_geglu_pw,dec_stages.1.up.cg_expand,"
    "dec_stages.2.swin.block.feed_forward.fc2"
)


@dataclass
class QuantConfig:
    """Settings of the calibration and of the quantisation-aware fine-tuning."""

    fp16_ops: str = MIXED_SPLIT                       # comma-separated operators that stay unquantised
    boundary_modes: str = "S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop"
    p2_fold: bool = True                              # recorded in the bundle (fused epilogue of the last producer)
    calibration_batches: int = 64                     # validation batches (each cropped like a validation batch)
    calibration_seed: int = 0
    calibration_pad_mode: Optional[str] = None        # band-edge padding of the calibration crops; null = train.random_freq_crop_pad_mode
    clamp_fit_steps: int = 600
    limit_smooth_bounds: bool = True                  # pull smooth clamp bounds beyond the +-64 guard inside it
    learn_bounds: bool = True                         # train the clamp bounds in their own group without weight decay
    bounds_lr_mult: float = 1.0
    bundle_dir: Optional[str] = None                  # default: <output_dir>/<log_name>/bundle
    export: bool = True                               # write the runtime weight set after the fine-tuning
    hc_hi_clip: Optional[float] = 4.25                # clip of the calibrated hc_hi bound in the export (None: no clip)
