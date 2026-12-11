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

"""Model configuration (``"model"`` section of a JSON config).

Fields map 1:1 to ``models.chest_net.ChestEstimator`` arguments, plus the warm-start
options ``pretrain_*``. Defaults reproduce the released architecture (~0.91 M params).

Ordering of the per-stage lists (kept from the original configuration format):
  * level order, shallow -> deep: enc_* patterns, stage_downsample_factors,
    dec_channel_pattern, dec_num_heads_pattern, dec_feat_skip_mode
  * decoder execution order, deep -> shallow: dec_block_type_pattern,
    dec_head_dim_pattern, dec_window_h_pattern, dec_ffn_pattern
"""
from dataclasses import dataclass, field
from typing import Any, List, Optional


def _l(*v: Any) -> Any:
    return field(default_factory=lambda: list(v))


@dataclass
class ModelConfig:
    # --- input: num_signals Rx antennas x (real, imag) channels ---
    num_signals: int = 4
    embed_in_channels: int = 2
    embed_freq_factor: int = 2              # de-spreading embedding: even/odd split (F -> F/2)
    single_symbol: bool = True              # one DMRS symbol per forward (validation splits T)

    # --- U-Net (3 levels) ---
    enc_channel_pattern: List[int] = _l(32, 64, 128)
    dec_channel_pattern: List[int] = _l(32, 64, 128)
    stage_downsample_factors: List[int] = _l(4, 4, 2)      # frequency down-sampling per level
    enc_block_type_pattern: List[str] = _l("swin", "conv_geglu", "swin")
    dec_block_type_pattern: List[str] = _l("swin", "conv_geglu", "swin")
    conv_geglu_kernel: int = 25                             # block-dense freq taps of conv-GeGLU stages
    bottleneck_conv_geglu_kernel: int = 19                  # the bottleneck is a conv-GeGLU block

    # --- Swin stages ---
    enc_num_heads_pattern: List[int] = _l(2, 2, 6)
    dec_num_heads_pattern: List[int] = _l(2, 2, 6)
    enc_head_dim_pattern: List[int] = _l(16, 16, 16)
    dec_head_dim_pattern: List[int] = _l(16, 16, 16)
    enc_window_h_pattern: List[int] = _l(16, 16, 16)        # attention window (sub-carriers / token rows)
    dec_window_h_pattern: List[int] = _l(32, 32, 16)
    enc_ffn_pattern: List[str] = _l("mlp", "mlp", "mlp")    # "mlp" | "geglu"
    dec_ffn_pattern: List[str] = _l("mlp", "mlp", "geglu")
    mlp_expansion: float = 2
    pad_mode: str = "replicate"                             # window padding at band edges
    # Attention ignores keys outside the allocated band (mask from the allocation /
    # reliability mask); the decoder/encoder stages still see the padded values.
    use_allocation_attention_mask: bool = True

    # --- decoder skip fusion per level (see models/blocks.py:SKIP_FUSIONS) ---
    dec_feat_skip_mode: List[str] = _l("concat_s2d4_bd16_k15_pwgate_bd32exp_coarse",
                                       "concat_s2d4_bd16_rk33_geglu_coarse",
                                       "concat_geglu_blockdense16_c3_k33_1tap")

    # Reproduce the original random-number consumption at construction (bit-identical
    # random init); no effect on parameters or forward.
    legacy_rng_compat: bool = True

    # --- warm start ---
    pretrain_path: Optional[str] = None      # Lightning checkpoint or state_dict to initialise from
    pretrain_use_ema: bool = False           # use the EMA weights stored in the checkpoint
    pretrain_reinit: Optional[str] = None    # comma-separated name substrings to keep at init
