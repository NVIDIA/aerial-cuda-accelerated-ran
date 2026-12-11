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

"""GPU-native TC7201 channel and noise primitives."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from .awgn import (
    apply_awgn_standard,
    AwgnReceiveResult,
    add_awgn,
    add_awgn_torch,
    add_awgn_interference,
    apply_flat_channel,
    apply_time_impairments,
    bfp_roundtrip,
    complex_fp16nv,
    derive_channel_matrix,
    draw_awgn_standard,
    flat_frequency_response_for_slot,
    fixed_point_roundtrip,
    reshape_fortran,
)
from .tdl import (
    apply_tdl_channel,
    apply_tdl_channel_continuous,
    apply_tdl_channels_batched,
    apply_tdl_channels_batched_continuous,
    derive_tdl_frame,
    derive_tdl_matrix,
    tdl_frame_start_batch,
    tdl_frequency_response_for_slot,
)
from .cdl import (
    CdlRealization,
    apply_cdl_channel,
    apply_cdl_channel_per_symbol,
    derive_cdl_realization,
)
from .uma import (
    UmaArray,
    UmaConfig,
    UmaCir,
    UmaRealization,
    sample_uma,
    uma_cir,
    uma_frequency_response,
)
# isort: on

__all__ = [
    "AwgnReceiveResult",
    "add_awgn",
    "add_awgn_torch",
    "add_awgn_interference",
    "apply_flat_channel",
    "apply_awgn_standard",
    "apply_time_impairments",
    "bfp_roundtrip",
    "complex_fp16nv",
    "derive_channel_matrix",
    "draw_awgn_standard",
    "flat_frequency_response_for_slot",
    "fixed_point_roundtrip",
    "reshape_fortran",
    "apply_tdl_channel",
    "apply_tdl_channel_continuous",
    "apply_tdl_channels_batched",
    "apply_tdl_channels_batched_continuous",
    "derive_tdl_frame",
    "derive_tdl_matrix",
    "tdl_frame_start_batch",
    "tdl_frequency_response_for_slot",
    "CdlRealization",
    "apply_cdl_channel",
    "apply_cdl_channel_per_symbol",
    "derive_cdl_realization",
    "UmaArray",
    "UmaConfig",
    "UmaCir",
    "UmaRealization",
    "sample_uma",
    "uma_cir",
    "uma_frequency_response",
]
