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

"""Shared exact and typed LDPC codecs for PDSCH and PUSCH.

The semantic lowercase API is the prepared tensor path.  MATLAB-compatible
entry points retain their historical names inside the same owning package so
exact and fast execution select policy, not a physical-channel implementation.
"""

from .decoder import (
    LDPC_decode,
    LDPC_decode_torch,
    LdpcDecoderOptions,
    PreparedLdpcState,
    prepare_ldpc_decoder_options,
    prepare_ldpc_state,
)
from .desegmentation import block_desegment, block_desegment_torch
from .encoder import LDPC_encode, LDPC_encode_torch, PreparedLdpcEncodeState
from .rate_matching import (
    PreparedRateMatchState,
    prepare_rate_match_state,
    rate_match_prepared_torch,
    rate_match_torch,
)
from .rate_recovery import (
    PreparedDerateMatchState,
    derate_match_prepared_torch,
    derate_match_torch,
    prepare_derate_match_state,
)
from .segmentation import code_block_segment, code_block_segment_torch
from .tables import TannerPar, load_Tanner
from .typed import (
    LdpcDecoderState,
    decode_ldpc,
    derate_match,
    encode_ldpc,
    ldpc_parity_nodes,
    prepare_ldpc_decoder,
    rate_match,
    segment_code_blocks,
)

__all__ = [
    "LDPC_decode",
    "LDPC_decode_torch",
    "LDPC_encode",
    "LDPC_encode_torch",
    "LdpcDecoderOptions",
    "LdpcDecoderState",
    "PreparedDerateMatchState",
    "PreparedLdpcEncodeState",
    "PreparedLdpcState",
    "PreparedRateMatchState",
    "TannerPar",
    "block_desegment",
    "block_desegment_torch",
    "code_block_segment",
    "code_block_segment_torch",
    "decode_ldpc",
    "derate_match",
    "derate_match_prepared_torch",
    "derate_match_torch",
    "encode_ldpc",
    "ldpc_parity_nodes",
    "load_Tanner",
    "prepare_derate_match_state",
    "prepare_ldpc_decoder",
    "prepare_ldpc_decoder_options",
    "prepare_ldpc_state",
    "prepare_rate_match_state",
    "rate_match",
    "rate_match_prepared_torch",
    "rate_match_torch",
    "segment_code_blocks",
]
