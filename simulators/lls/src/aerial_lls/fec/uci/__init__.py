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

"""Shared native UCI channel-coding primitives."""

from .polar import derive_polar_uci_parameters, encode_uci_polar
from .polar_decoder import (
    PreparedUciPolarDecoderState,
    decode_uci_polar,
    decode_uci_polar_batch,
    prepare_uci_polar_decoder,
)

__all__ = [
    "PreparedUciPolarDecoderState",
    "decode_uci_polar",
    "decode_uci_polar_batch",
    "derive_polar_uci_parameters",
    "encode_uci_polar",
    "prepare_uci_polar_decoder",
]
