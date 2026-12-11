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

"""Transient legacy PUSCH decode and compact-projection values; HARQ stays separate."""

from __future__ import annotations

from dataclasses import dataclass

from ._pusch_receiver_products import _PuschArray


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschUciAllocation:
    harq_payload_bits: int
    data_present: int | bool
    multi_csi2_enabled: bool
    csi2_present: bool
    harq_encoded_bits: int
    harq_reserved_bits: int
    csi1_encoded_bits: int
    ulsch_encoded_bits: int
    csi2_encoded_bits: int
    csi2_payload_bits: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschUlschDecodeResult:
    derate_blocks: _PuschArray
    derate_indices: _PuschArray
    derate_index_sizes: _PuschArray
    decoded_blocks: _PuschArray
    transport_crc_bits: _PuschArray
    transport_bits: _PuschArray
    transport_error: _PuschArray | int
    block_errors: _PuschArray | int
    iteration_limits: _PuschArray
    bad_iteration_counts: _PuschArray


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschUciDecodeResult:
    harq_bits: _PuschArray
    csi1_bits: _PuschArray
    csi2_bits: _PuschArray
    harq_dtx: int
    csi1_dtx: int
    csi2_dtx: int
    harq_crc_flag: int
    csi1_crc_flag: int
    csi2_crc_flag: int
    harq_detection_status: int
    csi1_detection_status: int
    csi2_detection_status: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _PuschCompactTracking:
    cfo_hz: _PuschArray
    timing_microseconds: _PuschArray
    fo_compensation: _PuschArray | complex
