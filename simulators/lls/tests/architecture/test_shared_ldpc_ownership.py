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

"""Focused gates for the shared PDSCH/PUSCH LDPC migration."""

from __future__ import annotations

import importlib
import math

import numpy as np

from aerial_lls.common.pxsch.coding import derive_coding_main
from aerial_lls.common.pxsch.descrambling import descramble_bits
from aerial_lls.common.pxsch.mapping import layer_mapping_nr
from aerial_lls.common.pxsch.modulation import modulate_bits
from aerial_lls.common.pxsch.scrambling import scramble_bits
from aerial_lls.fec.ldpc.decoder import LDPC_decode
from aerial_lls.fec.ldpc.encoder import LDPC_encode
from aerial_lls.fec.ldpc.rate_matching import rate_match
from aerial_lls.fec.ldpc.segmentation import code_block_segment


def test_pdsch_pipeline_uses_shared_ldpc_and_pxsch_objects() -> None:
    waveform = importlib.import_module("aerial_lls.pdsch.waveform")
    detector = importlib.import_module("aerial_lls.pdsch.detector")

    assert waveform.LDPC_encode is LDPC_encode
    assert waveform.code_block_segment is code_block_segment
    assert waveform.rate_match is rate_match
    assert waveform.derive_coding_main is derive_coding_main
    assert waveform.layer_mapping_nr is layer_mapping_nr
    assert waveform.modulate_bits is modulate_bits
    assert waveform.scramble_bits is scramble_bits
    assert detector.LDPC_decode is LDPC_decode
    assert detector.derive_coding_main is derive_coding_main
    assert detector.descramble_bits is descramble_bits


def test_pusch_style_pdsch_composition_uses_shared_ldpc_objects() -> None:
    composition = importlib.import_module("aerial_lls.sim.slots.pdsch_pusch_receiver")

    assert composition.LDPC_decode is LDPC_decode
    assert composition.derive_coding_main is derive_coding_main
    assert composition.descramble_bits is descramble_bits


def test_exact_shared_bit_processing_preserves_host_adapters() -> None:
    bits = [0, 1, 1, 0]
    sequence, scrambled = scramble_bits(bits, 17, 23)
    recovered_sequence, recovered = scramble_bits(scrambled, 17, 23)
    llrs = 1.0 - 2.0 * scrambled
    descrambling_sequence, descrambled = descramble_bits(llrs, 17, 23)

    assert sequence.tolist() == recovered_sequence.tolist()
    assert recovered.reshape(-1).tolist() == bits
    assert sequence.tolist() == descrambling_sequence.tolist()
    assert descrambled.reshape(-1).tolist() == [1.0, -1.0, -1.0, 1.0]
    assert layer_mapping_nr(bits, 1, 1).reshape(-1).tolist() == bits
    assert modulate_bits([0, 0], "QPSK").shape == (1, 1)


def test_shared_modulator_supports_normalized_1024qam() -> None:
    indices = np.arange(1024, dtype=np.uint16)
    bits = ((indices[:, None] >> np.arange(10, dtype=np.uint16)) & 1).astype(np.uint8)
    symbols = modulate_bits(
        bits.reshape(-1),
        "1024QAM",
    ).reshape(-1)

    assert symbols.size == 1024
    assert np.isclose(np.mean(np.abs(symbols) ** 2), 1.0)
    assert np.isclose(np.max(np.abs(symbols.real)), 31 / math.sqrt(682))
