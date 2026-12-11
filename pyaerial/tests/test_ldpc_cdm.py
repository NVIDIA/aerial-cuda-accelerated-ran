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

"""Regression coverage for CDM-aware standalone PUSCH decoding."""
import cupy as cp
import numpy as np
import pytest

from aerial.phy5g.config import PuschConfig, PuschUeConfig
from aerial.phy5g.ldpc import CrcEncoder, CrcChecker, LdpcEncoder
from aerial.phy5g.ldpc import LdpcRateMatch, LdpcDeRateMatch, LdpcDecoder


@pytest.mark.parametrize("cdm_groups", [1, 2])
@pytest.mark.parametrize("mod_order", [2, 4, 6, 8])
@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("h2d", [False, True])
@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("allocation", [(6, 2, 12, (2, 11)), (17, 0, 13, (0, 5, 10))])
def test_cdm_ldpc_roundtrip(cuda_stream, cdm_groups, mod_order, layers, h2d, padded, allocation):
    """Decode an independently encoded payload for changing resource allocations."""
    num_prbs, start_sym, num_symbols, dmrs_positions = allocation
    payload = np.random.default_rng(42).integers(0, 256, 128, dtype=np.uint8)
    # Match the scalar dtypes read directly from HDF5 test vectors by notebooks.
    ue = PuschUeConfig(tb_size=len(payload), code_rate=5120, mod_order=np.uint8(mod_order),
                       layers=np.uint32(layers), rnti=42, data_scid=41)
    config = PuschConfig(ue_configs=[ue], num_prbs=num_prbs, start_sym=start_sym,
                         num_symbols=num_symbols, num_dmrs_cdm_grps_no_data=cdm_groups,
                         dmrs_syms=[int(sym in dmrs_positions) for sym in range(14)],
                         dmrs_max_len=1, dmrs_add_ln_pos=len(dmrs_positions) - 1)

    # Construct the data RE mask independently of the receive-side length calculation.
    data_mask = np.ones((num_prbs * 12, num_symbols), dtype=bool)
    for symbol in dmrs_positions:
        if cdm_groups == 1:
            data_mask[::2, symbol - start_sym] = False
        else:
            data_mask[:, symbol - start_sym] = False
    num_data_re = int(data_mask.sum())
    rate_match_len = num_data_re * layers * mod_order
    tb_sizes, code_rates = [len(payload) * 8], [0.5]
    cinit = (ue.rnti << 15) + ue.data_scid

    blocks = CrcEncoder(cuda_stream=cuda_stream).encode(
        tb_inputs=[payload], tb_sizes=tb_sizes, code_rates=code_rates)
    encoded = LdpcEncoder(cuda_stream=cuda_stream).encode(
        code_blocks=blocks, tb_sizes=tb_sizes, code_rates=code_rates, redundancy_versions=[0])
    bits = LdpcRateMatch(cuda_stream=cuda_stream).rate_match(
        coded_blocks=encoded, tb_sizes=tb_sizes, code_rates=code_rates,
        rate_match_lens=[rate_match_len], mod_orders=[mod_order], num_layers=[layers],
        redundancy_versions=[0], cinits=[cinit])[0]

    # Cover equalizer output and the unpadded LLRNet/custom demapper representation.
    llrs = np.zeros((8 if padded else mod_order, layers, num_data_re, 1),
                    dtype=np.float16, order='F')
    llrs[:mod_order] = (1 - 2 * bits.astype(np.float32)).reshape(
        (mod_order, layers, num_data_re, 1), order='F')
    if h2d:
        llrs = cp.array(llrs, order='F')

    derate_matcher = LdpcDeRateMatch(cuda_stream=cuda_stream)
    derated = derate_matcher.derate_match(input_llrs=[llrs], pusch_configs=[config])
    decoder = LdpcDecoder(cuda_stream=cuda_stream)
    decoded = decoder.decode(input_llrs=derated, pusch_configs=[config])
    checker = CrcChecker(cuda_stream=cuda_stream)
    actual, crcs = checker.check_crc(input_bits=decoded, pusch_configs=[config])
    if h2d:
        actual = [value.get() for value in actual]
        crcs = [value.get() for value in crcs]
    np.testing.assert_array_equal(actual[0], payload)
    assert np.all(crcs[0] == 0)


def test_reject_uncompacted_cdm1_llrs(cuda_stream):
    """Reject padded grids rather than silently truncate or decode the wrong REs."""
    dmrs_positions = (0, 5, 10)
    config = PuschConfig(ue_configs=[PuschUeConfig(mod_order=8)], num_prbs=6,
                         start_sym=0, num_symbols=13, num_dmrs_cdm_grps_no_data=1,
                         dmrs_syms=[int(sym in dmrs_positions) for sym in range(14)],
                         dmrs_max_len=1, dmrs_add_ln_pos=len(dmrs_positions) - 1)
    llrs = np.zeros((8, 1, 72, 13), dtype=np.float16, order='F')
    matcher = LdpcDeRateMatch(cuda_stream=cuda_stream)
    with pytest.raises(ValueError, match="PUSCH resource allocation"):
        matcher.derate_match(input_llrs=[llrs], pusch_configs=[config])
