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

"""Actual CPU/CUDA scalar and batched polar decoding contracts."""

import pytest
import torch

from aerial_lls.fec.uci.polar import encode_uci_polar
from aerial_lls.fec.uci.polar_decoder import (
    decode_uci_polar,
    decode_uci_polar_batch,
    prepare_uci_polar_decoder,
)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize("payload_bits, encoded_bits", [(12, 40), (20, 296), (22, 256)])
def test_scalar_and_batch_polar_decoders_recover_encoded_payloads(
    device, payload_bits, encoded_bits
):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    payloads = torch.stack(
        [
            (torch.arange(payload_bits, device=device, dtype=torch.uint8) + row) % 2
            for row in range(2)
        ]
    )
    llrs = torch.stack(
        [
            (1 - 2 * encode_uci_polar(row, encoded_bits).reshape(-1).to(torch.float64))
            * 20
            for row in payloads
        ]
    )
    prepared = prepare_uci_polar_decoder(payload_bits, encoded_bits, device=device)
    decoded, errors = decode_uci_polar_batch(
        llrs, payload_bits, encoded_bits, list_length=4, prepared=prepared
    )
    assert str(decoded.device) == device and decoded.dtype == torch.uint8
    torch.testing.assert_close(decoded, payloads, rtol=0, atol=0)
    assert torch.count_nonzero(errors) == 0
    for index, row in enumerate(llrs):
        scalar, error = decode_uci_polar(
            row, payload_bits, encoded_bits, list_length=4, prepared=prepared
        )
        torch.testing.assert_close(scalar.reshape(-1), decoded[index], rtol=0, atol=0)
        assert error.item() == errors[index].item() == 0
