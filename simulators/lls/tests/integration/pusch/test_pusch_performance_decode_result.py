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

"""Performance decode products preserve all returned storage and explicit HARQ state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from aerial_lls.pusch import receiver_performance as receiver


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_named_performance_decode_preserves_storage_and_completion_contract(
    monkeypatch, device
):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    values = [torch.full((2, 1), i, device=device) for i in range(6)]
    harq = torch.tensor([1.0, 2.0], device=device)
    prepared = object()
    frontend = SimpleNamespace(scrambled_llrs=torch.ones((8,), device=device))
    config = object()
    observed = []

    def decode(**kwargs):
        assert kwargs["config"] is config
        assert kwargs["scrambled_llrs"] is frontend.scrambled_llrs
        assert kwargs["harq_llr_buffer"] is harq
        assert kwargs["ldpc_decoder"] is prepared
        observed.append("decode")
        return tuple(values)

    def assemble(actual_frontend, **kwargs):
        assert actual_frontend is frontend
        actual = (
            kwargs["transport"],
            kwargs["error"],
            kwargs["code_block_errors"],
            kwargs["csi1_errors"],
            kwargs["csi2_errors"],
            kwargs["derated"],
        )
        assert all(left is right for left, right in zip(actual, values, strict=True))
        observed.append("assemble")
        return actual

    monkeypatch.setattr(receiver, "_decode", decode)
    monkeypatch.setattr(receiver, "assemble_pusch_performance_receive", assemble)
    product = receiver._decode_pusch_performance_result(
        config=config,
        scrambled_llrs=frontend.scrambled_llrs,
        harq_llr_buffer=harq,
        ldpc_decoder=prepared,
    )
    assert product.transport_bits is values[0]
    assert product.transport_error is values[1]
    assert product.code_block_errors is values[2]
    assert product.csi1_bit_errors is values[3]
    assert product.csi2_bit_errors is values[4]
    assert product.derate_matched_llrs is values[5]
    result = receiver.complete_pusch_performance_receive(
        config,
        frontend,
        harq_llr_buffer=harq,
        ldpc_decoder=prepared,
    )
    assert all(left is right for left, right in zip(result, values, strict=True))
    assert observed == ["decode", "decode", "assemble"]
    torch.testing.assert_close(
        harq, torch.tensor([1.0, 2.0], device=device), rtol=0, atol=0
    )
