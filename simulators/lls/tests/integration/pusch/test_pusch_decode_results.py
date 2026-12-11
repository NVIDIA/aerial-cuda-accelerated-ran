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

"""Named transient decode results retain legacy buffer and HARQ ownership."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from aerial_lls.interop.matlab.structure import struct

receiver = importlib.import_module("aerial_lls.sim.slots.pdsch_pusch_receiver")


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_absent_ulsch_keeps_distinct_legacy_buffers_and_state(backend):
    llrs = np.zeros((0, 0)) if backend == "numpy" else torch.zeros((0, 0))
    state = struct(sentinel=object())
    result, returned_state = receiver._decode_pusch_ulsch_result(
        is_data_present=False,
        llr_descr=llrs,
        params=struct(),
        pusch_table=struct(),
        sim_ctrl=struct(),
        harq_state=state,
        nl=1,
    )
    assert returned_state is state
    assert result.transport_error == 0
    assert result.derate_indices is not result.derate_index_sizes
    assert result.decoded_blocks is not result.transport_crc_bits
    assert result.transport_crc_bits is not result.transport_bits
    assert result.derate_blocks is not result.iteration_limits
    assert result.iteration_limits is not result.bad_iteration_counts
    for value in (
        result.derate_blocks,
        result.derate_indices,
        result.derate_index_sizes,
        result.decoded_blocks,
        result.transport_crc_bits,
        result.transport_bits,
        result.block_errors,
        result.iteration_limits,
        result.bad_iteration_counts,
    ):
        assert tuple(value.shape) == (0, 0)
        assert isinstance(value, np.ndarray if backend == "numpy" else torch.Tensor)


def test_named_decode_adapter_borrows_legacy_results(monkeypatch):
    arrays = [np.full((2, 1), i) for i in range(10)]
    state = struct()
    observed = []

    def decode(**kwargs):
        observed.append(kwargs["harq_state"])
        kwargs["harq_state"].attempt = 2
        return (*arrays, state)

    monkeypatch.setattr(receiver, "_decode_ulsch_if_present", decode)
    result, returned_state = receiver._decode_pusch_ulsch_result(
        is_data_present=True,
        llr_descr=arrays[0],
        params=struct(),
        pusch_table=struct(),
        sim_ctrl=struct(),
        harq_state=state,
        nl=1,
    )
    actual = (
        result.derate_blocks,
        result.derate_indices,
        result.derate_index_sizes,
        result.decoded_blocks,
        result.transport_crc_bits,
        result.transport_bits,
        result.transport_error,
        result.block_errors,
        result.iteration_limits,
        result.bad_iteration_counts,
    )
    assert all(left is right for left, right in zip(actual, arrays, strict=True))
    assert observed == [state]
    assert returned_state is state
    assert state.attempt == 2


def test_backend_resolves_csi2_before_decode_and_compact_projection(monkeypatch):
    from aerial_lls.sim.slots._pusch_decode_results import _PuschUciAllocation

    empty = torch.zeros((0, 1), dtype=torch.float64)
    bits = torch.zeros((0, 1), dtype=torch.uint8)
    initial = _PuschUciAllocation(
        harq_payload_bits=2,
        data_present=1,
        multi_csi2_enabled=True,
        csi2_present=True,
        harq_encoded_bits=8,
        harq_reserved_bits=4,
        csi1_encoded_bits=16,
        ulsch_encoded_bits=120,
        csi2_encoded_bits=0,
        csi2_payload_bits=0,
    )
    state = struct()
    observed = []
    monkeypatch.setattr(
        receiver, "_demap_pusch_detector_symbols", lambda **_: (empty, empty)
    )
    monkeypatch.setattr(receiver, "_pusch_detector_uci_lengths", lambda *_: initial)
    monkeypatch.setattr(
        receiver, "_demultiplex_pusch_detector_uci", lambda **_: (empty,) * 4
    )
    monkeypatch.setattr(
        receiver,
        "_demultiplex_pusch_detector_csi2",
        lambda **_: (13, 48, 72, empty, empty),
    )

    def decode_uci(**kwargs):
        if kwargs["length"] == 48:
            assert kwargs["bit_count"] == 13
            observed.append("csi2")
            return receiver._PuschUciPayloadResult(bits, 1, 2)
        assert kwargs["length"] in (8, 16)
        return receiver._PuschUciPayloadResult(
            bits, detection_status=4 if kwargs["length"] == 8 else 1
        )

    def decode_ulsch(**kwargs):
        assert kwargs["harq_state"] is state
        return empty, empty, empty, bits, bits, bits, 0, bits, empty, empty, state

    def project(**kwargs):
        allocation = kwargs["allocation"]
        assert allocation is not initial
        assert allocation.csi2_payload_bits == 13
        assert allocation.csi2_encoded_bits == 48
        assert allocation.ulsch_encoded_bits == 72
        assert allocation.harq_encoded_bits == initial.harq_encoded_bits
        assert kwargs["decode"].transport_bits is bits
        assert kwargs["uci"].csi2_bits is bits
        assert kwargs["uci"].csi2_crc_flag == 1
        assert kwargs["channel"].saved_estimates is saved
        assert kwargs["noise"].variance is empty
        observed.append("projection")
        return struct(), bits, bits

    monkeypatch.setattr(receiver, "_decode_pusch_detector_uci", decode_uci)
    monkeypatch.setattr(receiver, "_decode_ulsch_if_present", decode_ulsch)
    monkeypatch.setattr(
        receiver, "_compact_performance_results_enabled", lambda *_: True
    )
    monkeypatch.setattr(receiver, "_materialize_pusch_compact_result", project)
    saved = [empty]
    result = receiver._detPusch_cuphy_backend(
        Xtf=empty,
        X_est=empty,
        Ree=empty,
        W=empty,
        eqCoef_for_tv=[],
        Ree_for_tv=[],
        H_est=[empty],
        H_est_save=saved,
        delay_mean_microsec=empty,
        delay_spread_microsec=empty,
        dbg_chest=[],
        cfoEstHz=empty,
        cfoAngle=empty,
        cfoRot=empty,
        toEst=empty,
        toEstMicroSec=empty,
        foCompensationBufferOutput=empty,
        nCov=empty,
        noiseVar=empty,
        noiseVar_perDmrs=empty,
        PuschParams=struct(nl=1, qam=2, csiPart1BitLength=12),
        puschTable=struct(SimCtrl=struct()),
        harqState=state,
        Nf=12,
        nPrb=1,
        startPrb=1,
        symIdx_dmrs=[3],
        dmrsIdx=[[3]],
        AdditionalPosition=0,
        TdiMode=1,
        nl_offset=0,
    )
    assert observed == ["csi2", "projection"]
    assert result[4] is state
    assert result[5].G == 72
    assert result[5].G_csi2 == 48
    assert result[5].nBitsCsi2 == 13
    assert initial.csi2_payload_bits == initial.csi2_encoded_bits == 0
    assert initial.ulsch_encoded_bits == 120
