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

"""Legacy receiver workspace, grouping and UCI storage contracts."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from aerial_lls.artifacts import pusch_receiver_legacy as writer


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("static_beams", [False, True])
def test_ULPIA_grid_preserves_prb_selection_and_group_layer_offsets(
    shared, static_beams
):
    params = [NS(startPrb=i + 1, nPrb=1, nl=1, digBFInterfaces=2) for i in range(2)]
    first = np.zeros((24, 2, 1), dtype=np.complex64)
    first[:12] = 1 + 2j
    first[12:] = 99
    received = [
        NS(X_est=first),
        NS(X_est=np.full((12, 2, 1), 3 + 4j, dtype=np.complex64)),
    ]
    groups = (
        [NS(idxPdu=[0, 1], nlUeg=2)] if shared else [NS(idxPdu=[0]), NS(idxPdu=[1])]
    )
    actual = writer._x_ULPIA_input_for_h5(
        PuschParamsList=params,
        rxDataList=received,
        Xtf=np.zeros((24, 2, 2)),
        UegList=groups,
        enable_static_dynamic_beamforming=static_beams,
    )
    expected = np.zeros((3276, 2, 2), dtype=np.complex64)
    expected[:12, :, 0] = 1 + 2j
    expected[12:24, :, int(shared)] = 3 + 4j
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shared", [False, True])
def test_inverse_ree_promotes_dmrs_axis_and_preserves_group_layer_offsets(shared):
    params = [NS(startPrb=i + 1, nPrb=1, nl=1, AdditionalPosition=i) for i in range(2)]
    received = [
        NS(Ree=np.full((1, 24), 2.0), nCov=np.eye(2)),
        NS(Ree=np.full((1, 24, 2), 4.0), nCov=np.eye(2)),
    ]
    groups = [NS(idxPdu=[0, 1])] if shared else None
    actual = writer._ree_inv_ULPIA_input_all(params, received, groups)
    expected = np.zeros((12, 2, 273, 2), dtype=np.float32)
    expected[:, 0, 0, 0] = 0.5
    expected[:, int(shared), 1, :] = 0.25
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_shared_uci_payloads_preserve_reserved_flags_and_cumulative_offsets(
    monkeypatch,
):
    stored = {}
    monkeypatch.setattr(
        writer,
        "hdf5_write_nv",
        lambda handle, name, value: stored.__setitem__(name, np.asarray(value).copy()),
    )
    params = [NS(harqAckBitLength=12), NS(csiPart1BitLength=13)]
    received = [
        NS(harq_uci_est=np.ones(12), harqCrcFlag=1),
        NS(
            csi1_uci_est=np.ones(13),
            csi2_uci_est=np.ones(14),
            nBitsCsi2=14,
            csi2CrcFlag=1,
        ),
    ]
    uci = [
        NS(G=0, G_harq=1, G_harq_rvd=0, G_csi1=0, G_csi2=0, nBitsCsi2=0),
        NS(G=0, G_harq=0, G_harq_rvd=0, G_csi1=1, G_csi2=1, nBitsCsi2=14),
    ]
    writer._write_shared_pdu_refs(
        h5_file=None,
        PuschParamsList=params,
        rxDataList=received,
        tbErrList=[0, 1],
        UciRmSeqLenList=uci,
    )
    assert stored["reference_uciPayloads"].reshape(-1).tolist() == [
        255,
        15,
        255,
        31,
        255,
        63,
    ]
    assert stored["reference_uciCrcFlags"].reshape(-1).tolist() == [1, 0, 1]
    assert stored["tbErr"].tolist() == [[0, 1]]
    offsets = stored["ue_refBufferOffsets"]
    assert offsets["csi1PayloadByteOffset"].tolist() == [0, 2]
    assert offsets["csi2PayloadByteOffset"].tolist() == [0, 4]
    assert offsets["csi1CrcFlagOffset"].tolist() == [0, 1]
    assert offsets["csi2CrcFlagOffset"].tolist() == [0, 2]


@pytest.mark.parametrize("shared", [False, True])
def test_shared_measurements_keep_per_ue_rows_and_group_noise_distinct(
    monkeypatch, shared
):
    stored = {}
    monkeypatch.setattr(
        writer,
        "hdf5_write_nv",
        lambda handle, name, value: stored.__setitem__(name, np.asarray(value).copy()),
    )
    params = [NS(symIdx_dmrs=[3], startPrb=1), NS(symIdx_dmrs=[3, 10], startPrb=2)]
    received = [
        NS(noiseVardB=[4], rsrpdB=[11], postEqNoiseVardB=[7], postEqSinrdB=[8]),
        NS(
            noiseVardB=[5, 6],
            rsrpdB=[12, 13],
            postEqNoiseVardB=[9, 10],
            postEqSinrdB=[14, 15],
        ),
    ]
    groups = [NS(idxPdu=[0, 1])] if shared else None
    writer._write_shared_measurement_refs(
        h5_file=None, UegList=groups, PuschParamsList=params, rxDataList=received
    )
    assert stored["reference_noiseVardBPerUe"].tolist() == [[4, 0], [5, 6]]
    assert stored["reference_noiseVardB"].tolist() == (
        [[4], [0]] if shared else [[4, 5], [0, 6]]
    )
    assert stored["reference_postEqNoiseVardB"].tolist() == [[7], [10]]
    assert stored["reference_postEqSinrdB"].tolist() == [[8], [15]]
    assert stored["StartPrb"].tolist() == [[0], [1]]


@pytest.mark.parametrize("extra_pdus", [False, True])
def test_public_renderer_keeps_uci_counters_and_last_data_rate_recovery(
    monkeypatch, extra_pdus
):
    from contextlib import nullcontext

    stored = {}
    monkeypatch.setattr(writer, "create_h5_file", lambda path: nullcontext(None))
    monkeypatch.setattr(
        writer,
        "hdf5_write_nv",
        lambda handle, name, value, *args: stored.__setitem__(
            name, np.asarray(value).copy()
        ),
    )
    for name in (
        "_write_transmitted_ue_xtf_debug",
        "_write_static_schema_placeholders",
        "_write_cfo_buffer_refs",
        "_write_ueg_reference_refs",
        "_write_last_ueg_unsuffixed_refs",
        "_write_shared_pdu_refs",
        "_write_shared_measurement_refs",
    ):
        monkeypatch.setattr(writer, name, lambda *args, **kwargs: None)
    for name in ("_gnb_pars_scalar", "_uegrp_pars_array", "_tb_pars_scalar"):
        monkeypatch.setattr(writer, name, lambda *args, **kwargs: np.zeros(1))
    monkeypatch.setattr(
        writer, "_x_ULPIA_input_for_h5", lambda *args, **kwargs: np.zeros((12, 1, 1))
    )
    pdu_count = 5 if extra_pdus else 2
    params = [
        NS(startPrb=1, nPrb=1, nl=1, Zc=1, K=2, symIdx_data=[1])
        for _ in range(pdu_count)
    ]
    received = [
        NS(
            TbCrc_est=[1],
            TbPayload=[1],
            derateCbs=np.asarray([[2], [3]]),
            derateCbsIndices=np.asarray([[0], [1]]),
            derateCbsIndicesSizes=[2],
            numItr=[1],
            TbCbs_est=[1],
            nCov=np.eye(1),
            noiseVar=1,
            Ree=np.ones((1, 12)),
            harq_LLR_descr=[5],
            sch_LLR_descr=[6],
            csi2_LLR_descr=[7],
            csi1_LLR_descr=[9],
        )
        for _ in range(pdu_count)
    ]
    presence = [(1, 0, 0), (0, 0, 1), (0, 1, 0), (1, 1, 1), (0, 0, 0)]
    uci = [
        NS(G=int(i == 0), G_harq=harq, G_harq_rvd=0, G_csi1=csi1, G_csi2=csi2)
        for i, (harq, csi1, csi2) in enumerate(presence[:pdu_count])
    ]
    table = NS(SimCtrl=NS(genTV=NS(enable_logging_dbg_pusch_chest=0)))
    writer.saveTV_pusch_cuphy(
        "synthetic",
        "slot",
        [],
        [],
        params,
        np.zeros((12, 1, 1), dtype=np.complex64),
        None,
        received,
        [[0]] + [[] for _ in range(pdu_count - 1)],
        [0] * pdu_count,
        table,
        uci,
    )
    assert stored["reference_rmOutLLRs0"].reshape(-1).tolist() == [0, 0, 2, 3, 0, 0]
    np.testing.assert_array_equal(
        stored["reference_rmOutLLRs0"], stored["reference_rmOutLLRs1"]
    )
    assert stored["reference_harqLLRs0"].tolist() == [5]
    assert stored["reference_csi2LLRs0"].tolist() == [7]
    assert stored["reference_schLLRs0"].tolist() == [6]
    llr_names = [
        name
        for name in stored
        if name.startswith(
            (
                "reference_harqLLRs",
                "reference_csi1LLRs",
                "reference_csi2LLRs",
                "reference_schLLRs",
            )
        )
    ]
    expected = ["reference_harqLLRs0", "reference_schLLRs0", "reference_csi2LLRs0"]
    if extra_pdus:
        expected += [
            "reference_csi1LLRs0",
            "reference_schLLRs1",
            "reference_harqLLRs1",
            "reference_csi1LLRs1",
            "reference_csi2LLRs1",
            "reference_schLLRs2",
        ]
        assert stored["reference_csi1LLRs0"].tolist() == [9]
    assert llr_names == expected
    assert stored["cbErr1"].shape == (0, 0)


def test_shared_transport_block_refs_pack_bits_and_skip_uci_only_decoder_rows(
    monkeypatch,
):
    stored = {}
    monkeypatch.setattr(
        writer,
        "hdf5_write_nv",
        lambda handle, name, value: stored.__setitem__(name, np.asarray(value).copy()),
    )
    params = [NS(C=1, Zc=1, K=2), NS(C=0)]
    received = [
        NS(
            TbCrc_est=[1, 0, 1],
            TbPayload=[1, 1],
            derateCbs=np.asarray([[2], [3]]),
            derateCbsIndices=np.asarray([[7], [8]]),
            derateCbsIndicesSizes=[2],
            numItr=[4],
        ),
        NS(),
    ]
    uci = [
        NS(G=int(i == 0), G_harq=0, G_harq_rvd=0, G_csi1=0, G_csi2=0) for i in range(2)
    ]
    writer._write_shared_pdu_refs(
        h5_file=None,
        PuschParamsList=params,
        rxDataList=received,
        tbErrList=[0, 1],
        UciRmSeqLenList=uci,
    )
    assert stored["tb_data"].reshape(-1).tolist() == [160, 0, 0, 0]
    assert stored["tb_payload"].reshape(-1).tolist() == [192, 0, 0, 0]
    assert stored["reference_derateCbsIndices"].tolist() == [[7], [8]]
    assert stored["reference_ldpcNumItr"].tolist() == [[4], [0]]
    assert "reference_uciPayloads" not in stored
