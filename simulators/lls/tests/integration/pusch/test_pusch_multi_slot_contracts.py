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

"""Aggregate writer contracts independent of numerical PUSCH execution."""

from contextlib import contextmanager
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from aerial_lls.artifacts import pusch_multi as writers


def _row(**fields):
    result = np.zeros(1, dtype=[(name, "<u4") for name in fields])
    for name, value in fields.items():
        result[name] = value
    return result


def _configs():
    return tuple(
        SimpleNamespace(
            ue_group_index=index,
            ue_index=index + 4,
            transform_precoding=False,
            allocation=SimpleNamespace(rb_size=index + 1),
            harq_ack_bit_length=12 if index == 0 else 0,
            csi_part1_bit_length=0 if index == 0 else 13,
            csi_part2_bit_length=0 if index == 0 else 14,
            static_dynamic_beamforming_enabled=True,
            carrier=SimpleNamespace(subcarriers=12),
        )
        for index in range(2)
    )


def _install_parts(monkeypatch, tmp_path, parts, *, kind):
    handles = []
    for index, datasets in enumerate(parts):
        handle = h5py.File(tmp_path / f"part{index}.h5", "w")
        for name, value in datasets.items():
            handle.create_dataset(name, data=value)
        handles.append(handle)

    @contextmanager
    def selected_parts(path, configs, result, ndis, **options):
        assert options["kind"] == kind
        assert len(configs) == len(result.users) == len(ndis) == len(handles)
        with h5py.File(path, "w") as output:
            for name in handles[-1 if kind == "gnb" else 0]:
                output.create_dataset(
                    name, data=handles[-1 if kind == "gnb" else 0][name][()]
                )
            try:
                yield handles, output
            finally:
                for handle in handles:
                    handle.close()

    monkeypatch.setattr(writers, "_pusch_parts", selected_parts)
    monkeypatch.setattr(
        writers,
        "merge_ree_inverse_workspaces",
        lambda *args: np.ones((1, 1), dtype="<f4"),
    )
    return handles


def _gnb_parts():
    offsets = _row(
        nHarqBytes=1,
        nCsi1Bytes=0,
        nCsi2Bytes=0,
        harqPayloadByteOffset=0,
        csi1PayloadByteOffset=0,
        csi2PayloadByteOffset=0,
        harqCrcFlagOffset=0,
        csi1CrcFlagOffset=0,
        csi2CrcFlagOffset=0,
    )
    second_offsets = offsets.copy()
    second_offsets["nHarqBytes"] = 0
    second_offsets["nCsi1Bytes"] = 2
    second_offsets["nCsi2Bytes"] = 1
    second_offsets["csi2PayloadByteOffset"] = 2
    second_offsets["csi2CrcFlagOffset"] = 1
    grid = np.zeros((1, 14, 12), dtype=[("re", "<f2"), ("im", "<f2")])
    parts = [
        {
            "gnb_pars": _row(nUserGroups=1, numTb=1, enableDftSOfdm=0),
            "ueGrp_pars": _row(UePrmIdxs=0),
            "tb_pars": _row(tbSize=index + 1),
            "Noise_pwr": np.full((1, 1, 1), index + 1, dtype="<f4"),
            "X_ULPIA_input_fp16": grid,
            "reference_rmOutLLRs0": np.asarray(
                [[11, 12]] if index == 0 else [[]], dtype="<f4"
            ),
            "ue_refBufferOffsets": offsets if index == 0 else second_offsets,
            "reference_cfoEst": np.asarray(
                [[(1, 0)]], dtype=[("re", "<f4"), ("im", "<f4")]
            ),
            "reference_schLLRs0": np.asarray([[index + 3]], dtype="<f4"),
            "reference_uciDTXs": np.asarray([[0, 1, 0]], dtype="u1"),
        }
        for index in range(2)
    ]
    parts[0].update(
        reference_harqLLRs0=np.asarray([[21]], dtype="<f4"),
        reference_firstHarqUciCb=np.asarray([[7]], dtype="u1"),
        reference_uciPayloads=np.asarray([[31]], dtype="u1"),
        reference_uciCrcFlags=np.asarray([[1]], dtype="u1"),
    )
    parts[1].update(
        reference_csi1LLRs0=np.asarray([[22]], dtype="<f4"),
        reference_csi2LLRs0=np.asarray([[23]], dtype="<f4"),
        reference_uciPayloads=np.asarray([[32, 33, 34]], dtype="u1"),
    )
    return parts


@pytest.mark.parametrize("omit_second_dtx", [False, True])
def test_gnb_aggregates_uci_offsets_dense_llrs_and_retained_rate_recovery(
    monkeypatch, tmp_path, omit_second_dtx
):
    parts = _gnb_parts()
    if omit_second_dtx:
        del parts[1]["reference_uciDTXs"]
    handles = _install_parts(monkeypatch, tmp_path, parts, kind="gnb")
    path = writers.write_pusch_gnb_core_multi(
        tmp_path / "aggregate.h5", _configs(), SimpleNamespace(users=(None, None))
    )
    assert all(not handle.id.valid for handle in handles)
    with h5py.File(path) as artifact:
        assert artifact["reference_rmOutLLRs1"][()].tolist() == [[11, 12]]
        assert artifact["reference_schLLRs0"][()].tolist() == [[3]]
        assert artifact["reference_schLLRs1"][()].tolist() == [[4]]
        assert artifact["reference_harqLLRs0"][()].tolist() == [[21]]
        assert artifact["reference_csi1LLRs0"][()].tolist() == [[22]]
        assert artifact["reference_csi2LLRs0"][()].tolist() == [[23]]
        assert artifact["reference_firstHarqUciCb"][()].tolist() == [[7]]
        assert artifact["reference_uciPayloads"][()].tolist() == [[31, 32, 33, 34]]
        assert artifact["reference_uciCrcFlags"][()].tolist() == [[1, 0, 0]]
        expected_dtx = [[0, 1, 0, 0, 0, 0] if omit_second_dtx else [0, 1, 0, 0, 1, 0]]
        assert artifact["reference_uciDTXs"][()].tolist() == expected_dtx
        offsets = artifact["ue_refBufferOffsets"][()]
        assert offsets["harqPayloadByteOffset"].tolist() == [0, 0]
        assert offsets["csi1PayloadByteOffset"].tolist() == [0, 1]
        assert offsets["csi2PayloadByteOffset"].tolist() == [0, 3]
        assert offsets["csi1CrcFlagOffset"].tolist() == [0, 1]
        assert offsets["csi2CrcFlagOffset"].tolist() == [0, 2]
        assert artifact["Noise_pwr"].shape == (2, 1, 1)
        assert artifact["Noise_pwr"][()].reshape(-1).tolist() == [2, 2]
        assert artifact["reference_cfoEst"].dtype == np.dtype("<f4")
        assert artifact["gnb_pars"]["nUserGroups"][0] == 2


@pytest.mark.parametrize("early_harq", [False, True])
def test_fapi_aggregates_numerical_indication_order_and_final_ue_beams(
    monkeypatch, tmp_path, early_harq
):
    parts = [
        {
            "PDU1": _row(
                pduIndex=9,
                idxUeg=0,
                idxUE=0,
                puschPduIdx=1,
                lastPuschPdu=1,
                idxInd=1,
                lowPaprGroupNumber=2,
                lowPaprSequenceNumber=3,
                isEarlyHarq=int(early_harq and index == 1),
            ),
            "PDU1_payload": np.asarray([[index]], dtype="u1"),
            "PDU99": _row(stale=1),
            "IND10": _row(idxPdu=1, token=10 + index * 100),
            "IND2": _row(idxPdu=1, token=2 + index * 100),
            "IND2_payload": np.asarray([[index + 8]], dtype="u1"),
            "Timeline_1": _row(owner=index),
            "DBT_real": np.asarray([[index + 6]], dtype="<f4"),
            "DBT_imag": np.asarray([[index + 7]], dtype="<f4"),
        }
        for index in range(2)
    ]
    # Real per-PDU source has one PDU; stale aggregate records belong only to the template.
    del parts[1]["PDU99"]
    handles = _install_parts(monkeypatch, tmp_path, parts, kind="fapi")
    grid = np.zeros((1, 14, 12), dtype=np.complex64)
    monkeypatch.setattr(writers, "merge_x72_workspaces", lambda *args, **kwargs: grid)
    monkeypatch.setattr(
        writers,
        "project_pusch_receiver_artifacts",
        lambda *args: SimpleNamespace(x72_input_h5=grid),
    )
    path = writers.write_pusch_fapi_core_multi(
        tmp_path / "aggregate.h5", _configs(), SimpleNamespace(users=(None, None))
    )
    assert all(not handle.id.valid for handle in handles)
    with h5py.File(path) as artifact:
        assert artifact["nPdu"][()].tolist() == [[2]]
        assert artifact["PDU1"]["idxInd"][0] == 1
        assert artifact["PDU2"]["idxInd"][0] == 3
        assert artifact["PDU2"]["idxUE"][0] == 5
        assert artifact["PDU2"]["lastPuschPdu"][0] == 1
        assert artifact["PDU1"]["pduIndex"][0] == artifact["PDU2"]["pduIndex"][0] == 0
        assert "lowPaprGroupNumber" not in artifact["PDU1"].dtype.names
        assert "lowPaprGroupNumber" in artifact["PDU2"].dtype.names
        assert "PDU99" not in artifact and "IND10" not in artifact
        assert [int(artifact[f"IND{i}"]["token"][0]) for i in range(1, 5)] == [
            2,
            10,
            102,
            110,
        ]
        assert [int(artifact[f"IND{i}"]["idxPdu"][0]) for i in range(1, 5)] == [
            1,
            1,
            2,
            2,
        ]
        assert artifact["IND3_payload"][()].tolist() == [[9]]
        assert artifact["nTimelines"][()].tolist() == [[2 if early_harq else 1]]
        assert ("Timeline_1" in artifact) == early_harq
        if early_harq:
            assert artifact["Timeline_1"]["owner"][0] == 1
        assert artifact["DBT_real"][()].tolist() == [[7]]
        assert artifact["DBT_imag"][()].tolist() == [[8]]
