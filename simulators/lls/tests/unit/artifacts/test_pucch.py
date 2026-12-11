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

"""Focused PUCCH FAPI schema and numerology regression tests."""

from types import SimpleNamespace

import h5py
import pytest
import torch

from aerial_lls.artifacts.pucch import (
    _fapi_pdu,
    _write_fapi_indication,
    materialize_pucch_artifact_host,
)
from aerial_lls.pucch import PucchPduConfig
from aerial_lls.pucch.catalogs.gentv import PucchGentvExecution, emit_pucch_gentv


def _detection(
    timing_microseconds: float = 1.0,
    sequence: torch.Tensor | None = None,
):
    scalar = lambda value: torch.tensor(value, dtype=torch.float64)
    return SimpleNamespace(
        sequence1=(
            torch.tensor([0, 1], dtype=torch.uint8) if sequence is None else sequence
        ),
        timing_microseconds=scalar(timing_microseconds),
        sinr_db=scalar(2.0),
        rssi_db=scalar(-80.0),
        rsrp_db=scalar(-90.0),
        interference_db=scalar(-100.0),
        dtx=torch.tensor(False),
    )


def test_fapi_pdu_uses_resolved_carrier_numerology() -> None:
    pdu = PucchPduConfig(ue_index=0, format_type=1, harq_bits=2)
    record = _fapi_pdu(pdu=pdu, detection=_detection(), index=1, count=1, numerology=0)
    assert int(record["SubcarrierSpacing"][0]) == 0
    record = _fapi_pdu(pdu=pdu, detection=_detection(), index=1, count=1, numerology=3)
    assert int(record["SubcarrierSpacing"][0]) == 3


def test_fapi_timing_advance_scales_with_numerology(tmp_path) -> None:
    pdu = PucchPduConfig(ue_index=0, format_type=1, harq_bits=2)
    values = []
    for numerology in (0, 1, 3):
        path = tmp_path / f"mu{numerology}.h5"
        with h5py.File(path, "w") as artifact:
            _write_fapi_indication(
                artifact=artifact,
                pdu=pdu,
                detection=_detection(),
                index=1,
                numerology=numerology,
            )
        with h5py.File(path, "r") as artifact:
            values.append(int(artifact["IND1"]["TimingAdvance"][0]))
    assert values[0] < values[1] < values[2]


def test_sr_only_format1_has_valid_fapi_timing_advance(tmp_path) -> None:
    pdu = PucchPduConfig(
        ue_index=0,
        format_type=1,
        harq_bits=0,
        sr_flag=1,
        positive_sr=1,
    )
    path = tmp_path / "sr_only.h5"
    detection = _detection(
        timing_microseconds=1.0,
        sequence=torch.empty(0, dtype=torch.uint8),
    )
    with h5py.File(path, "w") as artifact:
        _write_fapi_indication(
            artifact=artifact, pdu=pdu, detection=detection, index=1, numerology=1
        )
    with h5py.File(path, "r") as artifact:
        indication = artifact["IND1"][0]
        assert int(indication["TimingAdvance"]) != 0xFFFF
        assert int(indication["TimingAdvanceNano"]) != -1
        assert int(indication["SRindication"]) == 1


@pytest.mark.parametrize("format_type", [0, 1])
@pytest.mark.parametrize("explicit_indication", [False, True])
def test_format01_fapi_preserves_sr_confidence_and_harq_payloads(
    tmp_path,
    format_type: int,
    explicit_indication: bool,
) -> None:
    pdu = PucchPduConfig(
        ue_index=0,
        format_type=format_type,
        harq_bits=2,
        sr_flag=1,
        positive_sr=1,
    )
    detection = _detection()
    if explicit_indication:
        detection.confidence = torch.tensor(3)
        detection.sr_indication = torch.tensor(0)
    path = tmp_path / "indication.h5"
    with h5py.File(path, "w") as artifact:
        _write_fapi_indication(
            artifact=artifact, pdu=pdu, detection=detection, index=1, numerology=1
        )
    with h5py.File(path, "r") as artifact:
        indication = artifact["IND1"][0]
        assert int(indication["UL_CQI"]) == (255 if format_type == 0 else 132)
        assert int(indication["SRindication"]) == (0 if explicit_indication else 1)
        assert int(indication["SRconfidenceLevel"]) == (3 if explicit_indication else 0)
        assert int(indication["HarqconfidenceLevel"]) == (
            3 if explicit_indication else 0
        )
        assert indication.dtype.names[-5:] == (
            "UL_CQI",
            "SRindication",
            "SRconfidenceLevel",
            "NumHarq",
            "HarqconfidenceLevel",
        )
        assert artifact["IND1_HarqValue"][:].tolist() == [[0], [1]]
        assert artifact["IND1_HarqValueFapi1002"][:].tolist() == [[1], [0]]


def test_all_dtx_case_omits_ue_cuphy_artifact(tmp_path, monkeypatch) -> None:
    config = SimpleNamespace(
        case_id=6157,
        slot_index=0,
        ue_count=2,
        pdus=(SimpleNamespace(dtx=1, format_type=1),) * 2,
    )
    result = SimpleNamespace(config=config)
    monkeypatch.setattr(
        "aerial_lls.pucch.catalogs.gentv.write_pucch_gnb_cuphy",
        lambda path, _result: path,
    )
    monkeypatch.setattr(
        "aerial_lls.pucch.catalogs.gentv.write_pucch_fapi",
        lambda path, _result: path,
    )
    monkeypatch.setattr(
        "aerial_lls.pucch.catalogs.gentv.write_pucch_ue_cuphy",
        lambda *_args: (_ for _ in ()).throw(AssertionError("unexpected UE TV")),
    )
    artifacts = emit_pucch_gentv(
        PucchGentvExecution(SimpleNamespace(), result, True), tmp_path
    )
    assert artifacts.ue_cuphy == ()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("optional_fields", [False, True])
def test_artifact_host_snapshot_batches_and_reuses_detection_tensors(
    device: str,
    optional_fields: bool,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    empty = torch.empty(0, dtype=torch.float32, device=device)
    detection = SimpleNamespace(
        sequence1=torch.tensor([0, 1], dtype=torch.uint8, device=device),
        sequence2=torch.empty(0, dtype=torch.uint8, device=device),
        dtx=torch.tensor(0, dtype=torch.uint8, device=device),
        crc_error1=torch.tensor(0, dtype=torch.uint8, device=device),
        crc_error2=torch.tensor(0, dtype=torch.uint8, device=device),
        sinr_db=torch.tensor(2.0, device=device),
        rsrp_db=torch.tensor(-90.0, device=device),
        rssi_db=torch.tensor(-80.0, device=device),
        interference_db=torch.tensor(-100.0, device=device),
        timing_microseconds=torch.tensor(1.0, device=device),
        front_end_llrs=torch.tensor([1.0, -1.0], device=device),
        segment1_llrs=empty,
        segment2_llrs=empty,
        confidence=(
            torch.tensor(0.5, dtype=torch.float64, device=device)
            if optional_fields
            else None
        ),
        sr_indication=(
            torch.tensor(1, dtype=torch.int16, device=device)
            if optional_fields
            else None
        ),
    )
    result = SimpleNamespace(
        detector_input=torch.ones((2, 2, 1), dtype=torch.complex64, device=device),
        raw_receive=torch.zeros((2, 2, 1), dtype=torch.complex64, device=device),
        raw_prach_receive=(
            torch.empty(0, dtype=torch.float16, device=device)
            if optional_fields
            else None
        ),
        detections=(detection,),
    )
    snapshot = materialize_pucch_artifact_host(result)
    assert snapshot[id(result.detector_input)].shape == (2, 2, 1)
    assert snapshot[id(detection.sequence1)].tolist() == [0, 1]
    assert snapshot[id(detection.sinr_db)].item() == 2.0
    assert snapshot[id(empty)].shape == (0,)
    assert len(snapshot) == (17 if optional_fields else 14)
    if optional_fields:
        assert snapshot[id(result.raw_prach_receive)].shape == (0,)
        assert str(snapshot[id(result.raw_prach_receive)].dtype) == "float16"
        assert snapshot[id(detection.confidence)].item() == 0.5
        assert snapshot[id(detection.sr_indication)].item() == 1
