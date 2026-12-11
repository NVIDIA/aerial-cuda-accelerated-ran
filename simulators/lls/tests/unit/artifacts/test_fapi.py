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

"""FAPI PUCCH timing/UCI and detected-PRACH indication contracts."""

import h5py
import numpy as np
import pytest

from aerial_lls.artifacts.fapi import savePdu
from aerial_lls.interop.matlab.structure import struct


@pytest.mark.parametrize(
    "fmt,dtx,payload,timing,cqi",
    [
        (0, 0, [0, 1], (65535, -1), 255),
        (1, 0, [1, 0], (37, 1500), 139),
        (1, 1, [2, 2], (65535, -1), 139),
        (2, 0, [1, 0] * 6, (37, 1500), 138),
        (3, 1, [1, 0] * 6, (65535, -1), 138),
    ],
)
def test_pucch_indications_preserve_format_timing_cqi_and_uci_layout(
    tmp_path, fmt, dtx, payload, timing, cqi
):
    csi1 = ([1, 0] if fmt == 2 else []) if fmt in (2, 3) else None
    pdu = struct(
        type="pucch",
        FormatType=fmt,
        snrdB=5.25,
        DTX=dtx,
        DTXthreshold=1.0,
        RSSI=-100.0,
        RSRP=-100.0,
        InterfDB=-90.0,
        taEstMicroSec=1.5,
        payload=payload,
        SrValues=[],
        HarqValues=payload,
        CsiP1Values=csi1,
        CsiP2Values=None,
        SRindication=1,
        SRconfidenceLevel=0,
        BitLenHarq=len(payload),
        HarqconfidenceLevel=1,
    )
    with h5py.File(tmp_path / "pucch.h5", "w") as handle:
        assert (
            savePdu(handle, pdu, 7, struct(ul_gain_calibration=0), 11, struct(mu=1))
            == 12
        )
        row = handle["IND11"][()]
        assert (row["TimingAdvance"].item(), row["TimingAdvanceNano"].item()) == timing
        assert row["UL_CQI"].item() == cqi
        assert row["RSSI"].item() == 280
        assert row["RSRP"].item() == 400
        assert handle["PDU7"][()]["DTXthreshold"].item() == -100.0
        assert handle["PDU7_payload"].shape == (
            (1, len(payload)) if fmt in (2, 3) else (len(payload), 1)
        )
        if fmt in (0, 1):
            values = handle["IND11_HarqValueFapi1002"][()].reshape(-1)
            np.testing.assert_array_equal(
                values, payload if payload[0] == 2 else 1 - np.asarray(payload)
            )
            assert row["NumHarq"].item() == len(payload)
        else:
            assert row["HarqCrc"].item() == (2 if dtx else 0)
            assert row["CsiPart1Crc"].item() == (2 if dtx else 0)
            assert row["CsiPart1BitLen"].item() == len(csi1)
            assert "CsiPart2Crc" not in row.dtype.names
            assert handle["IND11_SrPayload"].shape == (0, 0)
            assert handle["IND11_HarqPayload"].shape == (1, len(payload))
            assert handle["IND11_CsiPart1Payload"].shape == ((1, 2) if csi1 else (0, 0))


@pytest.mark.parametrize("count", [0, 2])
def test_prach_indications_preserve_detected_preamble_units_and_empty_schema(
    tmp_path, count
):
    payload = struct(
        detIdx=count,
        prmbIdx_det=[5, 7],
        peak_det=[1.0, 0.01],
        delay_time_det=[0.5e-6, 2e-6],
        rssi_det=-60.0,
        antRssi_det=[0.1, 0.2],
        noise_det=0.0,
        SymbolIndex=1,
        SlotIndex=3,
        FreqIndex=0,
    )
    with h5py.File(tmp_path / "prach.h5", "w") as handle:
        assert (
            savePdu(
                handle,
                struct(type="prach", payload=payload),
                7,
                struct(ul_gain_calibration=0),
                11,
                struct(mu=1),
            )
            == 12
        )
        assert handle["IND11"][()]["numPreamble"].item() == count
        if count:
            expected = {
                "preambleIndex": [5, 7],
                "TimingAdvance": [2, 8],
                "TimingAdvanceNano": [500, 2000],
                "PreamblePwr": [140000, 120000],
            }
            for name, values in expected.items():
                actual = handle[f"IND11_{name}"][()]
                assert actual.dtype == np.uint32
                np.testing.assert_array_equal(actual.reshape(-1), values)
        else:
            assert not any(name.startswith("IND11_") for name in handle)
