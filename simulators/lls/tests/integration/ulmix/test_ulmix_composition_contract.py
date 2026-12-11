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

"""ULMIX PUSCH-only emission and mixed-record numbering contracts."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from aerial_lls.artifacts import ulmix
from aerial_lls.artifacts.serialization.hdf5_write_nv import create_h5_file


def test_pusch_records_move_with_auxiliary_payloads_and_keep_optional_fields(tmp_path):
    with h5py.File(tmp_path / "numbering.h5", "w") as handle:
        handle["PDU1"] = np.array([(1,)], dtype=[("idxInd", "<u4")])
        handle["PDU1"].attrs["marker"] = "synthetic"
        handle["IND1"] = np.array([(1,)], dtype=[("idxPdu", "<u4")])
        handle["PDU2"] = np.array([2], dtype=np.uint32)
        handle["IND2"] = np.array([2], dtype=np.uint32)
        handle["PDU1_aux"] = np.array([17], dtype=np.uint32)
        handle["IND2_aux"] = np.array([19], dtype=np.uint32)
        handle["PDU10"] = np.array([99], dtype=np.uint32)
        handle["PDU10_aux"] = np.array([100], dtype=np.uint32)
        ulmix._renumber_pusch_fapi(handle)
        assert set(handle) == {
            "PDU5",
            "IND5",
            "PDU6",
            "IND6",
            "PDU5_aux",
            "IND6_aux",
            "PDU10",
            "PDU10_aux",
        }
        assert handle["PDU5"][()]["idxInd"].item() == 5
        assert handle["IND5"][()]["idxPdu"].item() == 5
        assert handle["PDU5"].attrs["marker"] == "synthetic"
        assert handle["PDU6"][()].item() == handle["IND6"][()].item() == 2
        assert handle["PDU5_aux"][()].item() == 17
        assert handle["IND6_aux"][()].item() == 19
        assert handle["PDU10"][()].item() == 99
        assert handle["PDU10_aux"][()].item() == 100


@pytest.mark.parametrize(
    "cuphy,fapi", [(False, False), (True, False), (False, True), (True, True)]
)
def test_pusch_only_composition_preserves_emission_order_and_shared_cache(
    tmp_path, monkeypatch, cuphy, fapi
):
    result = SimpleNamespace(
        case_id=555,
        prach=None,
        pucch=None,
        srs=None,
        pusch=SimpleNamespace(users=(object(), object())),
        config=SimpleNamespace(
            artifact_profile=SimpleNamespace(
                ulmix_writer="standard",
                ulmix_tv_prefix="TVnr",
            )
        ),
        scenario=SimpleNamespace(slot_index=3, emit_cuphy=cuphy, emit_fapi=fapi),
    )
    calls = []
    caches = []

    def gnb(path, value, cache):
        assert value is result
        calls.append("cuphy")
        caches.append(cache)
        return path

    def envelope(path, value, *, artifact_cache):
        assert value is result
        calls.append("fapi")
        caches.append(artifact_cache)
        with create_h5_file(path) as document:
            document.create_dataset("marker", data=np.asarray([1], dtype=np.uint32))
        return path

    def context(document, value):
        assert value is result
        calls.append("context")
        document["marker"][...] = np.asarray([2], dtype=np.uint32)

    monkeypatch.setattr(ulmix, "_write_pusch_gnb", gnb)
    monkeypatch.setattr(ulmix, "_write_pusch_fapi", envelope)
    monkeypatch.setattr(ulmix, "_apply_ulmix_fapi_context_document", context)
    paths = ulmix.write_ulmix_artifacts(tmp_path, result)
    expected = []
    if cuphy:
        expected.append("TVnr_0555_PUSCH_gNB_CUPHY_s3p1.h5")
    if fapi:
        expected.append("TVnr_0555_gNB_FAPI_s3.h5")
    assert [path.name for path in paths] == expected
    assert calls == (["cuphy"] if cuphy else []) + (["fapi", "context"] if fapi else [])
    if caches:
        assert all(cache is caches[0] for cache in caches)
        assert caches[0] == {}
    if fapi:
        with h5py.File(paths[-1], "r") as document:
            assert document["marker"][()].item() == 2


def test_srs_insertion_shifts_pusch_records_without_colliding_with_payloads(
    tmp_path, monkeypatch
):
    from aerial_lls.artifacts.fapi_compositor import MixedSlotFapiCompositor

    def base(path):
        with create_h5_file(path) as document:
            document.create_dataset("nPdu", data=np.asarray([[3]], dtype=np.uint32))
            for index, first_ind, count in ((1, 1, 1), (2, 2, 2), (3, 4, 1)):
                document.create_dataset(
                    f"PDU{index}",
                    data=np.array(
                        [(first_ind, count)], dtype=[("idxInd", "<u4"), ("nInd", "<u4")]
                    ),
                )
            for index, pdu in ((1, 1), (2, 2), (3, 2), (4, 3)):
                document.create_dataset(
                    f"IND{index}", data=np.array([(pdu,)], dtype=[("idxPdu", "<u4")])
                )
            document.create_dataset("PDU2_aux", data=np.asarray([17], dtype=np.uint32))
            document.create_dataset("IND2_aux", data=np.asarray([19], dtype=np.uint32))
        return path

    def srs(path, _result, **options):
        assert options["artifact_outputs"] == ("synthetic-output",)
        assert options["physical_fronthaul"] is False
        with create_h5_file(path) as document:
            for index in (1, 2):
                document.create_dataset(
                    f"PDU{index}", data=np.array([(index,)], dtype=[("idxInd", "<u4")])
                )
                document.create_dataset(
                    f"IND{index}", data=np.asarray([index], dtype=np.uint32)
                )
            document.create_dataset("X_tf_srs", data=np.asarray([23], dtype=np.uint32))
            document.create_dataset("ignored", data=np.asarray([29], dtype=np.uint32))
        return path

    result = SimpleNamespace(
        pucch=SimpleNamespace(config=SimpleNamespace(pdus=(object(),))),
        pusch=SimpleNamespace(users=(object(), object())),
        srs=SimpleNamespace(config=SimpleNamespace(pdus=(object(), object()))),
        scenario=SimpleNamespace(enable_static_dynamic_beamforming=False),
    )
    monkeypatch.setattr(ulmix, "write_srs_fapi", srs)
    output = tmp_path / "mixed-srs.h5"
    with MixedSlotFapiCompositor(
        output, base_role="synthetic", render_base=base
    ) as compositor:
        ulmix._insert_srs_fapi(compositor, result, ("synthetic-output",))
    with h5py.File(output, "r") as document:
        assert document["nPdu"][()].item() == 5
        assert [document[f"PDU{i}"][()]["idxInd"].item() for i in range(1, 6)] == [
            1,
            2,
            3,
            4,
            6,
        ]
        assert document["PDU4"][()]["nInd"].item() == 2
        assert [document[f"IND{i}"][()]["idxPdu"].item() for i in (1, 4, 5, 6)] == [
            1,
            4,
            4,
            5,
        ]
        assert document["PDU4_aux"][()].item() == 17
        assert document["IND4_aux"][()].item() == 19
        assert document["X_tf_srs"][()].item() == 23
        assert "ignored" not in document
