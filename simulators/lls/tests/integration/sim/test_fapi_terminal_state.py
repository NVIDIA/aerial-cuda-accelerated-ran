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

"""Terminal FAPI grid/state serialization and cleanup contracts."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.artifacts import fapi
from aerial_lls.interop.matlab.structure import struct


@pytest.fixture
def writer_state(tmp_path, monkeypatch):
    def no_metadata(*_args, **_kwargs):
        return None

    for name in (
        "savePrachConfig",
        "savePrecodingMatrix",
        "saveDigitalBeamformingTable",
        "saveAlgConfig",
        "saveCsi2MapPrms",
        "_save_uplink_timeline_and_prach",
    ):
        monkeypatch.setattr(fapi, name, no_metadata)
    monkeypatch.setattr(fapi, "setCellConfig", lambda *_args: struct(synthetic=1))
    monkeypatch.setattr(
        fapi, "savePdu", lambda _h, _p, _i, _c, index, _carrier: index + 1
    )
    generation = SimpleNamespace(
        tvDirName=tmp_path,
        TVname="TVnr_0999",
        FAPIyaml=0,
        fhMsgMode=1,
        bypassComp=1,
        X_ULPIA_input=None,
        Ree_inv_ULPIA_input=None,
    )
    control = SimpleNamespace(
        genTV=generation,
        BFPforCuphy=9,
        FixedPointforCuphy=16,
        fp16AlgoSel=0,
        oranComp=SimpleNamespace(iqWidth=np.asarray([9])),
        oranFixedPoint=SimpleNamespace(
            iqWidth_UL=16, iqWidth_DL=16, beta_UL=1, beta_DL=1
        ),
    )
    config = SimpleNamespace(carrier=SimpleNamespace(idxFrame=3), SimCtrl=control)
    return generation, config


def _write(generation, config, kind="pusch", **options):
    grid = np.asarray([[1.25 + 2.5j, -3.5 + 0.25j]], dtype=np.complex128)
    fapi.saveTV_FAPI(
        generation,
        [struct(type=kind)],
        config,
        grid,
        grid,
        [],
        [],
        [],
        [],
        0,
        "gNB",
        None,
        1,
        **options,
    )
    return next(generation.tvDirName.glob("*.h5"))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pusch_ULPIA_inputs_preserve_payload_and_clear_state_after_success(
    writer_state, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    generation, config = writer_state
    x72 = np.asarray([[1.25 + 2.5j, -3.5 + 0.25j]], dtype=np.complex64)
    ree = np.asarray([[1.5, 2.5]], dtype=np.float32)
    generation.X_ULPIA_input = torch.as_tensor(x72, device=device)
    generation.Ree_inv_ULPIA_input = torch.as_tensor(ree, device=device)
    output = _write(generation, config)
    assert generation.X_ULPIA_input is None
    assert generation.Ree_inv_ULPIA_input is None
    with h5py.File(output, "r") as document:
        values = document["X_ULPIA_input_fp16"][()]
        np.testing.assert_array_equal(values["re"], x72.real.T)
        np.testing.assert_array_equal(values["im"], x72.imag.T)
        np.testing.assert_array_equal(document["Ree_inv_ULPIA_input"][()], ree.T)
        assert not any(name.startswith("X_ULPIA_input_cSamples") for name in document)


@pytest.mark.parametrize(
    "field,missing",
    [
        ("X_ULPIA_input", None),
        ("X_ULPIA_input", np.asarray([])),
        ("Ree_inv_ULPIA_input", None),
        ("Ree_inv_ULPIA_input", np.asarray([])),
    ],
)
def test_missing_pusch_ULPIA_inputs_preserve_state_and_close_partial_file(
    writer_state, field, missing
):
    generation, config = writer_state
    generation.X_ULPIA_input = np.ones((1, 2), dtype=np.complex64)
    generation.Ree_inv_ULPIA_input = np.ones((1, 2), dtype=np.float32)
    setattr(generation, field, missing)
    x72, ree = generation.X_ULPIA_input, generation.Ree_inv_ULPIA_input
    with pytest.raises(RuntimeError, match="PUSCH FAPI TV is missing ULPIA inputs"):
        _write(generation, config)
    assert generation.X_ULPIA_input is x72
    assert generation.Ree_inv_ULPIA_input is ree
    output = next(generation.tvDirName.glob("*.h5"))
    with h5py.File(output, "r") as document:
        assert document["nPdu"][()].item() == 1


def test_bfw_and_srs_state_keep_packing_shapes_and_skip_the_main_grid(writer_state):
    generation, config = writer_state
    weights = np.asarray([[1.25 + 2.5j], [-3.5 + 0.25j]], dtype=np.complex64)
    packed = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    config.bfw = struct(bfwBuf=[weights], bfwCompBuf=[packed])
    database = SimpleNamespace(
        srsChEstBuff=[weights.reshape(2, 1, 1)],
        startPrbGrps=[3],
        prbGrpSize=4,
    )
    output = _write(generation, config, "bfw", srs_chest_database=database)
    with h5py.File(output, "r") as document:
        assert "X_tf_fp16" not in document
        np.testing.assert_array_equal(document["bfwCompUeGrp0"][()], packed[:, :, 0].T)
        assert document["bfwUeGrp0"].shape == (1, 2)
        assert document["srsChEstHalf0"].shape == (1, 2)
        info = document["srsChEstInfo0"][()]
        assert info["startPrbGrp"].item() == 3
        assert info["srsPrbGrpSize"].item() == 4


def test_empty_pdu_list_returns_before_entering_the_host_or_file_boundary(monkeypatch):
    def unexpected():
        raise AssertionError("empty FAPI must not import its writer dependencies")

    monkeypatch.setattr(fapi, "_import_numpy", unexpected)
    assert (
        fapi.saveTV_FAPI(
            None, [], None, None, None, None, None, [], [], 0, "gNB", None, 1
        )
        is None
    )
