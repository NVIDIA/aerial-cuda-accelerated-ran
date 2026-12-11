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

"""Borrowed FAPI grids preserve snapshot, callback and terminal-state boundaries."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.control.fapi_artifact import FapiArtifactSnapshot

receiver = importlib.import_module("aerial_lls.sim.runsim.uplink_receiver")


@pytest.mark.parametrize("pusch", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_fapi_grid_request_preserves_callback_snapshot_and_clear_order(
    monkeypatch, pusch, failure
):
    from aerial_lls.sim.control._fapi_grid_inputs import _FapiChannelGridInputs

    values = [torch.full((12, 2, 1), i, dtype=torch.complex64) for i in range(6)]
    grids = _FapiChannelGridInputs(
        main_uncompressed=values[0],
        main_projected=values[1],
        prach_uncompressed=values[2],
        prach_projected=values[3],
        srs_uncompressed=values[4],
        srs_projected=values[5],
    )
    transient = torch.ones((1, 1))
    gen_tv = struct(
        tvDirName="test_output",
        TVname="original",
        X_ULPIA_input=transient,
        Ree_inv_ULPIA_input=transient,
    )
    config = struct(
        SimCtrl=struct(genTV=gen_tv),
        carrier=struct(idxFrame=0),
        prach=[],
        table=struct(),
    )
    phy = struct(Config=config)
    pdu = struct(type="pusch" if pusch else "srs", value=1)
    phases = []
    snapshots = []
    projected_host = np.full((12, 2, 1), 9, dtype=np.complex64) if pusch else None

    def assemble(**kwargs):
        assert kwargs["Phy"] is phy
        phases.append("workspaces")

    class CaptureSubstitute:
        @staticmethod
        def capture(**kwargs):
            assert gen_tv.X_ULPIA_input is transient
            phases.append("capture")
            return FapiArtifactSnapshot.capture(**kwargs)

    def request(kind, snapshot):
        assert kind == "fapi"
        assert gen_tv.X_ULPIA_input is transient
        assert gen_tv.Ree_inv_ULPIA_input is transient
        phases.append("request")
        snapshots.append(snapshot)
        if failure:
            raise RuntimeError("collector failed")

    monkeypatch.setattr(receiver, "FapiArtifactSnapshot", CaptureSubstitute)
    monkeypatch.setattr(receiver, "_assemble_runsim_pusch_fapi_workspaces", assemble)
    monkeypatch.setattr(receiver, "_request_artifact", request)
    arguments = dict(
        Phy=phy,
        FAPIpdu=[pdu],
        puschPduList=[pdu] if pusch else [],
        pusch_xtf_host=projected_host,
        ordered=[],
        accepted_pusch=[],
        np=np,
        gen_tv=gen_tv,
        slot=2,
        grids=grids,
    )
    if failure:
        with pytest.raises(RuntimeError, match="collector failed"):
            receiver._request_runsim_uplink_fapi_artifact(**arguments)
        assert gen_tv.X_ULPIA_input is gen_tv.Ree_inv_ULPIA_input is transient
    else:
        receiver._request_runsim_uplink_fapi_artifact(**arguments)
        assert gen_tv.X_ULPIA_input is gen_tv.Ree_inv_ULPIA_input is None
    assert phases == (["workspaces"] if pusch else []) + ["capture", "request"]
    snapshot = snapshots[0]
    if pusch:
        assert snapshot.x_tf is projected_host
        assert np.shares_memory(snapshot.x_tf_uncomp, values[0].numpy())
    else:
        assert snapshot.x_tf_uncomp is values[0]
        assert snapshot.x_tf is values[1]
    assert snapshot.x_tf_prach_uncomp is values[2]
    assert snapshot.x_tf_prach is values[3]
    assert snapshot.x_tf_srs_uncomp is values[4]
    assert snapshot.x_tf_srs is values[5]
    pdu.value = 7
    config.carrier.idxFrame = 8
    gen_tv.TVname = "mutated"
    assert snapshot.fapi_pdus[0].value == 1
    assert snapshot.config.carrier.idxFrame == 0
    assert snapshot.gen_tv.TVname == "original"
