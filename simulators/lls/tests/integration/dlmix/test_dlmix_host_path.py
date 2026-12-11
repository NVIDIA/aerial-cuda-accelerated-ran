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

"""Focused host-overhead contracts for DLMIX execution."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from aerial_lls.catalogs.mixed_authoring import mixed_authored_case
from aerial_lls.catalogs.mixed_downlink import DlMixResolvedConfig, DlMixTableRow
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import resolved_configuration


def _resolved_case() -> DlMixResolvedConfig:
    control = struct(
        N_UE=1,
        genTV=struct(cuPHY=1, FAPI=1, slotIdx=[0]),
    )
    system = struct(
        carrier=struct(mu=1),
        SimCtrl=control,
        pdsch=[],
    )
    row = DlMixTableRow(
        case_id=101,
        slot_index=0,
        cell_config=1,
        ssb_configs=(1,),
        pdcch_configs=(1, 2),
        pdsch_configs=(1, 2),
        csirs_configs=(),
    )
    authored = mixed_authored_case("dlmix", 101, row)
    resolution = resolved_configuration(
        family="dlmix",
        case_id=101,
        value=system,
        authored_source="test",
        authored_identity="test:dlmix:101",
        resolver="tests.integration.dlmix.test_dlmix_host_path._resolved_case",
    )
    return DlMixResolvedConfig(
        case_id=101, row=row, authored=authored, resolution=resolution
    )


def test_dlmix_runner_resolves_once_and_transfers_the_result(
    monkeypatch, tmp_path
) -> None:
    import aerial_lls.regression.applications.gentv.testCompGenTV_dlmix as module

    resolved = _resolved_case()
    resolve_calls = []
    captured_drivers = []

    def resolve(case_id, *, rel_num, vary_prb_num):
        resolve_calls.append((case_id, rel_num, vary_prb_num))
        return resolved

    class Driver:
        def __init__(self, *, resolved_case=None):
            captured_drivers.append(resolved_case)

    accepted_result = SimpleNamespace(
        simulator_result=SimpleNamespace(SysPar=resolved.system),
        detected=True,
    )
    execution = SimpleNamespace(artifacts=(), accepted=accepted_result)

    class Session:
        def __init__(self, *_args, **_kwargs):
            self.topology = object()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def run_dl_slot(self, _slot):
            allocation = SimpleNamespace(accepted=execution)
            return SimpleNamespace(allocations=(allocation,))

    monkeypatch.setattr(module, "resolve_dlmix_case", resolve)
    monkeypatch.setattr(module, "DlMixSlotDriver", Driver)
    monkeypatch.setattr(module, "downlink_allocation_specs", lambda _value: ())
    monkeypatch.setattr(module, "SimulationSession", Session)
    monkeypatch.setattr(module, "resolve_downlink_slot", lambda *_a, **_k: object())
    monkeypatch.setattr(module, "emit_captured_artifacts", lambda _value: ())

    result = module._run_case(
        101,
        output_root=tmp_path,
        execution_scope="direct",
        rel_num=10000,
        vary_prb_num=-1,
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        generate_ue_tv=False,
        enable_ue_rx=False,
        generate_yaml=False,
        resolved_selector_context="numeric",
    )

    assert result == (0, 0, 1, 1, 0)
    assert resolve_calls == [(101, 10000, -1)]
    assert captured_drivers == [resolved]


def test_native_downlink_can_take_ownership_without_copy(monkeypatch) -> None:
    from aerial_lls.sim.slots import native_downlink

    monkeypatch.setattr(native_downlink, "set_global_sim_ctrl", lambda _value: None)
    monkeypatch.setattr(
        native_downlink, "updateCarrier", lambda carrier, _control: carrier
    )
    monkeypatch.setattr(native_downlink, "updateAlloc", lambda system: system)
    monkeypatch.setattr(
        native_downlink,
        "convert_CSI2_prms_from_FAPI_02_to_04",
        lambda system: system,
    )
    monkeypatch.setattr(
        native_downlink, "initialize_optional_python", lambda *_args: None
    )
    monkeypatch.setattr(native_downlink, "initUE", lambda *_args: object())
    monkeypatch.setattr(native_downlink, "initChan", lambda *_args: struct())
    monkeypatch.setattr(native_downlink, "initialize_rf", lambda _system: None)
    monkeypatch.setattr(native_downlink, "load_combined_srs_bfw", lambda _system: None)
    monkeypatch.setattr(native_downlink, "initgNB", lambda _system: object())

    def configuration():
        return struct(
            SimCtrl=struct(
                N_UE=1,
                enableUlDlCoSim=0,
                matlabRngStream=None,
            ),
            carrier=struct(),
            srsChEstBuff=[],
        )

    transferred = configuration()
    owned = native_downlink.prepare_native_downlink(
        transferred, copy_configuration=False
    )
    assert owned.system is transferred

    retained = configuration()
    copied = native_downlink.prepare_native_downlink(retained)
    assert copied.system is not retained


def test_terminal_host_tree_reuses_one_case_local_tensor_snapshot() -> None:
    from aerial_lls.artifacts.fapi import _terminal_host_tree

    tensor = torch.tensor([1.0, 2.0])
    shared = struct(samples=tensor, scalar=7)
    memo = {}
    first = _terminal_host_tree([shared, shared], memo)
    second = _terminal_host_tree(tensor, memo)

    assert first[0] is first[1]
    assert first[0].samples is second
    assert np.array_equal(second, np.array([1.0, 2.0], dtype=np.float32))
    assert first[0].scalar == 7


def test_fapi_artifact_writer_reuses_versioned_tensor_snapshot(monkeypatch) -> None:
    from aerial_lls.artifacts import fapi
    from aerial_lls.sim.control.fapi_artifact import FapiArtifactSnapshot

    tensor = torch.tensor([1.0, 2.0])
    document = FapiArtifactSnapshot(
        gen_tv=struct(),
        fapi_pdus=(),
        config=struct(),
        x_tf_uncomp=tensor,
        x_tf=tensor,
        xtf_remap=(),
        xtf_remap_transpose=(),
        fh_messages=(),
        fh_messages_new=(),
        slot_index=0,
        node="gNB",
        table=struct(),
        sim_is_uplink=1,
    )
    calls = []

    def capture(*arguments, **keywords):
        calls.append((arguments, keywords))

    monkeypatch.setattr(fapi, "saveTV_FAPI", capture)

    fapi.write_fapi_artifact(document)
    fapi.write_fapi_artifact(document)

    first_uncompressed, first_grid = calls[0][0][3:5]
    second_uncompressed, second_grid = calls[1][0][3:5]
    assert isinstance(first_grid, np.ndarray)
    assert first_uncompressed is first_grid
    assert second_uncompressed is first_grid
    assert second_grid is first_grid

    tensor.add_(1.0)
    fapi.write_fapi_artifact(document)

    updated_uncompressed, updated_grid = calls[2][0][3:5]
    assert updated_uncompressed is updated_grid
    assert updated_grid is not first_grid
    assert np.array_equal(updated_grid, np.array([2.0, 3.0], dtype=np.float32))
