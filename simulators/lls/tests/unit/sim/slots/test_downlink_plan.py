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

"""Typed contribution and ordered mixed-downlink plan tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from aerial_lls.bfw.contribution import BfwTxContribution
from aerial_lls.csirs.contribution import CsirsTxContribution
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdcch.contribution import PdcchTxContribution
from aerial_lls.pdsch.contribution import PdschTxContribution
from aerial_lls.sim.slots.downlink_plan import (
    AcceptedMixedDlInput,
    DlRuPlanInput,
    MixedDlPlanInput,
    MixedDlSlotPlan,
    ordered_downlink_contributions,
)
from aerial_lls.ssb.contribution import SsbTxContribution


def _phy():
    carrier = struct(
        N_grid_size_mu=1,
        N_sc_RB=12,
        N_symb_slot=2,
        numTxPort=1,
        idxSubframe=0,
        idxSlot=0,
    )
    control = struct(
        genTV=struct(TVname="typed-plan", fhMsgMode=0, enable=0, FAPI=0, slotIdx=[]),
        capSamp=struct(enable=0),
        enable_dynamic_BF=0,
        enableDlTxBf=0,
    )
    return struct(
        Config=struct(
            carrier=carrier,
            SimCtrl=control,
            table=struct(),
            pdsch=[],
            csirs=[],
        ),
        tx=struct(Xtf_frame=[]),
        Chan_DL=[],
        srsChEstDatabase=[],
        srsState=[],
    )


def test_pdsch_and_csirs_contributions_are_channel_owned_and_ordered() -> None:
    pdsch = struct(type="pdsch", pdschPduIdx=1, idxUE=0, lastPdschPdu=1)
    csirs = struct(type="csirs", csirsPduIdx=1, idxUE=0, lastCsirsPdu=1)

    values = ordered_downlink_contributions((csirs, pdsch))

    assert isinstance(values[0], CsirsTxContribution)
    assert isinstance(values[1], PdschTxContribution)
    assert tuple(value.allocation_id for value in values) == (
        "csirs-1",
        "pdsch-1",
    )
    assert values[0].pdu is csirs
    assert values[1].pdu is pdsch


def test_every_dl_channel_has_a_typed_contribution() -> None:
    pdus = (
        struct(type="ssb", ssbPduIdx=1, lastSsbPdu=1),
        struct(type="pdcch", pdcchPduIdx=1, idxUE=0, lastPdcchPdu=1),
        struct(type="pdsch", pdschPduIdx=1, idxUE=0, lastPdschPdu=1),
        struct(type="csirs", csirsPduIdx=1, idxUE=0, lastCsirsPdu=1),
        struct(
            type="bfw",
            bfwPduIdx=1,
            srsChestBufferIndex=torch.tensor([0, 1]).numpy(),
            lastBfwPdu=1,
        ),
    )

    values = ordered_downlink_contributions(pdus, ue_count=2)

    assert tuple(type(value) for value in values) == (
        SsbTxContribution,
        PdcchTxContribution,
        PdschTxContribution,
        CsirsTxContribution,
        BfwTxContribution,
    )
    assert values[0].ue_indices == (0, 1)
    assert values[-1].ue_indices == (0, 1)


def test_mixed_plan_calls_channel_leaves_in_contribution_order(
    monkeypatch,
) -> None:
    pdsch = struct(type="pdsch", pdschPduIdx=1, idxUE=0, lastPdschPdu=1)
    csirs = struct(type="csirs", csirsPduIdx=1, idxUE=0, lastCsirsPdu=1)
    calls = []
    inputs = MixedDlPlanInput(ordered_downlink_contributions((csirs, pdsch)))

    def csirs_transmitter(pdus, table, carrier, grid):
        del pdus, table, carrier
        calls.append("csirs")
        return SimpleNamespace(
            resource_grid=grid + 2,
            remapped_grid="csirs-remap",
            remapped_transpose="csirs-transpose",
        )

    def pdsch_transmitter(
        pdus,
        table,
        carrier,
        grid,
        *,
        csirs_pdu_list,
        downlink_channels,
    ):
        del pdus, table, carrier, csirs_pdu_list, downlink_channels
        calls.append("pdsch")
        return SimpleNamespace(
            resource_grid=grid + 1,
            remapped_grid="pdsch-remap",
            remapped_transpose="pdsch-transpose",
            compatibility_state=struct(),
        )

    monkeypatch.setattr(
        "aerial_lls.sim.slots.downlink_plan.transmit_csirs", csirs_transmitter
    )
    monkeypatch.setattr(
        "aerial_lls.sim.slots.downlink_plan.transmit_pdsch", pdsch_transmitter
    )
    monkeypatch.setattr(
        "aerial_lls.sim.slots.downlink_plan.resolve_device", lambda: torch.device("cpu")
    )
    monkeypatch.setattr(
        "aerial_lls.sim.slots.downlink_plan.active_dtype_policy",
        lambda: SimpleNamespace(complex=torch.complex128),
    )
    result = MixedDlSlotPlan(_phy()).run(inputs)

    assert calls == ["csirs", "pdsch"]
    assert torch.equal(
        result.frequency_grid,
        torch.full((12, 2, 1), 3 + 0j, dtype=torch.complex128),
    )
    assert result.remapped_grid == "pdsch-remap"


def test_accepted_plan_composes_complete_zero_copy_stage_inventory() -> None:
    pdu = struct(type="pdsch", pdschPduIdx=1, idxUE=0, lastPdschPdu=1)
    grid = torch.ones((2, 2, 1), dtype=torch.complex128)
    clean = grid * 2
    received = clean + 1
    contributions = ordered_downlink_contributions((pdu,))

    stages = MixedDlSlotPlan.accepted_stages(
        AcceptedMixedDlInput(
            contributions=contributions,
            frequency_grid=grid,
            time_waveform=None,
            clean_signals=(clean,),
            received_signals=(received,),
            ue_pdus=((pdu,),),
            time_domain=False,
        )
    )

    assert stages.du_transmit.frequency_grid is grid
    assert stages.ru_transmit.frequency_grid is grid
    assert stages.link_outputs[0].clean_signal is clean
    assert stages.ue_rx_inputs[0].received_signal is received
    assert stages.du_transmit.pdus[0].compatibility_pdu is pdu


def test_active_plan_routes_ru_and_records_link_fanout_zero_copy() -> None:
    pdu = struct(type="pdsch", pdschPduIdx=1, idxUE=0, lastPdschPdu=1)
    contribution = ordered_downlink_contributions((pdu,))
    grid = torch.ones((2, 2, 1), dtype=torch.complex128)
    composition = SimpleNamespace(
        contributions=contribution,
        frequency_grid=grid,
        remapped_grid=[],
        remapped_transpose=[],
        pdsch_pdu_count=1,
        bfw_state=None,
    )
    plan = MixedDlSlotPlan(_phy())

    ru = plan.route_to_ru(DlRuPlanInput(composition, (pdu,)))
    waveform = torch.ones((8, 1), dtype=torch.complex128)
    plan.record_time_waveform(waveform)
    plan.last_composition = composition
    plan.begin_fanout(1, time_domain=True)
    clean = waveform * 2
    received = clean + 1
    plan.record_link_output(0, clean, received, (pdu,), time_domain=True)
    stages = plan.finalize_stages()

    assert ru.frequency_grid is grid
    assert stages.du_transmit.frequency_grid is grid
    assert stages.ru_transmit.frequency_grid is grid
    assert stages.ru_transmit.time_waveform is waveform
    assert stages.link_outputs[0].clean_signal is clean
    assert stages.ue_rx_inputs[0].received_signal is received


def test_ru_plan_preserves_fh_capture_artifact_and_beamforming_order(
    monkeypatch,
) -> None:
    phy = _phy()
    carrier = phy.Config.carrier
    carrier.idxSlotInFrame = 0
    carrier.numTxAnt = 2
    control = phy.Config.SimCtrl
    control.genTV.fhMsgMode = 1
    control.genTV.enable = 1
    control.genTV.FAPI = 1
    control.genTV.slotIdx = [0]
    control.genTV.tvDirName = ""
    control.capSamp = struct(enable=1, isComp=0, fileName="capture.bin")
    control.oranComp = struct(Nre_max=12, max_amp_ul=1)
    control.enable_dynamic_BF = 1
    control.enableDlTxBf = 1

    pdu = struct(type="pdsch", pdschPduIdx=1, idxUE=0, lastPdschPdu=1)
    contributions = ordered_downlink_contributions((pdu,))
    grid = torch.ones((12, 2, 1), dtype=torch.complex128)
    composition = SimpleNamespace(
        contributions=contributions,
        frequency_grid=grid,
        remapped_grid="remap",
        remapped_transpose="transpose",
        pdsch_pdu_count=1,
        bfw_state=None,
    )
    calls: list[str] = []

    def fake_required(module, name):
        del module
        if name == "genFhMsgParams":

            def parameters(pdus, table, carrier_arg, remapped):
                del pdus, table, carrier_arg
                assert remapped == "remap"
                calls.append("fh-parameters")
                return ["parameters"], None, ["compression"]

            return parameters
        if name == "txFhMsg":

            def encode(parameters, host_grid, compression):
                assert parameters == ["parameters"]
                assert compression == ["compression"]
                assert np.array_equal(host_grid, np.ones((12, 2, 1)))
                calls.append("fh-encode")
                return [host_grid], [host_grid + 1]

            return encode
        if name == "rxFhMsg":

            def decode(messages, carrier_arg):
                del carrier_arg
                calls.append("fh-decode")
                return messages[0]

            return decode
        if name == "loadCapSamp":

            def capture(*args):
                assert args[0] == "capture.bin"
                calls.append("capture")
                return np.full((12, 2, 1), 3 + 0j)

            return capture
        if name == "saveTV_FAPI":

            def artifact(*args, **kwargs):
                assert np.array_equal(args[3], np.full((12, 2, 1), 3))
                database = kwargs["srs_chest_database"]
                assert database.srsChEstBuff == ()
                calls.append("fapi")

            return artifact
        if name == "dlTxBf":

            def beamform(projected, *args):
                del args
                assert projected.shape == (12, 2, 2)
                assert torch.equal(
                    projected[..., 0],
                    torch.full((12, 2), 3 + 0j, dtype=torch.complex128),
                )
                assert torch.count_nonzero(projected[..., 1]) == 0
                calls.append("dl-tx-bf")
                return projected + 4

            return beamform
        raise AssertionError(name)

    monkeypatch.setattr("aerial_lls.sim.slots.downlink_plan._required", fake_required)
    monkeypatch.setattr(
        "aerial_lls.sim.slots.downlink_plan.profile_start", lambda **kwargs: 0
    )
    monkeypatch.setattr(
        "aerial_lls.sim.slots.downlink_plan.record_profile_event",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "aerial_lls.sim.slots.downlink_plan.request_artifact",
        lambda _kind, snapshot: (
            fake_required("aerial_lls.artifacts.runsim", "saveTV_FAPI")(
                *snapshot.writer_arguments()[0],
                **snapshot.writer_arguments()[1],
            ),
            True,
        )[1],
    )

    result = MixedDlSlotPlan(phy).route_to_ru(DlRuPlanInput(composition, (pdu,)))

    assert calls == [
        "fh-parameters",
        "fh-encode",
        "fh-decode",
        "capture",
        "fapi",
        "dl-tx-bf",
    ]
    assert result.frequency_grid.shape == (12, 2, 2)
    assert torch.equal(
        result.frequency_grid[..., 0],
        torch.full((12, 2), 7 + 0j, dtype=torch.complex128),
    )
    assert torch.equal(
        result.frequency_grid[..., 1],
        torch.full((12, 2), 4 + 0j, dtype=torch.complex128),
    )
