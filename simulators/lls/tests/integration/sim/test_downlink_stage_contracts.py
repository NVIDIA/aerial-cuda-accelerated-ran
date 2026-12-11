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

"""Behavior-preserving typed boundaries over the current DL composite."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.drivers.downlink.common import DownlinkWorkflowDriver
from aerial_lls.sim.slots.native_downlink import (
    OWNED_DOWNLINK_NUMERICAL_OPS,
    DuDownlinkEntityState,
    NativeDownlinkState,
    RadioLinkDownlinkEntityState,
    RadioUnitDownlinkEntityState,
    UeDownlinkEntityState,
    _finalize_deferred_pdsch_artifact,
    _pdsch_receiver_controls,
    project_native_downlink_stages,
)
from aerial_lls.sim.slots.stages import ChannelStageContext
from tools.downlink_shadow import (
    assert_typed_projection_matches_compatibility,
)


def _state() -> tuple[NativeDownlinkState, object]:
    frequency = (
        torch.arange(12, dtype=torch.float64).to(torch.complex128).reshape(3, 2, 2)
    )
    waveform = torch.arange(16, dtype=torch.float64).to(torch.complex128).reshape(8, 2)
    clean = waveform * 2
    received = clean + (1 + 1j)
    ssb = struct(type="ssb", ssbPduIdx=1)
    pdsch = struct(type="pdsch", pdschPduIdx=1, idxUE=0)
    gnb = struct(
        FAPIpdu=[ssb, pdsch],
        Phy=struct(tx=struct(Xtf=frequency, Xt=waveform)),
    )
    user = struct(FAPIpdu=[struct(type="ssb"), struct(type="pdsch")])
    state = NativeDownlinkState(
        du=DuDownlinkEntityState(struct(SimCtrl=struct(timeDomainSim=1)), gnb),
        radio_unit=RadioUnitDownlinkEntityState(frequency, waveform),
        ue_entities=[UeDownlinkEntityState(user, received, clean)],
        radio_link_entities=[RadioLinkDownlinkEntityState(None, None)],
        numerical_ops=OWNED_DOWNLINK_NUMERICAL_OPS,
    )
    compatibility = struct(gNB=gnb, UE=[user])
    return state, compatibility


def test_native_projection_is_complete_ordered_and_zero_copy() -> None:
    state, compatibility = _state()
    stages = project_native_downlink_stages(state)

    assert stages.du_transmit.frequency_grid is state.radio_unit.frequency_grid
    assert stages.ru_transmit.frequency_grid is state.radio_unit.frequency_grid
    assert stages.ru_transmit.time_waveform is state.radio_unit.transmit_signal
    assert tuple(value.channel for value in stages.du_transmit.pdus) == (
        "ssb",
        "pdsch",
    )
    assert tuple(value.allocation_id for value in stages.du_transmit.pdus) == (
        "ssb-1",
        "pdsch-1",
    )
    assert stages.du_transmit.pdus[0].ue_indices == (0,)
    assert stages.du_transmit.pdus[1].ue_indices == (0,)
    assert stages.link_outputs[0].clean_signal is state.ue_entities[0].noiseless_grid
    assert stages.link_outputs[0].received_signal is state.ue_entities[0].receive_grid
    assert stages.ue_rx_inputs[0].pdus == tuple(compatibility.UE[0].FAPIpdu)

    accepted = SimpleNamespace(stages=stages, simulator_result=compatibility)
    assert_typed_projection_matches_compatibility(accepted)


def test_downlink_session_projection_publishes_complete_stages() -> None:
    state, compatibility = _state()
    stages = project_native_downlink_stages(state)
    accepted = SimpleNamespace(stages=stages, simulator_result=compatibility)
    execution = SimpleNamespace(accepted=accepted)
    context = ChannelStageContext(
        allocation_id="dlmix-106",
        channel="dlmix",
        ue_ids=("ue-0",),
        radio_link_ids=("link-0",),
        radio_unit_id="ru-0",
        ue_indices=(0,),
    )

    view = DownlinkWorkflowDriver.project_stages(context, execution)

    assert view.context is context
    assert view.stages is stages
    assert view.phy_du_grid is stages.du_transmit.frequency_grid
    assert view.radio_link_output is stages.link_outputs[0].clean_signal
    assert view.ue_rx_input is stages.ue_rx_inputs[0].received_signal


def test_downlink_stage_contracts_are_frozen() -> None:
    stages = project_native_downlink_stages(_state()[0])
    with pytest.raises(FrozenInstanceError):
        stages.du_transmit.frequency_grid = torch.zeros(1)  # type: ignore[misc]


def test_session_projection_rejects_missing_ue_stages() -> None:
    state, compatibility = _state()
    stages = project_native_downlink_stages(state)
    accepted = SimpleNamespace(stages=stages, simulator_result=compatibility)
    context = ChannelStageContext(
        allocation_id="pdsch-3201",
        channel="pdsch",
        ue_ids=("ue-1",),
        radio_link_ids=("link-1",),
        radio_unit_id="ru-0",
        ue_indices=(1,),
    )
    with pytest.raises(ValueError, match="UE inventory"):
        DownlinkWorkflowDriver.project_stages(
            context, SimpleNamespace(accepted=accepted)
        )


def test_fast_pdsch_receiver_controls_preserve_order_and_one_artifact(
    monkeypatch,
) -> None:
    from aerial_lls.sim.slots import native_downlink

    users = [struct(Phy=struct(Config=struct())) for _ in range(4)]
    state = NativeDownlinkState(
        du=DuDownlinkEntityState(
            struct(SimCtrl=struct(), testAlloc=struct()), object()
        ),
        radio_unit=RadioUnitDownlinkEntityState(),
        ue_entities=[UeDownlinkEntityState(user) for user in users],
        radio_link_entities=[RadioLinkDownlinkEntityState(None, None) for _ in users],
        numerical_ops=OWNED_DOWNLINK_NUMERICAL_OPS,
    )
    observed = []
    monkeypatch.setattr(
        native_downlink,
        "use_fast_pdsch_ue_batch",
        lambda control, allocation, selected, signal: (
            observed.append((control, allocation, tuple(selected), signal)) or True
        ),
    )
    signal = torch.zeros(1)

    shared, modes = _pdsch_receiver_controls(state, signal, skip_detection=False)

    assert shared is not None
    assert modes == ("skip", "skip", "skip", "defer")
    assert observed == [
        (
            state.system.SimCtrl,
            state.system.testAlloc,
            tuple(users),
            signal,
        )
    ]


def test_pdsch_receiver_controls_leave_ineligible_path_unchanged(
    monkeypatch,
) -> None:
    from aerial_lls.sim.slots import native_downlink

    state, _compatibility = _state()
    state.system.testAlloc = struct()
    monkeypatch.setattr(
        native_downlink, "use_fast_pdsch_ue_batch", lambda *_args: False
    )

    shared, modes = _pdsch_receiver_controls(
        state, torch.zeros(1), skip_detection=False
    )

    assert shared is None
    assert modes == ("write",)


def test_finalize_deferred_pdsch_artifact_uses_only_final_ue(
    monkeypatch,
) -> None:
    from aerial_lls.pdsch import receiver

    first = struct(SimCtrl=struct(genTV=struct(idx=4)))
    final = struct(SimCtrl=struct(genTV=struct(idx=9)))
    users = [
        struct(Phy=struct(Config=struct(pdsch=struct(tvArtifactSnapshot=first)))),
        struct(Phy=struct(Config=struct(pdsch=struct(tvArtifactSnapshot=final)))),
    ]
    state = NativeDownlinkState(
        du=DuDownlinkEntityState(struct(), object()),
        radio_unit=RadioUnitDownlinkEntityState(),
        ue_entities=[UeDownlinkEntityState(user) for user in users],
        radio_link_entities=[RadioLinkDownlinkEntityState(None, None) for _ in users],
        numerical_ops=OWNED_DOWNLINK_NUMERICAL_OPS,
    )
    emitted = []
    monkeypatch.setattr(
        receiver,
        "write_pdsch_artifact_snapshot",
        lambda snapshot: emitted.append(snapshot) or True,
    )

    _finalize_deferred_pdsch_artifact(state)

    assert emitted == [final]
    assert first.SimCtrl.genTV.idx == 4
    assert final.SimCtrl.genTV.idx == 10
    assert "tvArtifactSnapshot" in users[0].Phy.Config.pdsch
    assert "tvArtifactSnapshot" not in users[1].Phy.Config.pdsch
