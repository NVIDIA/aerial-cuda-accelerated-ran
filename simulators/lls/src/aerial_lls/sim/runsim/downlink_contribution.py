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

"""Canonical downlink child contribution used by aggregate RUNSIM."""

from __future__ import annotations

from typing import Any as _Any

from aerial_lls.channel.noise import addNoise
from aerial_lls.channel.propagation import Channel
from aerial_lls.runtime import RunSimOwnerComponents as _RunSimOwnerComponents
from aerial_lls.sim.runsim.contribution import (
    RunSimExecutionContext,
    RunSimSlotContributionRequest,
)
from aerial_lls.sim.runsim.metrics import collectData
from aerial_lls.sim.runsim.schedule_support import (
    check_detection,
    receive_pdsch_users_batched,
    skip_fast_pdsch_detection_slot,
    use_fast_pdsch_ue_batch,
)
from aerial_lls.sim.slots.downlink_receiver import (
    UEreceiver,
    advance_ue_receiver_slot,
)
from aerial_lls.sim.slots.downlink_transmitter import (
    gNbDlGenTimeDomainSig,
    gNbDlMacSendPduToPhy,
    gNbDlPhyGenSig,
)


def _pdsch_data_evm_references(control, gnb):
    """Return current-slot known PDSCH symbols keyed by scheduled RNTI."""

    if not int(getattr(control, "collectDataEvm", 0)):
        return None
    pdsch_state = getattr(gnb.Phy, "pdsch", None)
    tx_data = tuple(getattr(pdsch_state, "txDataList", ()))
    pdus = tuple(
        pdu
        for pdu in getattr(gnb, "FAPIpdu", ())
        if getattr(pdu, "type", None) == "pdsch"
    )
    if len(pdus) != len(tx_data):
        raise RuntimeError("PDSCH data-EVM references do not match the PDU list")
    return {int(pdu.RNTI): data.Qams for pdu, data in zip(pdus, tx_data, strict=True)}


class RunSimDownlinkContribution:
    """Execute one DL slot through canonical contribution and receiver plans."""

    direction = "dl"

    @staticmethod
    def _receive_downlink_users(
        owners: _RunSimOwnerComponents,
        control: _Any,
        allocation: _Any,
        users: list[_Any],
        transmitted: _Any,
        received_inputs: list[tuple[_Any, _Any]],
        data_references: dict[int, _Any] | None,
        skip_detection: bool,
    ) -> list[_Any]:
        """Dispatch downlink receive stages through batched or per-user detection."""
        if use_fast_pdsch_ue_batch(control, allocation, users, transmitted):
            users = receive_pdsch_users_batched(
                users, received_inputs, pdsch_data_references=data_references
            )
            for user_index, user in enumerate(users):
                owners.downlink.ue_low_phy[user_index].run(
                    "receive", lambda value=user: value
                )
                owners.downlink.ue_high_phy[user_index].run(
                    "receive", lambda value=user: value
                )
        else:
            for user_index, (noisy_samples, channel_output) in enumerate(
                received_inputs
            ):
                noisy_samples = owners.downlink.ue_low_phy[user_index].run(
                    "receive", lambda value=noisy_samples: value
                )
                if skip_detection:
                    users[user_index] = owners.downlink.ue_high_phy[user_index].run(
                        "advance", advance_ue_receiver_slot, users[user_index]
                    )
                else:
                    users[user_index] = owners.downlink.ue_high_phy[user_index].run(
                        "detect",
                        UEreceiver,
                        users[user_index],
                        noisy_samples,
                        channel_output,
                        pdsch_data_references=data_references,
                    )
        return users

    def execute(
        self,
        request: RunSimSlotContributionRequest,
        context: RunSimExecutionContext,
    ) -> None:
        allocation = request.allocation
        if not allocation.dl:
            return

        system = context.system
        control = context.control
        users = context.users
        gnb = context.gnb
        owners = context.owners
        runtime_state = context.runtime_state
        downlink_system = request.slot_system
        uplink_channels = context.uplink_channels
        downlink_channels = context.downlink_channels

        skip_detection = False
        if request.multi_slot:
            gnb = runtime_state.apply_gnb_delta(downlink_system, gnb)
        fapi_pdus, mac = gNbDlMacSendPduToPhy(gnb.Mac)
        gnb.Mac = mac
        gnb.FAPIpdu = fapi_pdus
        gnb.Phy = owners.downlink.phy_du.run(
            "transmit", gNbDlPhyGenSig, gnb.Phy, fapi_pdus
        )
        data_references = _pdsch_data_evm_references(control, gnb)
        if mac.Config.SimCtrl.timeDomainSim:
            gnb.Phy = owners.downlink.phy_ru.run(
                "ofdm-modulate", gNbDlGenTimeDomainSig, gnb.Phy
            )
        if getattr(control, "enable_snapshot_gNB_UE_into_SimCtrl", 0):
            control.gNBUE_snapshot = gnb
        if control.enableUeRx:
            tx = gnb.Phy.tx.Xt if control.timeDomainSim else gnb.Phy.tx.Xtf
            if control.enable_DL_Tx_RF_impairments:
                if not control.timeDomainSim:
                    raise ValueError(
                        "DL Tx RF impairments require time-domain simulation"
                    )
                from aerial_lls.rf.transmitter import addRfImpairments_DL_Tx

                tx = owners.downlink.phy_ru.run(
                    "rf-impairments", addRfImpairments_DL_Tx, system, tx
                )
            else:
                tx = owners.downlink.phy_ru.run("emit", lambda value=tx: value)
            skip_detection = skip_fast_pdsch_detection_slot(control, allocation, users)
            receive_inputs = []
            for index in range(context.configuration.components.system.ue_count):
                if request.multi_slot:
                    users[index] = runtime_state.apply_ue_delta(
                        downlink_system, users[index], index
                    )
                channel_output, downlink_channels[index] = owners.downlink.radio_links[
                    index
                ].run(
                    "propagate",
                    Channel,
                    tx,
                    downlink_channels[index],
                    control,
                    system.carrier,
                )
                noisy = owners.downlink.radio_links[index].run(
                    "add-noise",
                    addNoise,
                    channel_output,
                    downlink_channels[index].SNR,
                    control,
                )
                receive_inputs.append((noisy, channel_output))
            users = self._receive_downlink_users(
                owners=owners,
                control=control,
                allocation=allocation,
                users=users,
                transmitted=tx,
                received_inputs=receive_inputs,
                data_references=data_references,
                skip_detection=skip_detection,
            )
        if not skip_detection:
            control = collectData(
                SimCtrl=control,
                UE=users,
                gNB=gnb,
                SysPar=system,
                Chan_DL=downlink_channels,
                Chan_UL=uplink_channels,
            )
            check_detection(allocation, control)

        context.control = control
        context.users = users
        context.gnb = gnb


__all__ = ["RunSimDownlinkContribution"]
