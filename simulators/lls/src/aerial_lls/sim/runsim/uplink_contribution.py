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

"""Canonical uplink child contribution used by aggregate RUNSIM."""

from __future__ import annotations

from typing import Any as _Any

import torch

from aerial_lls.channel.propagation import Channel
from aerial_lls.sim.runsim.configuration import (
    ConfigurationDelta,
    uses_legacy_csi2_metadata,
)
from aerial_lls.sim.runsim.contribution import (
    RunSimExecutionContext,
    RunSimSlotContributionRequest,
)
from aerial_lls.sim.runsim.metrics import collectData
from aerial_lls.sim.runsim.schedule_support import (
    L2Scheduler_UpdateSlotConfigBeforeTx,
    capture_ul_side_effects,
    check_detection,
    prepare_ul_receive,
    restore_freeze_state,
    sum_channel_outputs,
    write_debug_rx_sidecar,
    write_debug_tx_channel_sidecar,
)
from aerial_lls.sim.runsim.uplink_receiver import gNBreceiver
from aerial_lls.sim.runsim.uplink_transmitter import UEtransmitter


def _apply_uplink_user_slot_delta(
    users: list[_Any],
    user_index: int,
    runtime_state: _Any,
    uplink_system: _Any,
    native_uplink: _Any,
    uplink_channels: list[_Any],
) -> None:
    """Apply one UE multi-slot configuration delta and its channel overrides."""
    users[user_index] = runtime_state.apply_ue_delta(
        uplink_system, users[user_index], user_index
    )
    users[user_index].Phy.native_uplink = native_uplink
    channel_config = uplink_system.Chan[min(user_index, len(uplink_system.Chan) - 1)]
    for name in ("SNR", "CFO", "delay", "gain"):
        uplink_channels[user_index][name] = channel_config[name]


class RunSimUplinkContribution:
    """Execute one UL slot through canonical channel plans and owner stages."""

    direction = "ul"

    def execute(
        self,
        request: RunSimSlotContributionRequest,
        context: RunSimExecutionContext,
    ) -> None:
        allocation = request.allocation
        if not allocation.ul:
            return

        system = context.system
        control = context.control
        users = context.users
        gnb = context.gnb
        owners = context.owners
        runtime_state = context.runtime_state
        uplink_system = request.slot_system
        uplink_channels = context.uplink_channels
        downlink_channels = context.downlink_channels
        interferers = context.interferers

        # Multi-slot cfg-list authoring bypasses LLS's legacy FAPI-0.2 CSI2
        # conversion unless the PDU carries the explicit HARQ metadata.
        delta = ConfigurationDelta(
            absolute_slot=int(control.global_idxSlot) - 1,
            frame=int(control.idxFrame) - 1,
            subframe=int(control.idxSubframe) - 1,
            slot_in_subframe=int(control.idxSlot) - 1,
            direction="ul",
        )
        native_uplink = runtime_state.resolve_uplink(
            uplink_system,
            delta,
            legacy_csi2_metadata_conversion=uses_legacy_csi2_metadata(
                uplink_system, multi_slot=request.multi_slot
            ),
        )
        gnb.Phy.native_uplink = native_uplink
        for user in users:
            user.Phy.native_uplink = native_uplink
        gnb, users = owners.uplink.phy_du.run(
            "schedule",
            L2Scheduler_UpdateSlotConfigBeforeTx,
            control,
            gnb,
            users,
        )

        receive = None
        receive_prach = None
        for index in range(context.configuration.components.system.ue_count):
            if request.multi_slot:
                _apply_uplink_user_slot_delta(
                    users=users,
                    user_index=index,
                    runtime_state=runtime_state,
                    uplink_system=uplink_system,
                    native_uplink=native_uplink,
                    uplink_channels=uplink_channels,
                )
            users[index] = owners.uplink.ue_high_phy[index].run(
                "transmit", UEtransmitter, users[index], index
            )
            tx = (
                users[index].Phy.tx.Xt
                if control.timeDomainSim
                else users[index].Phy.tx.Xtf
            )
            tx = owners.uplink.ue_low_phy[index].run("emit", lambda value=tx: value)
            if control.timeDomainSim and control.alg.enableWeightedAverageCfo:
                uplink_channels[index].SNR -= request.slot_index * 15.0
            channel_output, uplink_channels[index] = owners.uplink.radio_links[
                index
            ].run(
                "propagate",
                Channel,
                tx,
                uplink_channels[index],
                control,
                system.carrier,
            )
            receive = sum_channel_outputs(receive, channel_output)
            if not control.timeDomainSim:
                if uplink_channels[index].model_source == "sionna":
                    receive_prach_output = torch.zeros(
                        (tx.shape[0], int(system.carrier.Nant_gNB)),
                        dtype=(
                            tx.dtype
                            if isinstance(tx, torch.Tensor)
                            else torch.complex128
                        ),
                        device=(tx.device if isinstance(tx, torch.Tensor) else "cpu"),
                    )
                else:
                    receive_prach_output, uplink_channels[index] = (
                        owners.uplink.radio_links[index].run(
                            "propagate-prach",
                            Channel,
                            users[index].Phy.tx.Xtf_prach,
                            uplink_channels[index],
                            control,
                            system.carrier,
                        )
                    )
                receive_prach = sum_channel_outputs(receive_prach, receive_prach_output)

        gnb.Phy.Chan_DL = downlink_channels
        gnb.Phy.Chan_UL = uplink_channels
        gnb.Phy.native_ue_transmitters = tuple(
            user.Phy.tx.native_transmitters for user in users
        )
        gnb.UE = users
        if getattr(control, "enable_snapshot_gNB_UE_into_SimCtrl", 0):
            control.gNBUE_snapshot = gnb
        write_debug_tx_channel_sidecar(system, users, uplink_channels)
        capture_ul_side_effects(
            control=control,
            UE=users,
            Chan_UL=uplink_channels,
            Chan_DL=downlink_channels,
            interferers=interferers,
        )
        restore_freeze_state(control)
        if request.multi_slot:
            gnb = runtime_state.apply_gnb_delta(uplink_system, gnb)
        noisy, noisy_prach, clean, clean_prach = owners.uplink.phy_ru.run(
            "receive",
            prepare_ul_receive,
            system,
            gnb,
            receive,
            receive_prach,
            uplink_channels,
            interferers,
        )
        write_debug_rx_sidecar(system, clean, noisy)
        fronthaul = owners.uplink.ru_fronthaul.run(
            "project",
            lambda values=(noisy, noisy_prach, clean, clean_prach): values,
        )
        fronthaul = owners.uplink.transport.run(
            "transfer", lambda values=fronthaul: values
        )
        fronthaul = owners.uplink.du_fronthaul.run(
            "project", lambda values=fronthaul: values
        )
        noisy, noisy_prach, clean, clean_prach = fronthaul
        gnb = owners.uplink.phy_du.run(
            "receive",
            gNBreceiver,
            gnb,
            noisy,
            noisy_prach,
            clean,
            clean_prach,
        )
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


__all__ = ["RunSimUplinkContribution"]
